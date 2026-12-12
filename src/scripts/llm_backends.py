#!/usr/bin/env python3
"""LLM backends for DS2-ABSA dual-stream data synthesis.

The released repository only ships an OpenAI-compatible HTTP client, which
covers GPT-3.5/GPT-4 and any OpenAI-compatible provider (DeepSeek, DashScope
compatible mode, vLLM server, ...).  Reproducing the paper with *local*
backbones (Meta-Llama-3-8B-Instruct, Qwen2.5-7B-Instruct) additionally needs a
HuggingFace ``transformers`` backend with batched generation, which this module
provides.

Every backend exposes the same tiny interface::

    backend.complete(prompt, k) -> str                 # single prompt
    backend.complete_batch(prompts, k) -> List[str]    # batched (optional)
    backend.supports_batch: bool

``k`` is the number of samples requested per response (only used by the
instance-driven stream; the prompt itself already asks for K items).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import List, Optional, Sequence

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant that writes fluent review sentences and "
    "annotates aspect-sentiment pairs. Follow the output format exactly."
)


# ---------------------------------------------------------------------------
# OpenAI-compatible HTTP backend (OpenAI / DeepSeek / DashScope / vLLM)
# ---------------------------------------------------------------------------
class OpenAICompatibleBackend:
    """Minimal dependency-free client for an OpenAI-compatible chat endpoint."""

    supports_batch = False

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str,
        timeout: int = 120,
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
    ):
        self.model = model
        self.api_key = api_key
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.timeout = timeout
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt

    def _payload(self, prompt: str) -> bytes:
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "stream": False,
        }
        if self.max_tokens:
            body["max_tokens"] = self.max_tokens
        return json.dumps(body).encode("utf-8")

    def complete(self, prompt: str, k: int = 1) -> str:
        request = urllib.request.Request(
            self.url,
            data=self._payload(prompt),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"]

    def complete_batch(self, prompts: Sequence[str], k: int = 1) -> List[str]:
        return [self.complete(prompt, k) for prompt in prompts]


# ---------------------------------------------------------------------------
# Local HuggingFace causal LM backend (Llama-3-8B-Instruct / Qwen2.5-7B-Instruct)
# ---------------------------------------------------------------------------
class LocalHFBackend:
    """Batched local generation through ``transformers``.

    Notes
    -----
    * uses the tokenizer's built-in chat template (Llama-3 and Qwen2.5 both
      ship one), so no manual prompt wrapping is required;
    * left padding is enabled for correct batched decoding;
    * Llama-3 has no pad token by default, so it falls back to EOS;
    * prompts are never truncated: the key-point prompt ends with
      ``Sentence: `` and truncating the tail would destroy the cue.
    """

    supports_batch = True

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        dtype: str = "bfloat16",
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
        batch_size: int = 8,
        system_prompt: Optional[str] = None,
        trust_remote_code: bool = False,
        device_map: Optional[str] = None,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.batch_size = max(1, int(batch_size))
        self.system_prompt = system_prompt

        torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=trust_remote_code
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            device_map=device_map or device,
            trust_remote_code=trust_remote_code,
        )
        self.model.eval()
        self.device = next(self.model.parameters()).device

        # Keep generation_config consistent with the tokenizer, otherwise
        # batched decoding warns (and can fail) on ``pad_token_id == -1``.
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None or pad_id < 0:
            pad_id = self.tokenizer.eos_token_id
        if pad_id is None or pad_id < 0:
            pad_id = 0
        self.tokenizer.pad_token_id = pad_id
        self.model.generation_config.pad_token_id = pad_id
        if self.tokenizer.eos_token_id is not None and self.tokenizer.eos_token_id >= 0:
            self.model.generation_config.eos_token_id = self.tokenizer.eos_token_id

    # -- helpers ----------------------------------------------------------
    def render(self, prompt: str) -> str:
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        if self.system_prompt:
            return f"{self.system_prompt}\n\n{prompt}"
        return prompt

    # -- interface --------------------------------------------------------
    def complete(self, prompt: str, k: int = 1) -> str:
        return self.complete_batch([prompt], k)[0]

    def complete_batch(self, prompts: Sequence[str], k: int = 1) -> List[str]:
        import torch

        texts = [self.render(prompt) for prompt in prompts]
        encoded = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=False,
            add_special_tokens=True,
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        prompt_width = encoded["input_ids"].shape[1]

        generate_kwargs = dict(
            max_new_tokens=self.max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        if self.temperature and self.temperature > 0:
            generate_kwargs.update(
                do_sample=True,
                temperature=max(self.temperature, 1e-5),
                top_p=self.top_p,
            )
        else:
            generate_kwargs.update(do_sample=False)

        with torch.inference_mode():
            output = self.model.generate(**encoded, **generate_kwargs)

        new_tokens = output[:, prompt_width:]
        return self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def _looks_like_local_path(model: str) -> bool:
    return os.path.isdir(os.path.expanduser(model))


def build_backend(args):
    """Instantiate the backend described by the CLI namespace."""
    backend_name = getattr(args, "backend", "auto")

    if backend_name == "auto":
        backend_name = "hf" if _looks_like_local_path(getattr(args, "model", "")) else "openai"

    if backend_name == "hf":
        model_path = getattr(args, "model", "")
        if not model_path:
            raise SystemExit("--backend hf requires --model <local model directory>")
        if not _looks_like_local_path(model_path):
            raise SystemExit(
                f"--backend hf expects a local directory, got: {model_path}\n"
                "Download first, e.g.\n"
                "  modelscope download --model LLM-Research/Meta-Llama-3-8B-Instruct "
                "--local_dir ${AUTODL_TMP}/models/llama-3-8b-instruct"
            )
        return LocalHFBackend(
            model_path=model_path,
            device=getattr(args, "device", "cuda"),
            dtype=getattr(args, "dtype", "bfloat16"),
            max_new_tokens=getattr(args, "max_new_tokens", 256),
            temperature=getattr(args, "temperature", 0.7),
            top_p=getattr(args, "top_p", 0.95),
            batch_size=getattr(args, "batch_size", 8),
            system_prompt=getattr(args, "system_prompt", None),
            trust_remote_code=getattr(args, "trust_remote_code", False),
        )

    if backend_name == "openai":
        api_key = getattr(args, "api_key", "") or os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise SystemExit(
                "No API key. Export OPENAI_API_KEY / DEEPSEEK_API_KEY or pass --api_key, "
                "or use --dry_run to validate the pipeline without network access."
            )
        model = getattr(args, "model", "") or getattr(args, "engine", "")
        return OpenAICompatibleBackend(
            model=model,
            api_key=api_key,
            base_url=getattr(args, "api_base", "https://api.openai.com/v1"),
            timeout=getattr(args, "timeout", 120),
            temperature=getattr(args, "temperature", 0.7),
            top_p=getattr(args, "top_p", 0.95),
            max_tokens=getattr(args, "max_tokens", None),
            system_prompt=getattr(args, "system_prompt", None),
        )

    raise SystemExit(f"Unknown backend: {backend_name}")
