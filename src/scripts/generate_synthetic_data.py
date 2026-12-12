#!/usr/bin/env python3
"""Complete the missing LLM-invocation stage of DS2-ABSA dual-stream synthesis.

The released repository ships:
  * attribute pools + prompt construction (utils_prompt/*.py, prompts/*.py)
  * label normalization (postprocess/label_refine.py)
  * the final synthetic data (data_synthetic_norm/)
but it does NOT ship the script that actually calls an LLM with the constructed
prompts and turns the raw completions into ``results/*.json``.

This script fills exactly that gap, following the paper's description
(Implementation Details + Appendix A):

  key-point-driven stream
      - 20,000 samples by randomly combining domain attributes
      - 4 in-context examples per prompt
      - one review sentence + ABSA label per prompt

  instance-driven stream
      - paraphrase / sample-combination / aspect-mask / context-mask
      - combination capped at 1,000 pairs
      - aspect masking window m in {0, 2}
      - context masking probability p_mask = 0.6, applied twice
      - K = 4 generated sentences per single response

Output matches what ``postprocess/label_refine.py --iteration 0`` expects:
    results/{domain}_{dataset}{num_shots}_{engine}_{gen|aug}.json
    [{"ID": ..., "sentence": ..., "label_gen"|"label_aug": [[aspect, sentiment], ...]}, ...]

Examples
--------
Real run through an OpenAI-compatible endpoint (OpenAI / DeepSeek / DashScope)::

    export OPENAI_API_KEY=sk-...
    python scripts/generate_synthetic_data.py \
        --type key --domain res --dataset all --num_shots 5 \
        --engine gpt-3.5-turbo-0125 --num_samples 20000

DeepSeek-V3 (OpenAI-compatible, much cheaper)::

    export DEEPSEEK_API_KEY=sk-...
    python scripts/generate_synthetic_data.py \
        --type key --domain res --dataset all --num_shots 5 \
        --backend openai --engine deepseek-v3 \
        --api_base https://api.deepseek.com --model deepseek-chat \
        --num_threads 16 --num_samples 20000

Local backbone (Meta-Llama-3-8B-Instruct / Qwen2.5-7B-Instruct)::

    python scripts/generate_synthetic_data.py \
        --type key --domain res --dataset all --num_shots 5 \
        --backend hf --engine llama-3-8b-instruct \
        --model ${AUTODL_TMP}/models/llama-3-8b-instruct \
        --device cuda --dtype bfloat16 --batch_size 8 \
        --max_new_tokens 160 --num_samples 20000

Dry run (no key, no network; validates the whole plumbing)::

    python scripts/generate_synthetic_data.py \
        --type key --domain res --dataset all --num_shots 5 \
        --engine gpt-3.5-turbo-0125 --num_samples 50 --dry_run
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for _path in (REPO_ROOT, SCRIPT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from utils.utils import (  # noqa: E402
    data_type_name,
    output_path,
    read_json,
    write_json,
)
from llm_backends import build_backend  # noqa: E402


# ---------------------------------------------------------------------------
# Prompt generation (reuse the author's own constructors)
# ---------------------------------------------------------------------------
def build_prompts(args) -> List[dict]:
    """Return the list of prompt records for the requested stream."""
    if data_type_name(args.type) == "key":
        from utils_prompt.get_keypoint_prompts import get_keypoint_prompts

        return get_keypoint_prompts(
            args.domain,
            args.dataset,
            args.seed,
            args.num_shots,
            args.num_samples,
            args.num_examples,
        )

    from utils_prompt.get_instance_prompts import get_instance_prompts

    return get_instance_prompts(
        args.domain,
        args.dataset,
        args.seed,
        args.num_shots,
    )


def prompt_file(args) -> Path:
    kind = "keypoint" if data_type_name(args.type) == "key" else "instance"
    return output_path("prompts", f"{kind}_{args.domain}_{args.dataset}{args.num_shots}.json")


# ---------------------------------------------------------------------------
# Completion parsing
# ---------------------------------------------------------------------------
SENTENCE_RE = re.compile(r"Sentence\s*:\s*(.+)", re.IGNORECASE)
LABEL_RE = re.compile(r"Label\s*:\s*(\[\[.*?\]\])", re.IGNORECASE | re.DOTALL)


def _parse_label(raw: str) -> List[List[str]]:
    """Parse the ``[['aspect', 'sentiment'], ...]`` fragment returned by an LLM."""
    raw = raw.strip()
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(value, (list, tuple)):
        return []
    pairs: List[List[str]] = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        aspect = str(item[0]).strip()
        sentiment = str(item[1]).strip().lower()
        if aspect and sentiment in {"positive", "negative", "neutral", "conflict"}:
            pairs.append([aspect, sentiment])
    return pairs


def parse_completion(text: str) -> Tuple[Optional[str], List[List[str]]]:
    """Extract a single (sentence, label) pair from one completion."""
    sentence_match = SENTENCE_RE.search(text)
    label_match = LABEL_RE.search(text)
    if not sentence_match or not label_match:
        return None, []
    sentence = sentence_match.group(1).strip().strip('"')
    # The regex is greedy across text; keep only the first physical line.
    sentence = sentence.splitlines()[0].strip()
    label = _parse_label(label_match.group(1))
    if not sentence or sentence.lower() == "none":
        return None, []
    return sentence, label


def parse_multi_completion(text: str, expected: int) -> List[Tuple[str, List[List[str]]]]:
    """Extract up to ``expected`` (sentence, label) pairs from a multi-sample reply."""
    results: List[Tuple[str, List[List[str]]]] = []
    # Split on numbered markers such as "1. Sentence:" / "2. Sentence:".
    chunks = re.split(r"(?m)^\s*\d+[\.\)]\s*", text)
    for chunk in chunks:
        if "Sentence" not in chunk:
            continue
        sentence, label = parse_completion(chunk)
        if sentence:
            results.append((sentence, label))
        if len(results) >= expected:
            break
    if not results:
        sentence, label = parse_completion(text)
        if sentence:
            results.append((sentence, label))
    return results


# ---------------------------------------------------------------------------
# LLM backends
# ---------------------------------------------------------------------------
# Two backends now live in ``scripts/llm_backends.py``:
#   * OpenAICompatibleBackend  -> GPT-3.5/4, DeepSeek-V3, DashScope, vLLM server
#   * LocalHFBackend           -> Meta-Llama-3-8B-Instruct, Qwen2.5-7B-Instruct
# ``build_backend`` picks one from the CLI flags (see ``--backend``).
class DryRunBackend:
    """Deterministic offline stand-in used to validate the plumbing."""

    supports_batch = False

    def complete(self, prompt: str, k: int) -> str:
        # Reuse the last in-context example so the produced label is well formed;
        # this is only a structural smoke test, NOT usable training data.
        sentences = [s.strip() for s in re.findall(r"Sentence\s*:\s*(.+)", prompt)]
        sentences = [s for s in sentences if s]
        labels = re.findall(r"Label\s*:\s*(\[\[.*?\]\])", prompt)
        seed_sentence = sentences[-1].strip() if sentences else "The food was great ."
        seed_label = labels[-1].strip() if labels else "[['food', 'positive']]"
        blocks = [
            f"{i}. Sentence: {seed_sentence}\nLabel: {seed_label}"
            for i in range(1, k + 1)
        ]
        return "\n".join(blocks)



# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------
def output_file(args) -> Path:
    historical = "gen" if data_type_name(args.type) == "key" else "aug"
    return Path(
        os.environ.get("DS2_RAW_RESULTS_DIR", REPO_ROOT / "results")
    ) / f"{args.domain}_{args.dataset}{args.num_shots}_{args.engine}_{historical}.json"


def _with_retry(call, retries: int):
    """Run ``call`` with exponential backoff; re-raise after the last attempt."""
    last_error = None
    for attempt in range(1, max(1, retries) + 1):
        try:
            return call()
        except Exception as exc:  # noqa: BLE001 - provider errors vary widely
            last_error = exc
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"failed after {retries} tries: {last_error}")


def run(args) -> Path:
    is_key = data_type_name(args.type) == "key"
    prompt_key = "prompt_gen" if is_key else "prompt_aug"
    label_key = "label_gen" if is_key else "label_aug"
    per_response = 1 if is_key else args.k

    if prompt_file(args).exists() and not args.rebuild_prompts:
        prompts = read_json(prompt_file(args))
        print(f"[prompts] reusing {prompt_file(args)} ({len(prompts)} records)")
    else:
        print(f"[prompts] building {args.type} prompts ...")
        prompts = build_prompts(args)
        print(f"[prompts] built {len(prompts)} records -> {prompt_file(args)}")

    if args.limit:
        prompts = prompts[: args.limit]

    if args.dry_run:
        backend = DryRunBackend()
    else:
        backend = build_backend(args)

    out_path = output_file(args)
    records: List[dict] = []
    if args.resume and out_path.exists():
        records = read_json(out_path)
        print(f"[resume] {len(records)} records already present in {out_path}")
    done = {str(record["ID"]) for record in records}
    pending = [record for record in prompts if str(record["ID"]) not in done]

    def absorb(record_id: str, reply: str) -> None:
        if is_key:
            sentence, label = parse_completion(reply)
            parsed = [(sentence, label)] if sentence else []
        else:
            parsed = parse_multi_completion(reply, per_response)
        for sub_index, (sentence, label) in enumerate(parsed):
            records.append(
                {
                    "ID": f"{record_id}_{sub_index}" if len(parsed) > 1 else record_id,
                    "sentence": sentence,
                    label_key: label,
                }
            )

    def heartbeat(completed: int, total: int, record_id: str) -> None:
        if args.progress_every and completed % args.progress_every == 0:
            print(f"[{completed}/{total}] ID={record_id} kept={len(records)}")
            if args.checkpoint_every:
                write_json(out_path, records)

    total = len(pending)
    mode = "hf-batch" if getattr(backend, "supports_batch", False) else "api"
    print(f"[run] mode={mode} pending={total} already={len(done)}")

    if getattr(backend, "supports_batch", False):
        # Local HF backbone: generate in batches, which is far faster than
        # decoding one prompt at a time on a single GPU.
        chunk_size = max(1, getattr(args, "batch_size", 8) or 1)
        for start in range(0, total, chunk_size):
            chunk = pending[start : start + chunk_size]
            batch_prompts = [record[prompt_key] for record in chunk]
            try:
                replies = _with_retry(
                    lambda batch=batch_prompts: backend.complete_batch(batch, per_response),
                    args.retries,
                )
            except Exception as exc:  # noqa: BLE001 - e.g. CUDA OOM on a long prompt
                print(f"[warn] batch {start}-{start + len(chunk)} failed ({exc}); "
                      f"falling back to one-by-one")
                replies = []
                for record in chunk:
                    try:
                        replies.append(backend.complete(record[prompt_key], per_response))
                    except Exception as item_exc:  # noqa: BLE001
                        print(f"[warn] ID={record['ID']} failed: {item_exc}")
                        replies.append("")
            for record, reply in zip(chunk, replies):
                absorb(str(record["ID"]), reply)
            heartbeat(start + len(chunk), total, str(chunk[-1]["ID"]))
            if args.sleep:
                time.sleep(args.sleep)
    else:
        workers = max(1, getattr(args, "num_threads", 1) or 1)

        def ask(record):
            prompt = record[prompt_key]
            return _with_retry(
                lambda: [backend.complete(prompt, per_response)], args.retries
            )[0]

        if workers == 1:
            for index, record in enumerate(pending, 1):
                try:
                    reply = ask(record)
                except Exception as exc:  # noqa: BLE001 - provider errors vary
                    print(f"[warn] ID={record['ID']} failed: {exc}")
                    continue
                absorb(str(record["ID"]), reply)
                heartbeat(index, total, str(record["ID"]))
                if args.sleep:
                    time.sleep(args.sleep)
        else:
            finished = 0
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(ask, record): record for record in pending}
                for future in as_completed(futures):
                    record = futures[future]
                    try:
                        reply = future.result()
                    except Exception as exc:  # noqa: BLE001 - provider errors vary
                        print(f"[warn] ID={record['ID']} failed: {exc}")
                        continue
                    absorb(str(record["ID"]), reply)
                    finished += 1
                    heartbeat(finished, total, str(record["ID"]))

    write_json(out_path, records)
    print(f"[done] wrote {len(records)} samples -> {out_path}")
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--type", required=True, choices=["key", "ins", "gen", "aug"])
    parser.add_argument("--domain", required=True, choices=["lap", "res", "res15", "res16"])
    parser.add_argument("--dataset", default="all")
    parser.add_argument("--num_shots", type=int, default=5, choices=[2, 5])
    parser.add_argument("--engine", default="gpt-3.5-turbo-0125",
                        help="label written into file names, e.g. deepseek-v3 / llama-3-8b-instruct")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", default="auto", choices=["auto", "openai", "hf"],
                        help="auto: hf when --model is a local dir, otherwise openai")
    parser.add_argument("--model", default="",
                        help="API model id (deepseek-chat, gpt-3.5-turbo-0125, ...) "
                             "or local directory for --backend hf")
    parser.add_argument("--api_base", default="https://api.openai.com/v1",
                        help="OpenAI-compatible base url, e.g. https://api.deepseek.com")
    parser.add_argument("--api_key", default="")
    parser.add_argument("--device", default="cuda", help="hf backend: cuda / cuda:0 / cpu")
    parser.add_argument("--dtype", default="bfloat16", help="hf backend torch dtype")
    parser.add_argument("--batch_size", type=int, default=8, help="hf backend generation batch")
    parser.add_argument("--max_new_tokens", type=int, default=256,
                        help="hf backend: 160 is enough for key stream, 512 for ins stream")
    parser.add_argument("--max_tokens", type=int, default=0, help="API backend max_tokens (0 = provider default)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--num_threads", type=int, default=1,
                        help="concurrent requests for the API backend")
    parser.add_argument("--timeout", type=int, default=120, help="API request timeout (seconds)")
    parser.add_argument("--system_prompt", default="")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--num_samples", type=int, default=20000, help="key stream only")
    parser.add_argument("--num_examples", type=int, default=4, help="in-context examples")
    parser.add_argument("--k", type=int, default=4, help="samples per response (ins stream)")
    parser.add_argument("--limit", type=int, default=0, help="cap prompts (debug)")
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--progress_every", type=int, default=100)
    parser.add_argument("--checkpoint_every", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rebuild_prompts", action="store_true")
    parser.add_argument("--dry_run", action="store_true", help="offline plumbing test")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
