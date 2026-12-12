import argparse
import gc
import json
import math
import os
import random
import signal
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from model.Seq2Seq import Seq2SeqModel
from utils.ABSATokenizer import Tokenizer4ABSA
from utils.data_utils import ABSADataset
from utils.evaluation import (
    cal_metrics,
    extract_spans_instruct,
    extract_spans_paraphrase,
)
from utils.helper import timeSince
from utils.utils import (
    ckpt_path,
    data_file,
    ensure_parent,
    output_path,
    read_json,
    seed_everything,
    synthetic_file,
)


FAMILY_CONFIG = {
    "paraphrase": {
        "default_model": "t5-base",
        "output_type": "paraphrase",
        "extractor": extract_spans_paraphrase,
    },
    "instructabsa": {
        "default_model": "allenai/tk-instruct-large-def-pos",
        "output_type": "instruct",
        "extractor": extract_spans_instruct,
    },
}


STOP_REQUESTED = False


def handle_stop_signal(signum, frame):
    global STOP_REQUESTED
    if not STOP_REQUESTED:
        STOP_REQUESTED = True
        print(f"Stop signal {signum} received; saving state at the next safe point.", flush=True)


def get_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    # Only capture MPS RNG when the backend actually exists. On CUDA-only builds
    # torch.mps exposes the function but raises if MPS is not compiled in.
    mps_available = (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    )
    if mps_available and hasattr(torch.mps, "get_rng_state"):
        state["mps"] = torch.mps.get_rng_state()
    return state


def set_rng_state(state):
    if not state:
        return

    def cpu_tensor(value):
        return value.cpu() if torch.is_tensor(value) else value

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(cpu_tensor(state["torch"]))
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([cpu_tensor(item) for item in state["cuda"]])
    # A checkpoint saved on Apple Silicon carries an MPS RNG state. On a CUDA-only
    # machine the MPS backend is absent, so restoring it would raise. Skip when the
    # backend is unavailable (runtime compatibility only; no effect on training math).
    mps_available = (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    )
    if "mps" in state and mps_available and hasattr(torch.mps, "set_rng_state"):
        torch.mps.set_rng_state(cpu_tensor(state["mps"]))


def move_optimizer_state(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def release_memory(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def build_parser(family):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default=FAMILY_CONFIG[family]["default_model"])
    parser.add_argument("--domain", required=True, choices=["lap", "res", "res15", "res16"])
    parser.add_argument("--dataset", default="all")
    parser.add_argument("--mode", required=True, choices=["synthetic_data", "train_sft"])
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--engine", default="gpt-3.5-turbo-0125")
    parser.add_argument("--pre")
    parser.add_argument("--resume", nargs="?", const="auto", default=None)
    parser.add_argument("--num_shots", type=int, default=5, choices=[2, 5])
    parser.add_argument("--type", default="mix", choices=["key", "ins", "mix", "gen", "aug"])
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--iter", type=int, default=0)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--learning_rate", type=float, default=3e-5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--val_batch_size", type=int, default=64)
    parser.add_argument("--log_step", type=int, default=30)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--num_warmup_steps", type=int, default=0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument(
        "--select_metric", choices=["pair", "asp", "senti"], default="pair",
        help="Validation metric used to pick the best checkpoint. 'pair' (default) "
             "reproduces the historical behaviour; 'asp'/'senti' are needed when "
             "the experiment is scored on those columns (Table 5 analysis).",
    )
    parser.add_argument(
        "--no_save_state", action="store_true",
        help="Do not write the *_train_state.bin resume file. A 770M model with "
             "Adam states costs ~9 GB per run; disable this on tight disks. "
             "Interrupted runs cannot resume, they restart from epoch 1.",
    )
    parser.add_argument(
        "--grad_accum_steps", type=int, default=1,
        help="Gradient accumulation steps. effective_batch = batch_size * grad_accum_steps. "
             "Default 1 keeps legacy behavior unchanged.",
    )
    # ---- Runtime-only performance switches (no effect on model/training math) ----
    # These only change HOW data is moved and how often CUDA caches are cleared;
    # defaults preserve the original behavior exactly.
    parser.add_argument(
        "--generate_chunk", type=int, default=8,
        help="Batch size for generation inside evaluate(). Larger values use more GPU "
             "memory but are faster. Default 8 preserves legacy behavior.",
    )
    parser.add_argument(
        "--eval_cache_clear", choices=["chunk", "epoch", "never"], default="chunk",
        help="When to call empty_cache() during evaluation. 'chunk' = every chunk "
             "(legacy, slow on CUDA); 'epoch' = once per evaluate(); 'never' = rely on "
             "PyTorch allocator. Default 'chunk' preserves legacy behavior.",
    )
    parser.add_argument(
        "--persistent_workers", action="store_true",
        help="Keep DataLoader workers alive across epochs (avoids respawn cost).",
    )
    parser.add_argument(
        "--prefetch_factor", type=int, default=2,
        help="Number of batches each DataLoader worker prefetches. Default 2 is PyTorch default.",
    )
    parser.add_argument(
        "--non_blocking_transfer", action="store_true",
        help="Use non_blocking=True for host->device tensor copies (works with pin_memory).",
    )
    parser.add_argument(
        "--tf32", action="store_true",
        help="Enable TF32 matmul/cudnn kernels on Ampere+ GPUs (e.g. RTX 4080). "
             "Runtime kernel choice only; may cause tiny numeric differences.",
    )
    parser.add_argument(
        "--cudnn_benchmark", action="store_true",
        help="Let cuDNN benchmark pick fastest convolution algorithms. Runtime only.",
    )
    return parser


def load_training_data(args, family):
    if args.mode == "train_sft":
        # Gold SFT in the DS2-ABSA pipeline starts from a previous student
        # checkpoint (--pre). The Origin baseline, however, must train directly
        # from the pretrained backbone, so --pre stays optional here: the model
        # is already initialised from --model_path.
        return read_json(
            data_file(args.domain, f"sample{args.num_shots}_{args.dataset}.json")
        )

    data_types = ["key", "ins"] if args.type == "mix" else [args.type]
    records = []
    for data_type in data_types:
        records.extend(
            read_json(
                synthetic_file(
                    args.domain,
                    args.dataset,
                    args.num_shots,
                    args.engine,
                    data_type,
                    args.iter,
                    family,
                )
            )
        )
    return records


def train_epoch(model, loader, optimizer, scheduler, args, device):
    model.train()
    losses = []
    start = time.time()
    use_bf16 = args.bf16 and device.type == "cuda"
    accum_steps = max(1, getattr(args, "grad_accum_steps", 1))
    non_blocking = bool(getattr(args, "non_blocking_transfer", False))
    optimizer.zero_grad(set_to_none=True)
    pending = 0
    for step, batch in enumerate(loader):
        if STOP_REQUESTED:
            break
        input_ids = batch["input_ids"].to(device, non_blocking=non_blocking)
        attention_mask = batch["attention_mask"].to(device, non_blocking=non_blocking)
        labels = batch["de_labels"].to(device, non_blocking=non_blocking)
        with torch.cuda.amp.autocast(enabled=use_bf16, dtype=torch.bfloat16):
            loss = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
        # Normalize by accumulation steps so the effective-batch gradient scale
        # matches a single large batch (paper BS32 via micro8 x accum4).
        (loss / accum_steps).backward()
        losses.append(loss.item())
        pending += 1
        is_last = step == len(loader) - 1
        if pending == accum_steps or is_last:
            grad_norm = nn.utils.clip_grad_norm_(
                model.parameters(), args.max_grad_norm
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            pending = 0
        else:
            grad_norm = torch.tensor(0.0)
        if step % args.log_step == 0 or is_last:
            print(
                "Epoch: [{0}][{1}/{2}] Elapsed {3} Loss: {4:.4f} "
                "Grad: {5:.4f} LR: {6:.8f}".format(
                    args.current_epoch,
                    step,
                    len(loader),
                    timeSince(start, (step + 1) / len(loader)),
                    loss.item(),
                    float(grad_norm),
                    scheduler.get_last_lr()[0],
                )
            )
    mean_loss = float(np.mean(losses)) if losses else float("nan")
    return mean_loss, STOP_REQUESTED


def evaluate(model, loader, tokenizer, device, max_len, args=None):
    model.eval()
    rows = []
    generate_chunk = max(1, getattr(args, "generate_chunk", 8)) if args is not None else 8
    cache_clear = getattr(args, "eval_cache_clear", "chunk") if args is not None else "chunk"
    non_blocking = bool(getattr(args, "non_blocking_transfer", False)) if args is not None else False
    with torch.no_grad():
        for batch in loader:
            if STOP_REQUESTED:
                break
            input_ids = batch["input_ids"].to(device, non_blocking=non_blocking)
            attention_mask = batch["attention_mask"].to(device, non_blocking=non_blocking)
            label_ids = batch["de_labels"].clone()
            label_ids[label_ids == -100] = tokenizer.pad_token_id
            labels = tokenizer.batch_decode(label_ids, skip_special_tokens=True)
            for start in range(0, input_ids.size(0), generate_chunk):
                if STOP_REQUESTED:
                    break
                end = min(start + generate_chunk, input_ids.size(0))
                generated = model.model.generate(
                    input_ids=input_ids[start:end],
                    attention_mask=attention_mask[start:end],
                    max_length=max_len,
                )
                predictions = tokenizer.batch_decode(generated, skip_special_tokens=True)
                rows.extend(
                    zip(
                        batch["ID"][start:end],
                        batch["sentence"][start:end],
                        labels[start:end],
                        predictions,
                    )
                )
                del generated, predictions
                if cache_clear == "chunk":
                    release_memory(device)
            del input_ids, attention_mask, label_ids, labels
    if cache_clear == "epoch":
        release_memory(device)
    return pd.DataFrame(rows, columns=["ID", "sentence", "labels", "preds"])


def checkpoint_name(args):
    prefix = (
        f"{args.domain}_{args.dataset}{args.num_shots}_{args.engine}_"
        f"{args.type}"
    )
    noise = "_noise" if args.noise else ""
    if args.mode == "train_sft":
        return f"{prefix}_sft_iter{args.iter}_seed{args.seed}_best.bin"
    return f"{prefix}_iter{args.iter}{noise}_seed{args.seed}_best.bin"


def state_name(args):
    return checkpoint_name(args).replace("_best.bin", "_train_state.bin")


def metrics_path(args, family):
    """Per-run JSONL journal; appended once after every evaluated epoch."""
    stem = checkpoint_name(args)[: -len("_best.bin")]
    return ensure_parent(output_path("metrics", f"{family}_{stem}.jsonl"))


def append_epoch_metrics(
    args, family, epoch, train_loss, val_scores, test_scores,
    best_val, best_test, best_name, is_new_best,
    val_metrics=None, test_metrics=None, select_metric="pair",
):
    """Flush one compact record per epoch so interrupted runs keep their results."""
    record = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "stage": os.environ.get("DS2_STAGE", ""),
        "family": family,
        "mode": getattr(args, "mode", ""),
        "iter": getattr(args, "iter", None),
        "type": getattr(args, "type", ""),
        "noise": bool(getattr(args, "noise", False)),
        "epoch": int(epoch),
        "train_loss": None if train_loss is None else float(train_loss),
        "val": {
            "precision": float(val_scores[0]),
            "recall": float(val_scores[1]),
            "f1": float(val_scores[2]),
        },
        "test": {
            "precision": float(test_scores[0]),
            "recall": float(test_scores[1]),
            "f1": float(test_scores[2]),
        },
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "select_metric": select_metric,
        "best_val_f1": float(best_val),
        "best_test_f1": float(best_test),
        "best_checkpoint": best_name,
        "is_new_best": bool(is_new_best),
        "train_state": state_name(args),
    }
    path = metrics_path(args, family)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    print(f"Epoch metrics appended: {path}", flush=True)
    return path


def save_train_state(
    args, family, model, optimizer, scheduler, next_epoch, best_val, best_test,
    best_name, pending_eval_epoch=None,
):
    if getattr(args, "no_save_state", False):
        # Resume support is deliberately traded for disk: the fp32 optimizer
        # states of a 770M seq2seq model are ~9 GB, which is larger than the
        # free space some reproduction boxes have for a whole table.
        print(
            f"Training state skipped (--no_save_state); finished epoch {next_epoch - 1}",
            flush=True,
        )
        return
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "next_epoch": int(next_epoch),
        "best_val": float(best_val),
        "best_test": float(best_test),
        "best_name": best_name,
        "pending_eval_epoch": pending_eval_epoch,
        "rng": get_rng_state(),
        "args": {
            "model_path": args.model_path,
            "domain": args.domain,
            "dataset": args.dataset,
            "mode": args.mode,
            "seed": args.seed,
            "engine": args.engine,
            "num_shots": args.num_shots,
            "type": args.type,
            "noise": args.noise,
            "iter": args.iter,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "grad_accum_steps": getattr(args, "grad_accum_steps", 1),
            "max_len": args.max_len,
        },
    }
    path = ensure_parent(ckpt_path(state_name(args), family))
    torch.save(state, path)
    print(f"Training state saved: {os.path.basename(path)} (next epoch {next_epoch})", flush=True)


def run(family):
    global STOP_REQUESTED
    config = FAMILY_CONFIG[family]
    args = build_parser(family).parse_args()
    args.task = "absa"
    STOP_REQUESTED = False
    signal.signal(signal.SIGTERM, handle_stop_signal)
    signal.signal(signal.SIGINT, handle_stop_signal)
    seed_everything(args.seed)
    # ---- Runtime backend switches (kernel selection only, no math/logic change) ----
    if getattr(args, "tf32", False) and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("TF32 kernels enabled.", flush=True)
    if getattr(args, "cudnn_benchmark", False):
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        print("cuDNN benchmark enabled.", flush=True)
    device = torch.device(args.device)
    tokenizer = Tokenizer4ABSA(args.max_len, args.model_path, llm=False)
    train_data = load_training_data(args, family)
    val_data = read_json(data_file(args.domain, "dev_all.json"))
    test_data = read_json(data_file(args.domain, "test_all.json"))
    print(
        f"Family: {family} | Domain: {args.domain} | Iteration: {args.iter} "
        f"| Training samples: {len(train_data)}"
    )

    train_set = ABSADataset(
        train_data,
        args,
        tokenizer,
        output_type=config["output_type"],
        noise=args.noise,
    )
    val_set = ABSADataset(val_data, args, tokenizer, output_type=config["output_type"])
    test_set = ABSADataset(test_data, args, tokenizer, output_type=config["output_type"])
    pin_memory = device.type == "cuda"
    persistent = bool(getattr(args, "persistent_workers", False)) and args.num_workers > 0
    prefetch = max(1, getattr(args, "prefetch_factor", 2))
    loader_common = dict(
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    # prefetch_factor/persistent_workers are only valid with worker processes;
    # passing them with num_workers=0 (CPU / MPS runs) raises in torch>=2.0.
    if args.num_workers > 0:
        loader_common["persistent_workers"] = persistent
        loader_common["prefetch_factor"] = prefetch
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        **loader_common,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.val_batch_size,
        shuffle=False,
        **loader_common,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.val_batch_size,
        shuffle=False,
        **loader_common,
    )

    model = Seq2SeqModel(args)
    if args.pre:
        print(f"Loading checkpoint: {os.path.basename(args.pre)}")
        model.load_state_dict(
            torch.load(ckpt_path(args.pre, family), map_location=device)
        )
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    accum_steps = max(1, getattr(args, "grad_accum_steps", 1))
    # Scheduler steps on optimizer updates, not micro-batches. With grad
    # accumulation this keeps the LR schedule identical to a true BS32 run.
    steps_per_epoch = max(1, math.ceil(len(train_loader) / accum_steps))
    total_steps = max(1, steps_per_epoch * args.epochs)
    print(
        f"Batch config: micro_bs={args.batch_size} x accum={accum_steps} "
        f"= effective_bs={args.batch_size * accum_steps} | "
        f"steps/epoch={steps_per_epoch} | total_steps={total_steps}",
        flush=True,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.num_warmup_steps,
        num_training_steps=total_steps,
    )

    best_val = -1.0
    best_test = 0.0
    best_name = checkpoint_name(args)
    start_epoch = 1
    state = {}
    resume_requested = bool(args.resume)
    if resume_requested:
        resume_name = state_name(args) if args.resume == "auto" else args.resume
        resume_path = ckpt_path(resume_name, family)
        if not os.path.exists(resume_path):
            if args.resume == "auto":
                print(
                    f"Resume state not found: {os.path.basename(resume_path)}; "
                    "starting a fresh run.",
                    flush=True,
                )
                resume_requested = False
                args.resume = None
            else:
                raise FileNotFoundError(f"Resume state not found: {resume_path}")
    if resume_requested:
        state = torch.load(resume_path, map_location="cpu")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        move_optimizer_state(optimizer, device)
        scheduler.load_state_dict(state["scheduler"])
        set_rng_state(state.get("rng"))
        start_epoch = int(state["next_epoch"])
        best_val = float(state["best_val"])
        best_test = float(state["best_test"])
        best_name = state.get("best_name", best_name)
        print(
            f"Resumed from {os.path.basename(resume_path)} at epoch {start_epoch} "
            f"(best Val F1 {best_val:.6f})",
            flush=True,
        )

    def evaluate_and_record(epoch, train_loss=None):
        nonlocal best_val, best_test, best_name
        val_frame = evaluate(
            model, val_loader, tokenizer.tokenizer, device, args.max_len, args
        )
        test_frame = evaluate(
            model, test_loader, tokenizer.tokenizer, device, args.max_len, args
        )
        if STOP_REQUESTED:
            save_train_state(
                args, family, model, optimizer, scheduler, epoch + 1,
                best_val, best_test, best_name, pending_eval_epoch=epoch,
            )
            print(
                "Stopped during evaluation; trained epoch is preserved and "
                "evaluation will be repeated after resume.",
                flush=True,
            )
            return False
        val_metrics = cal_metrics(
            val_frame,
            tokenizer,
            config["extractor"],
            do_fuzzy="normalization",
        )
        test_metrics = cal_metrics(
            test_frame,
            tokenizer,
            config["extractor"],
            do_fuzzy="normalization",
        )
        val_p = val_metrics["pair"]["precision"]
        val_r = val_metrics["pair"]["recall"]
        val_f1 = val_metrics["pair"]["f1"]
        test_p = test_metrics["pair"]["precision"]
        test_r = test_metrics["pair"]["recall"]
        test_f1 = test_metrics["pair"]["f1"]
        if train_loss is not None:
            print(f"Epoch {epoch} - Train loss: {train_loss:.6f}")
        print(
            f"Epoch {epoch} - Val  Precision: {val_p:.6f} "
            f"Recall: {val_r:.6f} F1: {val_f1:.6f}"
        )
        print(
            f"Epoch {epoch} - Test Precision: {test_p:.6f} "
            f"Recall: {test_r:.6f} F1: {test_f1:.6f}"
        )
        print(
            f"Epoch {epoch} - Val  Asp F1: {val_metrics['asp']['f1']:.6f} "
            f"Senti macro-F1: {val_metrics['senti']['macro_f1']:.6f} "
            f"Pair F1: {val_metrics['pair']['f1']:.6f}"
        )
        print(
            f"Epoch {epoch} - Test Asp F1: {test_metrics['asp']['f1']:.6f} "
            f"Senti macro-F1: {test_metrics['senti']['macro_f1']:.6f} "
            f"Pair F1: {test_metrics['pair']['f1']:.6f}"
        )
        select_metric = getattr(args, "select_metric", "pair")
        if select_metric == "asp":
            val_select = val_metrics["asp"]["f1"]
        elif select_metric == "senti":
            val_select = val_metrics["senti"]["macro_f1"]
        else:
            val_select = val_f1
        is_new_best = val_select > best_val
        if is_new_best:
            best_val = val_select
            best_test = test_f1
        append_epoch_metrics(
            args, family, epoch, train_loss,
            (val_p, val_r, val_f1), (test_p, test_r, test_f1),
            best_val, best_test, best_name, is_new_best,
            val_metrics=val_metrics, test_metrics=test_metrics,
            select_metric=select_metric,
        )
        if is_new_best:
            if os.environ.get("DS2_SKIP_CKPT") == "1":
                print(f"Best checkpoint skipped (DS2_SKIP_CKPT=1): {best_name}")
            else:
                torch.save(
                    model.state_dict(),
                    ensure_parent(ckpt_path(best_name, family)),
                )
                print(f"Best checkpoint: {best_name}")
        save_train_state(
            args, family, model, optimizer, scheduler, epoch + 1,
            best_val, best_test, best_name, pending_eval_epoch=None,
        )
        release_memory(device)
        return True

    pending_eval = state.get("pending_eval_epoch") if args.resume else None
    if pending_eval is not None:
        pending_eval = int(pending_eval)
        print(f"Resuming pending evaluation for epoch {pending_eval}", flush=True)
        if not evaluate_and_record(pending_eval):
            print("Resume stopped before training the next epoch.", flush=True)
            return

    for epoch in range(start_epoch, args.epochs + 1):
        args.current_epoch = epoch
        loss, train_interrupted = train_epoch(
            model, train_loader, optimizer, scheduler, args, device
        )
        if train_interrupted:
            save_train_state(
                args, family, model, optimizer, scheduler, epoch,
                best_val, best_test, best_name,
            )
            print("Stopped during training; completed epochs are preserved.", flush=True)
            break

        save_train_state(
            args, family, model, optimizer, scheduler, epoch + 1,
            best_val, best_test, best_name, pending_eval_epoch=epoch,
        )
        if not evaluate_and_record(epoch, loss):
            break

    print(
        f"Best Val {getattr(args, 'select_metric', 'pair')} score: {best_val:.6f} "
        f"| Paired Test F1: {best_test:.6f} | Checkpoint: {best_name}"
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()


__all__ = ["run"]
