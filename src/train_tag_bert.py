import argparse
import gc
import json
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

from model.BertForSL import BertForSequenceLabeling
from utils.ABSATokenizer import Tokenizer4ABSA
from utils.data_utils import ABSADataset
from utils.helper import timeSince
from utils.tagging import tag_f1
from utils.utils import (
    ckpt_path,
    data_file,
    ensure_parent,
    output_path,
    read_json,
    seed_everything,
    synthetic_file,
)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="bert-base-uncased")
    parser.add_argument("--domain", required=True, choices=["lap", "res", "res15", "res16"])
    parser.add_argument("--dataset", default="all")
    parser.add_argument("--mode", required=True, choices=["synthetic_data", "train_sft"])
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--engine", default="gpt-3.5-turbo-0125")
    parser.add_argument("--pre")
    parser.add_argument("--num_shots", type=int, default=5, choices=[2, 5])
    parser.add_argument("--type", default="mix", choices=["key", "ins", "mix", "gen", "aug"])
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--iter", type=int, default=0)
    parser.add_argument("--learning_rate", type=float, default=3e-6)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--val_batch_size", type=int, default=64)
    parser.add_argument("--log_step", type=int, default=30)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--num_warmup_steps", type=int, default=0)
    parser.add_argument(
        "--run_tag",
        default="",
        help=(
            "Optional suffix appended to checkpoint/metric filenames. Used by "
            "diagnostic runs (e.g. learning-rate probes) that must not overwrite "
            "the official paper-config artifacts."
        ),
    )
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument(
        "--mps_cache_clear",
        action="store_true",
        help="After each epoch, run gc.collect() and torch.mps.empty_cache() "
        "to release accumulated MPS cache on Apple Silicon. "
        "Memory management only; does not change training math or config.",
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        help="Resume from a saved full training state. 'auto' (default when flag "
        "present) uses the state file derived from the run config; a path can "
        "be given explicitly. Restores model/optimizer/scheduler/epoch/RNG so "
        "training continues exactly where it stopped.",
    )
    return parser


def load_training_data(args):
    if args.mode == "train_sft":
        if not args.pre:
            raise ValueError("--pre is required for gold SFT")
        records = read_json(
            data_file(args.domain, f"sample{args.num_shots}_{args.dataset}.json")
        )
        # Paper §4.1: "Training samples with explicit aspects are selected as
        # seed data."  Samples without an aspect contain only O tags; in a
        # 2%-shot setting they dominate the CRF objective and can collapse
        # the model towards an all-O prediction.
        kept = [record for record in records if record.get("aspects")]
        print(
            f"[seed-filter] kept {len(kept)}/{len(records)} gold samples "
            "with explicit aspects",
            flush=True,
        )
        return kept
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
                    "tagbert",
                )
            )
        )
    return records


def train_epoch(model, loader, optimizer, scheduler, args, device):
    model.train()
    losses = []
    start = time.time()
    for step, batch in enumerate(loader):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            labels=batch["label_ids"].to(device),
        )
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
        if step % args.log_step == 0 or step == len(loader) - 1:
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
    return float(np.mean(losses))


def evaluate(model, loader, device):
    model.eval()
    losses = []
    rows = []
    with torch.no_grad():
        for batch in loader:
            labels = batch["label_ids"].to(device)
            loss, predictions = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=labels,
            )
            losses.append(loss.item())
            for item_id, sentence, offsets, gold, pred in zip(
                batch["ID"],
                batch["sentence"],
                batch["offsets"],
                labels.cpu(),
                predictions.cpu(),
            ):
                rows.append(
                    {
                        "ID": str(item_id),
                        "sentence": sentence,
                        "offsets": offsets.tolist(),
                        "labels": gold.tolist(),
                        "preds": pred.tolist(),
                    }
                )
    return float(np.mean(losses)), pd.DataFrame(rows)


def checkpoint_name(args):
    prefix = (
        f"{args.domain}_{args.dataset}{args.num_shots}_{args.engine}_"
        f"{args.type}"
    )
    noise = "_noise" if args.noise else ""
    tag = getattr(args, "run_tag", "") or ""
    tag = f"_{tag}" if tag else ""
    if args.mode == "train_sft":
        return f"{prefix}_sft_iter{args.iter}_seed{args.seed}{tag}_best.bin"
    return f"{prefix}_iter{args.iter}{noise}_seed{args.seed}{tag}_best.bin"


def state_name(args):
    """Filename for the full resumable training state (model+optimizer+scheduler)."""
    base = checkpoint_name(args).replace("_best.bin", "")
    return f"{base}_train_state.bin"


def metrics_path(args):
    """Per-run JSONL journal, appended once after every evaluated epoch."""
    stem = checkpoint_name(args)[: -len("_best.bin")]
    return ensure_parent(output_path("metrics", f"tagbert_{stem}.jsonl"))


def append_epoch_metrics(
    args, epoch, train_loss, val_loss, test_loss, val_scores, test_scores,
    best_val, best_test, best_name, is_new_best,
):
    record = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "stage": os.environ.get("DS2_STAGE", ""),
        "family": "tagbert",
        "mode": getattr(args, "mode", ""),
        "iter": getattr(args, "iter", None),
        "epoch": int(epoch),
        "train_loss": float(train_loss),
        "val_loss": float(val_loss),
        "test_loss": float(test_loss),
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
        "best_val_f1": float(best_val),
        "best_test_f1": float(best_test),
        "best_checkpoint": best_name,
        "is_new_best": bool(is_new_best),
        "train_state": state_name(args),
    }
    path = metrics_path(args)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    print(f"Epoch metrics appended: {path}", flush=True)
    return path


_STOP_REQUESTED = {"value": False}


def _handle_stop(signum, frame):
    """SIGTERM/SIGINT from the memory guard: stop after the current epoch."""
    print(f"[memguard] received signal {signum}; will stop after this epoch saves state", flush=True)
    _STOP_REQUESTED["value"] = True


def save_train_state(path, model, optimizer, scheduler, epoch, best_val, best_test, args):
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "best_val": best_val,
        "best_test": best_test,
        "args": {k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool, type(None)))},
        "rng_torch": torch.get_rng_state(),
        "rng_numpy": np.random.get_state(),
        "rng_python": random.getstate(),
    }
    torch.save(state, ensure_parent(ckpt_path(path, "tagbert")))


def main():
    args = build_parser().parse_args()
    args.task = "absa"
    # Register graceful-stop handlers: the memory guard sends SIGTERM when
    # available memory is low. We finish the current epoch, save the full
    # training state, then exit so the run can be resumed later.
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)
    seed_everything(args.seed)
    device = torch.device(args.device)
    tokenizer = Tokenizer4ABSA(args.max_len, args.model_path, llm=False)
    train_data = load_training_data(args)
    val_data = read_json(data_file(args.domain, "dev_all.json"))
    test_data = read_json(data_file(args.domain, "test_all.json"))
    print(
        f"Family: tagbert | Domain: {args.domain} | Iteration: {args.iter} "
        f"| Training samples: {len(train_data)}"
    )

    train_set = ABSADataset(
        train_data, args, tokenizer, output_type="bio", noise=args.noise
    )
    val_set = ABSADataset(val_data, args, tokenizer, output_type="bio")
    test_set = ABSADataset(test_data, args, tokenizer, output_type="bio")
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    model = BertForSequenceLabeling(args, num_labels=9)
    if args.pre:
        checkpoint = ckpt_path(args.pre, "tagbert")
        print(f"Loading checkpoint: {os.path.basename(checkpoint)}")
        model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.to(device)
    parameters = [
        (name, value)
        for name, value in model.named_parameters()
        if value.requires_grad and "pooler" not in name
    ]
    no_decay = ("bias", "LayerNorm.bias", "LayerNorm.weight")
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [
                    value
                    for name, value in parameters
                    if not any(item in name for item in no_decay)
                ],
                "weight_decay": 0.01,
            },
            {
                "params": [
                    value
                    for name, value in parameters
                    if any(item in name for item in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ],
        lr=args.learning_rate,
    )
    total_steps = max(1, len(train_loader) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.num_warmup_steps,
        num_training_steps=total_steps,
    )

    best_val = -1.0
    best_test = 0.0
    start_epoch = 1
    best_name = checkpoint_name(args)
    state_path = state_name(args)

    if args.resume:
        resume_path = state_path if args.resume == "auto" else args.resume
        resume_path = str(ckpt_path(resume_path, "tagbert"))
        if os.path.exists(resume_path):
            print(f"Resuming from full training state: {resume_path}", flush=True)
            state = torch.load(resume_path, map_location=device, weights_only=False)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            best_val = state.get("best_val", -1.0)
            best_test = state.get("best_test", 0.0)
            start_epoch = int(state.get("epoch", 0)) + 1
            if state.get("rng_torch") is not None:
                torch.set_rng_state(state["rng_torch"].cpu())
            if state.get("rng_numpy") is not None:
                np.random.set_state(state["rng_numpy"])
            if state.get("rng_python") is not None:
                random.setstate(state["rng_python"])
            print(
                f"Restored through epoch {start_epoch - 1} | best_val={best_val:.6f} "
                f"| resuming at epoch {start_epoch}",
                flush=True,
            )
        else:
            print(
                f"[resume] state file not found: {resume_path}; starting from scratch",
                flush=True,
            )

    for epoch in range(start_epoch, args.epochs + 1):
        args.current_epoch = epoch
        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler, args, device
        )
        val_loss, val_frame = evaluate(model, val_loader, device)
        test_loss, test_frame = evaluate(model, test_loader, device)
        val_p, val_r, val_f1 = tag_f1(val_frame)
        test_p, test_r, test_f1 = tag_f1(test_frame)
        print(f"Epoch {epoch} - Train loss: {train_loss:.6f}")
        print(
            f"Epoch {epoch} - Val  loss: {val_loss:.6f} "
            f"Precision: {val_p:.6f} Recall: {val_r:.6f} F1: {val_f1:.6f}"
        )
        print(
            f"Epoch {epoch} - Test loss: {test_loss:.6f} "
            f"Precision: {test_p:.6f} Recall: {test_r:.6f} F1: {test_f1:.6f}"
        )
        is_new_best = val_f1 > best_val
        if is_new_best:
            best_val = val_f1
            best_test = test_f1
        append_epoch_metrics(
            args, epoch, train_loss, val_loss, test_loss,
            (val_p, val_r, val_f1), (test_p, test_r, test_f1),
            best_val, best_test, best_name, is_new_best,
        )
        if is_new_best:
            torch.save(
                model.state_dict(),
                ensure_parent(ckpt_path(best_name, "tagbert")),
            )
            print(f"Best checkpoint: {best_name}")

        # Always persist a full resumable state at the end of every epoch.
        save_train_state(
            state_path, model, optimizer, scheduler, epoch, best_val, best_test, args
        )
        print(f"[resume] full training state saved through epoch {epoch}", flush=True)

        if args.mps_cache_clear:
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()
            print(f"[memguard] epoch {epoch}: gc.collect() + mps.empty_cache() done", flush=True)

        if _STOP_REQUESTED["value"]:
            print(
                f"[memguard] stop requested: completed epoch {epoch} is fully saved; "
                f"resume with --resume to continue from epoch {epoch + 1}",
                flush=True,
            )
            break

    print(
        f"Best Val F1: {best_val:.6f} | Paired Test F1: {best_test:.6f} "
        f"| Checkpoint: {best_name}"
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    main()
