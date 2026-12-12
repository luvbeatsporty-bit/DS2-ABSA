#!/usr/bin/env python
"""Score one checkpoint with the three metrics used in Table 5 of DS2-ABSA.

Table 5 reports, for every synthetic stream, the text-label alignment of a
model trained on that stream only:

    Asp   F1 over aspect terms (polarity ignored)
    Senti macro-F1 over sentiment polarities
    Pair  F1 over (aspect, polarity) pairs

The repository's training loop only tracked the pair-level F1, so this script
exists to (a) score already-trained checkpoints without retraining and
(b) provide the canonical numbers that go into the table.

Examples
--------
# Score the best checkpoint of one Table-5 cell (name stem is enough)
python scripts/eval_table5.py --domain lap --type key --iter 0

# Refined cell, on both dev and test, dump to a jsonl journal
python scripts/eval_table5.py --domain res --type ins --iter 1 --split both \
    --out logs/table5/table5_metrics.jsonl

# Score a dumped prediction CSV instead of re-running the model
python scripts/eval_table5.py --preds_csv outputs/predictions/...csv --domain lap
"""

import argparse
import json
import os
import sys
from argparse import Namespace
from datetime import datetime

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.Seq2Seq import Seq2SeqModel  # noqa: E402
from utils.ABSATokenizer import Tokenizer4ABSA  # noqa: E402
from utils.data_utils import ABSADataset  # noqa: E402
from utils.evaluation import cal_metrics  # noqa: E402
from utils.seq2seq_train import FAMILY_CONFIG, evaluate  # noqa: E402
from utils.utils import ckpt_path, data_file, ensure_parent, read_json  # noqa: E402

FAMILY = "instructabsa"


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", default=FAMILY, choices=sorted(FAMILY_CONFIG))
    parser.add_argument("--domain", required=True, choices=["lap", "res", "res15", "res16"])
    parser.add_argument("--dataset", default="all")
    parser.add_argument("--engine", default="gpt-3.5-turbo-0125")
    parser.add_argument("--num_shots", type=int, default=5, choices=[2, 5])
    parser.add_argument("--type", default="key", choices=["key", "ins", "mix", "gen", "aug"])
    parser.add_argument("--iter", type=int, default=0)
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--ckpt", default=None,
        help="Checkpoint path, or its file name, or the name stem "
             "(e.g. res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123). "
             "Defaults to the best checkpoint implied by the other flags.",
    )
    parser.add_argument("--model_path", default=None, help="Backbone; defaults to DS2_INSTRUCT_MODEL / family default.")
    parser.add_argument("--split", default="test", choices=["dev", "test", "both"])
    parser.add_argument("--limit", type=int, default=0, help="Only score the first N sentences (smoke tests).")
    parser.add_argument("--max_len", type=int, default=108)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--generate_chunk", type=int, default=32)
    parser.add_argument("--preds_csv", default=None,
                        help="Score an existing prediction CSV (ID,sentence,labels,preds) instead of a model.")
    parser.add_argument("--data_json", default=None,
                        help="Score a JSON dataset directly (label-alignment mode). "
                             "Records must have sentence + aspects/targets, same schema as gold data.")
    parser.add_argument("--dump_preds", default=None,
                        help="Write the generated (ID,sentence,labels,preds) rows to this CSV.")
    parser.add_argument("--out", default=None, help="Append the result as one JSON line to this file.")
    return parser


def checkpoint_stem(args):
    prefix = f"{args.domain}_{args.dataset}{args.num_shots}_{args.engine}_{args.type}"
    if args.noise:
        return f"{prefix}_iter{args.iter}_noise_seed{args.seed}"
    return f"{prefix}_iter{args.iter}_seed{args.seed}"


def resolve_checkpoint(args, family):
    if args.ckpt is None:
        name = checkpoint_stem(args) + "_best.bin"
        path = ckpt_path(name, family)
        return str(path)
    if os.path.isabs(args.ckpt) or os.path.exists(args.ckpt):
        return args.ckpt
    # A bare file name or a stem both work; ckpt_path resolves relative to
    # outputs/checkpoints/<family>/ unless the path is already concrete.
    name = args.ckpt if args.ckpt.endswith(".bin") else args.ckpt + "_best.bin"
    return str(ckpt_path(name, family))


def build_runtime_args(args):
    return Namespace(
        max_len=args.max_len,
        batch_size=args.batch_size,
        val_batch_size=args.batch_size,
        generate_chunk=args.generate_chunk,
        eval_cache_clear="epoch",
        non_blocking_transfer=torch.cuda.is_available(),
        num_workers=args.num_workers,
        task="absa",
    )


def load_dataset(split, args, tokenizer, output_type):
    if getattr(args, "data_json", None):
        records = read_json(args.data_json)
    else:
        records = read_json(data_file(args.domain, f"{split}_all.json"))
    if args.limit:
        records = records[: args.limit]
    dataset = ABSADataset(records, args, tokenizer, output_type=output_type)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    return records, loader


def score_frame(frame, tokenizer, extractor, do_fuzzy="normalization"):
    return cal_metrics(frame, tokenizer, extractor, do_fuzzy=do_fuzzy)


def print_scores(tag, metrics):
    senti = metrics["senti"]
    print(
        f"[{tag}] Asp F1 {metrics['asp']['f1'] * 100:.2f} | "
        f"Senti macro-F1 {senti['macro_f1'] * 100:.2f} "
        f"(3-class {senti['macro_f1_3class'] * 100:.2f}) | "
        f"Pair F1 {metrics['pair']['f1'] * 100:.2f} | "
        f"pairs gold/pred {metrics['counts']['gold_pairs']}/{metrics['counts']['pred_pairs']}",
        flush=True,
    )


def main():
    args = build_parser().parse_args()
    args.task = "absa"
    config = FAMILY_CONFIG[args.family]
    model_path = args.model_path or os.environ.get("DS2_INSTRUCT_MODEL") or config["default_model"]
    result = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "family": args.family,
        "domain": args.domain,
        "type": args.type,
        "iter": args.iter,
        "noise": bool(args.noise),
        "seed": args.seed,
        "split": args.split,
        "limit": args.limit,
        "data_json": getattr(args, "data_json", None),
        "checkpoint": None,
    }

    if args.preds_csv:
        frame = pd.read_csv(args.preds_csv)
        frame["labels"] = frame["labels"].fillna("none")
        frame["preds"] = frame["preds"].fillna("none")
        tokenizer = None
        result["checkpoint"] = f"csv:{args.preds_csv}"
        scores = {"csv": score_frame(frame, tokenizer, config["extractor"])}
        print_scores("csv", scores["csv"])
        result["scores"] = scores
    else:
        device = torch.device(args.device)
        ckpt = resolve_checkpoint(args, args.family)
        if not os.path.exists(ckpt):
            raise FileNotFoundError(
                f"Checkpoint not found: {ckpt}\n"
                "Train the cell first (scripts/run_table5.sh) or pass --ckpt explicitly."
            )
        tokenizer = Tokenizer4ABSA(args.max_len, model_path, llm=False)
        runtime = build_runtime_args(args)
        model = Seq2SeqModel(Namespace(model_path=model_path, max_len=args.max_len, task="absa"))
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.to(device)
        print(f"Loaded checkpoint: {ckpt}", flush=True)

        splits = ["dev", "test"] if args.split == "both" else [args.split]
        scores = {}
        for split in splits:
            records, loader = load_dataset(split, args, tokenizer, config["output_type"])
            frame = evaluate(model, loader, tokenizer.tokenizer, device, args.max_len, runtime)
            if args.dump_preds:
                suffix = "" if len(splits) == 1 else f".{split}"
                dump_path = ensure_parent(args.dump_preds + suffix + ".csv")
                frame.to_csv(dump_path, index=False)
                print(f"Dumped predictions: {dump_path}", flush=True)
            scores[split] = score_frame(frame, tokenizer, config["extractor"])
            print_scores(f"{args.domain} {args.type} iter{args.iter} {split} n={len(records)}",
                         scores[split])
        result["checkpoint"] = ckpt
        result["scores"] = scores

    if args.out:
        path = ensure_parent(args.out)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(f"Appended: {path}", flush=True)
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
