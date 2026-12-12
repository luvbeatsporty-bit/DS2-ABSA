import argparse
import os

import pandas as pd
import torch
from torch.utils.data import DataLoader

from model.BertForSL import BertForSequenceLabeling
from utils.ABSATokenizer import Tokenizer4ABSA
from utils.data_utils import ABSADataset
from utils.tagging import decode_tag_sequence
from utils.utils import (
    ckpt_path,
    ensure_parent,
    prediction_file,
    read_json,
    seed_everything,
    synthetic_file,
)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="bert-base-uncased")
    parser.add_argument("--domain", required=True, choices=["lap", "res", "res15", "res16"])
    parser.add_argument("--dataset", default="all")
    parser.add_argument("--num_shots", type=int, default=5, choices=[2, 5])
    parser.add_argument("--engine", default="gpt-3.5-turbo-0125")
    parser.add_argument("--type", default="mix", choices=["key", "ins", "mix", "gen", "aug"])
    parser.add_argument("--pre_iter", type=int, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_workers", type=int, default=4)
    return parser


def main():
    args = build_parser().parse_args()
    args.task = "absa"
    seed_everything(args.seed)
    device = torch.device(args.device)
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
                    args.pre_iter,
                    "tagbert",
                )
            )
        )

    tokenizer = Tokenizer4ABSA(args.max_len, args.model_path, llm=False)
    dataset = ABSADataset(records, args, tokenizer, mode="test", output_type="bio")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = BertForSequenceLabeling(args, num_labels=9)
    checkpoint = ckpt_path(args.checkpoint, "tagbert")
    print(f"Loading checkpoint: {os.path.basename(checkpoint)}")
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.to(device)
    model.eval()

    rows = []
    with torch.no_grad():
        for batch in loader:
            predictions = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).cpu()
            for item_id, sentence, offsets, labels in zip(
                batch["ID"], batch["sentence"], batch["offsets"], predictions
            ):
                pairs = decode_tag_sequence(
                    labels.tolist(), offsets.tolist(), sentence
                )
                rows.append(
                    {
                        "ID": str(item_id),
                        "sentence": sentence,
                        "predictions": str(pairs),
                    }
                )

    output = prediction_file(
        "tagbert",
        args.domain,
        args.dataset,
        args.num_shots,
        args.engine,
        args.type,
        args.pre_iter + 1,
    )
    pd.DataFrame(rows).to_csv(ensure_parent(output), index=False)
    print(f"Saved {len(rows)} predictions to {output.name}")


if __name__ == "__main__":
    main()
