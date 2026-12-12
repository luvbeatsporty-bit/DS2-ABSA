import argparse
import os

import pandas as pd
import torch
from torch.utils.data import DataLoader

from model.Seq2Seq import Seq2SeqModel
from utils.ABSATokenizer import Tokenizer4ABSA
from utils.data_utils import ABSADataset
from utils.evaluation import extract_spans_instruct, extract_spans_paraphrase
from utils.utils import (
    ckpt_path,
    ensure_parent,
    prediction_file,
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


def build_parser(family):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default=FAMILY_CONFIG[family]["default_model"])
    parser.add_argument("--domain", required=True, choices=["lap", "res", "res15", "res16"])
    parser.add_argument("--dataset", default="all")
    parser.add_argument("--num_shots", type=int, default=5, choices=[2, 5])
    parser.add_argument("--engine", default="gpt-3.5-turbo-0125")
    parser.add_argument("--type", default="mix", choices=["key", "ins", "mix", "gen", "aug"])
    parser.add_argument("--pre_iter", type=int, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_workers", type=int, default=4)
    return parser


def load_data(args, family):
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
                    family,
                )
            )
        )
    return records


def run(family):
    config = FAMILY_CONFIG[family]
    args = build_parser(family).parse_args()
    args.task = "absa"
    seed_everything(args.seed)
    device = torch.device(args.device)
    tokenizer = Tokenizer4ABSA(args.max_len, args.model_path, llm=False)
    records = load_data(args, family)
    dataset = ABSADataset(
        records,
        args,
        tokenizer,
        mode="test",
        output_type=config["output_type"],
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = Seq2SeqModel(args)
    checkpoint = ckpt_path(args.checkpoint, family)
    print(f"Loading checkpoint: {os.path.basename(checkpoint)}")
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.to(device)
    model.eval()

    rows = []
    with torch.no_grad():
        for batch in loader:
            generated = model.model.generate(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                max_length=args.max_len,
            )
            texts = tokenizer.tokenizer.batch_decode(
                generated, skip_special_tokens=True
            )
            for item_id, sentence, text in zip(
                batch["ID"], batch["sentence"], texts
            ):
                pairs = config["extractor"](
                    "absa",
                    text,
                    do_fuzzy="normalization",
                    sent=sentence,
                )
                rows.append(
                    {
                        "ID": str(item_id),
                        "sentence": sentence,
                        "predictions": str(pairs),
                    }
                )

    output = prediction_file(
        family,
        args.domain,
        args.dataset,
        args.num_shots,
        args.engine,
        args.type,
        args.pre_iter + 1,
    )
    pd.DataFrame(rows).to_csv(ensure_parent(output), index=False)
    print(f"Saved {len(rows)} predictions to {output.name}")


__all__ = ["run"]
