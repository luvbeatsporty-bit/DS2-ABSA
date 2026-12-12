import argparse
import ast
import difflib
import os
import re
import sys
from pathlib import Path

# Allow both ``python -m postprocess.label_refine`` and a direct
# ``python postprocess/label_refine.py`` invocation.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
from fuzzywuzzy import process
from nltk import word_tokenize
from nltk.util import ngrams

from utils.utils import (
    data_type_name,
    env_path,
    normalized_output_file,
    prediction_file,
    read_json,
    refined_output_file,
    synthetic_file,
    write_json,
)


SENTIMENTS = {"positive", "negative", "neutral", "conflict"}


def fuzzy_matching(sentence, predicted, split=False):
    tokens = sentence.split() if split else word_tokenize(sentence)
    width = len(predicted.split())
    candidates = [
        " ".join(group)
        for size in range(1, width + 2)
        for group in ngrams(tokens, size)
    ]
    if not candidates:
        return predicted
    match = process.extractOne(predicted, candidates)
    if match:
        return match[0]
    return difflib.get_close_matches(predicted, candidates, 1, cutoff=0)[0]


def pattern_for(aspect, fuzzy=False):
    left = ["(", "'", '"', "<"] if fuzzy else ["(", "'", '"', "<", "$"]
    if aspect[-1] in [")", "'", '"', "+", ">"] or aspect[0] in left:
        prefix = r'''(?<![\w"'()<])''' if fuzzy else r'''(?<![\w"'()<$])'''
        return prefix + re.escape(aspect) + r'''(?![\w"'()+>])'''
    if aspect[-1] == ".":
        return r"\b" + re.escape(aspect) + r"(?![\w.])"
    return r"\b" + re.escape(aspect) + r"\b"


def clean_fuzzy_aspect(aspect):
    aspect = aspect.replace(" 's", "'s")
    aspect = aspect.replace(" , ", ", ")
    aspect = aspect.replace(" ) ", ") ").replace(" ( ", " (")
    aspect = aspect.replace(" > ", ">").replace(" < ", "<")
    aspect = aspect.replace("`` ", '"').replace(" ''", '"')
    if aspect.endswith("-"):
        aspect = aspect[:-1]
    return aspect


def locate_aspect(sentence, aspect):
    matches = list(re.finditer(pattern_for(aspect), sentence))
    if matches:
        return matches[0], aspect
    aspect = clean_fuzzy_aspect(fuzzy_matching(sentence, aspect))
    unbalanced = (
        aspect.count("(") != aspect.count(")")
        or aspect.count('"') % 2 == 1
        or " ' " in aspect
        or aspect.count("<") != aspect.count(">")
    )
    if unbalanced:
        aspect = fuzzy_matching(sentence, aspect, split=True)
        if aspect.endswith((",", ".", "!", "?")):
            aspect = aspect[:-1]
    if not aspect:
        return None
    matches = list(re.finditer(pattern_for(aspect, fuzzy=True), sentence))
    if not matches:
        return None
    return matches[0], aspect


def normalize(records, initial=False):
    output = []
    for record in records:
        sentence = record["sentence"]
        masked = sentence
        aspects = []
        for pair in record["label"]:
            if not isinstance(pair, (list, tuple)) or len(pair) < 2:
                continue
            aspect = str(pair[0]).strip()
            sentiment = str(pair[1]).lower()
            if initial and sentiment not in SENTIMENTS:
                continue
            if not aspect:
                continue
            if initial and aspect.lower().replace(" ", "") not in masked.lower().replace(" ", ""):
                if any(
                    word.lower() not in masked.lower().replace(" ", "")
                    for word in aspect.split()
                ):
                    continue
            located = locate_aspect(masked, aspect)
            if located is None:
                continue
            match, aspect = located
            start, end = match.start(), match.end()
            masked = masked[:start] + " " * (end - start) + masked[end:]
            aspects.append(
                {
                    "from": start,
                    "to": end,
                    "target": aspect,
                    "polarity": sentiment,
                }
            )
        spans = {(aspect["from"], aspect["to"]) for aspect in aspects}
        if len(spans) != len(aspects):
            raise ValueError(f"Duplicate aspect span in sample {record['ID']}")
        output.append(
            {
                "ID": record["ID"],
                "sentence": sentence,
                "label": record["label"],
                "aspects": sorted(aspects, key=lambda item: int(item["from"])),
            }
        )
    return output


def load_raw_records(args):
    historical = "gen" if data_type_name(args.type) == "key" else "aug"
    path = (
        Path(args.raw_file)
        if args.raw_file
        else env_path("DS2_RAW_RESULTS_DIR", "results")
        / f"{args.domain}_{args.dataset}{args.num_shots}_{args.engine}_{historical}.json"
    )
    label_key = f"label_{historical}"
    records = []
    for record in read_json(path):
        label = record.get(label_key)
        if label:
            records.append(
                {
                    "ID": record["ID"],
                    "sentence": record["sentence"],
                    "label": label,
                }
            )
    print(f"Loaded {len(records)} labeled raw samples from {os.path.basename(path)}")
    return records


def load_records(args):
    key_data = read_json(
        synthetic_file(
            args.domain,
            args.dataset,
            args.num_shots,
            args.engine,
            "key",
            0,
            args.family,
        )
    )
    ins_data = read_json(
        synthetic_file(
            args.domain,
            args.dataset,
            args.num_shots,
            args.engine,
            "ins",
            0,
            args.family,
        )
    )
    predictions = pd.read_csv(
        prediction_file(
            args.family,
            args.domain,
            args.dataset,
            args.num_shots,
            args.engine,
            args.model_dtype,
            args.iteration,
        )
    )
    model_type = data_type_name(args.model_dtype)
    target_type = data_type_name(args.type)
    if model_type == "mix":
        expected = len(key_data) + len(ins_data)
        start = 0 if target_type == "key" else len(key_data)
    elif model_type == target_type:
        expected = len(key_data) if target_type == "key" else len(ins_data)
        start = 0
    else:
        raise ValueError("--type must be present in --model_dtype predictions")
    if len(predictions) != expected:
        raise ValueError(f"Expected {expected} predictions, found {len(predictions)}")
    source = key_data if target_type == "key" else ins_data
    rows = predictions.iloc[start : start + len(source)].reset_index(drop=True)
    records = []
    for record, row in zip(source, rows.to_dict("records")):
        sentence = str(row["sentence"])
        if record["sentence"] != sentence:
            if record["sentence"].replace(" ", "") != sentence.replace(" ", ""):
                raise ValueError(f"Sentence mismatch at sample {record['ID']}")
            record = dict(record)
            record["sentence"] = sentence
        records.append(
            {
                "ID": record["ID"],
                "sentence": record["sentence"],
                "label": ast.literal_eval(str(row["predictions"])),
            }
        )
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=["tagbert", "paraphrase", "instructabsa"])
    parser.add_argument("--domain", required=True, choices=["lap", "res", "res15", "res16"])
    parser.add_argument("--dataset", default="all")
    parser.add_argument("--num_shots", type=int, default=5, choices=[2, 5])
    parser.add_argument("--engine", default="gpt-3.5-turbo-0125")
    parser.add_argument("--type", required=True, choices=["key", "ins", "gen", "aug"])
    parser.add_argument("--model_dtype", default="mix", choices=["key", "ins", "mix", "gen", "aug"])
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--raw_file")
    args = parser.parse_args()
    if args.iteration < 0:
        raise ValueError("--iteration cannot be negative")
    if args.iteration == 0:
        final = normalize(load_raw_records(args), initial=True)
        output = normalized_output_file(
            args.domain,
            args.dataset,
            args.num_shots,
            args.engine,
            args.type,
        )
    else:
        if not args.family:
            raise ValueError("--family is required when --iteration is at least 1")
        final = normalize(load_records(args))
        output = refined_output_file(
            args.family,
            args.domain,
            args.dataset,
            args.num_shots,
            args.engine,
            args.type,
            args.iteration,
        )
    write_json(output, final)
    matched = sum(len(item["aspects"]) == len(item["label"]) for item in final)
    print(
        f"Saved {len(final)} samples to {output.name} "
        f"| complete aspect matches: {matched}/{len(final)}"
    )


if __name__ == "__main__":
    main()
