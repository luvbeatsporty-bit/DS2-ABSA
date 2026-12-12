#!/usr/bin/env python3
"""Generate 2%-shot MELM-style augmented data for Res14 from sample2_all.json.

The 5%-shot MELM baseline file (all5_melm_key.json) is not a subset of the
2%-shot gold split, so it cannot be subsampled.  We build the equivalent
2%-shot file with the same construction principle as MELM: keep every gold
sentence, then produce masked-language-model substitutes for non-aspect words
while keeping the aspect spans and polarities unchanged.

Output: data_synthetic_norm/res/all2_melm_key.json
  - first 49 records: the original 2%-shot gold sentences (original IDs)
  - then 49 * N_AUG records: MLM variants, IDs running from 49 onwards
"""
import argparse
import json
import os
import random

import torch
from transformers import BertForMaskedLM, BertTokenizerFast


def load_json(path):
    with open(path, encoding="utf-8-sig") as fh:
        return json.load(fh)


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="${AUTODL_TMP}/models/bert-base-uncased")
    ap.add_argument("--gold", default="data/res/sample2_all.json")
    ap.add_argument("--output", default="data_synthetic_norm/res/all2_melm_key.json")
    ap.add_argument("--n_aug", type=int, default=5)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    gold = load_json(args.gold)
    tok = BertTokenizerFast.from_pretrained(args.model, local_files_only=True)
    model = BertForMaskedLM.from_pretrained(args.model, local_files_only=True).eval().cuda()

    out = []
    for idx, item in enumerate(gold):
        sent = item["sentence"]
        aspects = item["aspects"]
        labels = [[a["target"], a["polarity"]] for a in aspects]
        out.append(
            {"ID": str(item["ID"]), "sentence": sent, "label": labels, "aspects": aspects}
        )

        enc = tok(sent, add_special_tokens=False, return_offsets_mapping=True)
        toks = tok.convert_ids_to_tokens(enc["input_ids"])
        offsets = enc["offset_mapping"]
        spans = [(int(a["from"]), int(a["to"])) for a in aspects]
        cand = []
        for i, (start, end) in enumerate(offsets):
            if start == end:
                continue
            word = toks[i].lstrip("#")
            if not word.isalpha():
                continue
            if any(start < ae and end > as_ for as_, ae in spans):
                continue
            cand.append(i)
        if not cand:
            continue

        for v in range(args.n_aug):
            k = min(len(cand), max(1, round(len(cand) * 0.25)))
            chosen = sorted(random.sample(cand, k))
            masked = list(toks)
            for ci in chosen:
                masked[ci] = tok.mask_token
            ids = torch.tensor([tok.convert_tokens_to_ids(masked)]).cuda()
            with torch.no_grad():
                logits = model(ids)[0][0]
            new_toks = list(masked)
            for ci in chosen:
                top = torch.topk(logits[ci].softmax(-1), 5).indices.tolist()
                new_toks[ci] = tok.convert_ids_to_tokens(top[random.randrange(len(top))])
            new_sent = tok.convert_tokens_to_string(new_toks).strip()

            new_aspects = []
            new_labels = []
            for a in aspects:
                target = a["target"]
                pos = new_sent.lower().find(target.lower())
                if pos < 0:
                    continue
                new_aspects.append(
                    {
                        "from": pos,
                        "to": pos + len(target),
                        "target": target,
                        "polarity": a["polarity"],
                    }
                )
                new_labels.append([target, a["polarity"]])
            new_id = len(gold) + idx * args.n_aug + v
            out.append(
                {
                    "ID": new_id,
                    "sentence": new_sent,
                    "label": new_labels,
                    "aspects": new_aspects,
                }
            )

    save_json(args.output, out)
    print(f"wrote {len(out)} records ({len(gold)} gold + {len(out)-len(gold)} MLM variants) -> {args.output}")


if __name__ == "__main__":
    main()
