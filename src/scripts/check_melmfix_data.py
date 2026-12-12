#!/usr/bin/env python3
"""Sanity report for the corrected 2%-shot MELM data.

Compares three files:
  * data/res/sample2_all.json                              (49 gold seeds)
  * data_synthetic_norm/res/all2_melm_key.json             (old, plain BERT-MLM)
  * data_synthetic_norm/res/all2_melmfix_key.json          (new, masked-entity MELM)
  * data_synthetic_norm/res/all5_melm_key.json             (official 5% MELM, reference)

Metrics per file: record count, aspect span validity, aspect novelty vs seeds,
duplicate rate, mean aspect count.
"""
import json
import os
import re
from collections import Counter

NORM = lambda s: set(re.findall(r"[a-z0-9]+", s.lower()))


def load(path):
    with open(path, encoding="utf-8-sig") as fh:
        return json.load(fh)


def span_valid(rec):
    sent = rec["sentence"]
    ok = 0
    for a in rec.get("aspects") or []:
        try:
            s, e, t = int(a["from"]), int(a["to"]), str(a["target"])
        except Exception:
            continue
        if 0 <= s < e <= len(sent) and sent[s:e].strip().lower() == t.strip().lower():
            ok += 1
    return ok, len(rec.get("aspects") or [])


def report(name, gold, data):
    gold_aspects = {str(a["target"]).strip().lower() for g in gold for a in (g.get("aspects") or [])}
    gold_norm = [NORM(g["sentence"]) for g in gold]
    aug = data[len(gold):] if len(data) >= len(gold) else data

    valid = total = 0
    novel = same_seed = 0
    max_jac = []
    for rec in data:
        v, t = span_valid(rec)
        valid += v
        total += t
    for rec in aug:
        rec_aspects = {str(a["target"]).strip().lower() for a in (rec.get("aspects") or [])}
        if not rec_aspects:
            continue
        if rec_aspects.isdisjoint(gold_aspects):
            novel += 1
        a = NORM(rec["sentence"])
        if not a:
            continue
        best = max((len(a & g) / max(1, len(a | g)) for g in gold_norm), default=0.0)
        max_jac.append(best)
        if best > 0.95:
            same_seed += 1

    sents = [rec["sentence"].strip() for rec in data]
    dup = len(sents) - len({s for s in sents})
    asp_counts = [len(rec.get("aspects") or []) for rec in data]

    print(f"\n== {name}")
    print(f"   records            : {len(data)} (gold {len(gold)} + augmented {len(data)-len(gold)})")
    print(f"   span validity      : {valid}/{total} = {valid/max(1,total)*100:.2f}%")
    print(f"   mean aspects/sent  : {sum(asp_counts)/max(1,len(asp_counts)):.2f}")
    print(f"   duplicated sentences: {dup} ({dup/max(1,len(sents))*100:.2f}%)")
    if aug:
        print(f"   augmented w/ novel aspect (unseen in seeds): {novel}/{len(aug)} = {novel/len(aug)*100:.2f}%")
        print(f"   augmented near-identical to a seed (>0.95 Jaccard): {same_seed}/{len(max_jac)} = {same_seed/max(1,len(max_jac))*100:.2f}%")


def main():
    gold = load("data/res/sample2_all.json")
    print(f"2% gold seeds: {len(gold)} sentences, "
          f"{sum(1 for g in gold if g.get('aspects'))} with aspects")
    for name, path in [
        ("old 2% MELM (plain BERT-MLM, non-aspect masking)", "data_synthetic_norm/res/all2_melm_key.json"),
        ("new 2% MELM (masked-entity, MELM recipe)", "data_synthetic_norm/res/all2_melmfix_key.json"),
        ("official 5% MELM (reference)", "data_synthetic_norm/res/all5_melm_key.json"),
    ]:
        if not os.path.exists(path):
            print(f"\n== {name}: MISSING {path}")
            continue
        data = load(path)
        if name.startswith("official"):
            ref_gold = load("data/res/sample5_all.json")
            report(name, ref_gold, data)
        else:
            report(name, gold, data)


if __name__ == "__main__":
    main()
