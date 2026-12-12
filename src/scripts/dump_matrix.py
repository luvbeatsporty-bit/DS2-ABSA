#!/usr/bin/env python3
"""Dump best-per-run and per-phase rows for the 2%/5% shot experiment matrix."""
import json
import os

METRIC = "outputs/metrics"

STEMS = {
    "5pct": {
        "INSTRUCTABSA": {
            "origin": ["instructabsa_res_all5_origin_mix_sft_iter0_seed123"],
            "melm": ["instructabsa_res_all5_melm_key_iter0_seed123"],
            "ds2": [
                "instructabsa_res_all5_gpt-3.5-turbo-0125_mix_iter0_seed123",
                "instructabsa_res_all5_gpt-3.5-turbo-0125_mix_sft_iter0_seed123",
                "instructabsa_res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123",
                "instructabsa_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123",
            ],
        },
        "Paraphrase": {
            "origin": [],
            "melm": [],
            "ds2": [
                "paraphrase_res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123",
                "paraphrase_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123",
            ],
        },
        "TAG-BERT": {
            "origin": ["tagbert_res_all5_origin_mix_sft_iter0_seed123"],
            "origin_fix": [
                "tagbert_res_all5_origin_mix_sft_iter0_seed123_paperfix_lr5e5",
                "tagbert_res_all5_origin_mix_sft_iter0_seed456_paperfix_lr5e5",
                "tagbert_res_all5_origin_mix_sft_iter0_seed789_paperfix_lr5e5",
            ],
            "melm": ["tagbert_res_all5_melm_key_iter0_seed123"],
            "melm_probe": ["tagbert_res_all5_probe_melm_key_iter0_seed123"],
            "ds2": [
                "tagbert_res_all5_gpt-3.5-turbo-0125_mix_iter0_seed123",
                "tagbert_res_all5_gpt-3.5-turbo-0125_mix_sft_iter0_seed123",
                "tagbert_res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123",
                "tagbert_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123",
            ],
        },
    },
    "2pct": {
        "INSTRUCTABSA": {
            "origin": ["instructabsa_res_all2_origin_mix_sft_iter0_seed123"],
            "melm": ["instructabsa_res_all2_melm_key_iter0_seed123"],
            "melm_fix": [
                "instructabsa_res_all2_melmfix_key_iter0_seed123",
                "instructabsa_res_all2_melmfix_key_iter0_seed456",
                "instructabsa_res_all2_melmfix_key_iter0_seed789",
            ],
            "ds2": [
                "instructabsa_res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123",
                "instructabsa_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123",
            ],
        },
        "Paraphrase": {
            "origin": ["paraphrase_res_all2_origin_mix_sft_iter0_seed123"],
            "melm": ["paraphrase_res_all2_melm_key_iter0_seed123"],
            "melm_fix": [
                "paraphrase_res_all2_melmfix_key_iter0_seed123",
                "paraphrase_res_all2_melmfix_key_iter0_seed456",
                "paraphrase_res_all2_melmfix_key_iter0_seed789",
            ],
            "ds2": [
                "paraphrase_res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123",
                "paraphrase_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123",
            ],
        },
        "TAG-BERT": {
            "origin": ["tagbert_res_all2_origin_mix_sft_iter0_seed123"],
            "origin_fix": [
                "tagbert_res_all2_origin_mix_sft_iter0_seed123_paperfix_lr5e5",
                "tagbert_res_all2_origin_mix_sft_iter0_seed456_paperfix_lr5e5",
                "tagbert_res_all2_origin_mix_sft_iter0_seed789_paperfix_lr5e5",
            ],
            "melm": ["tagbert_res_all2_melm_key_iter0_seed123"],
            "melm_fix_old": [
                "tagbert_res_all2_melm_key_iter0_seed123_paperfix_lr5e5",
                "tagbert_res_all2_melm_key_iter0_seed456_paperfix_lr5e5",
                "tagbert_res_all2_melm_key_iter0_seed789_paperfix_lr5e5",
            ],
            "melm_fix": [
                "tagbert_res_all2_melmfix_key_iter0_seed123_melmfix_lr5e5",
                "tagbert_res_all2_melmfix_key_iter0_seed456_melmfix_lr5e5",
                "tagbert_res_all2_melmfix_key_iter0_seed789_melmfix_lr5e5",
            ],
            "ds2": [
                "tagbert_res_all2_gpt-3.5-turbo-0125_mix_iter0_seed123",
                "tagbert_res_all2_gpt-3.5-turbo-0125_mix_sft_iter0_seed123",
                "tagbert_res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123",
                "tagbert_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123",
            ],
        },
    },
}


def summarize(stem):
    p = os.path.join(METRIC, stem + ".jsonl")
    if not os.path.exists(p):
        return None
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    if not rows:
        return None
    best = max(rows, key=lambda r: (r.get("val") or {}).get("f1") or 0)
    return {
        "stem": stem,
        "epochs": len(rows),
        "best_epoch": best["epoch"],
        "best_val": best["val"]["f1"],
        "best_test": (best.get("test") or {}).get("f1", 0.0),
        "first_ts": rows[0].get("ts"),
        "last_ts": rows[-1].get("ts"),
        "loss_first": rows[0].get("train_loss"),
        "loss_last": rows[-1].get("train_loss"),
        "per_epoch": [
            [
                r["epoch"],
                round((r.get("val") or {}).get("f1") or 0, 6),
                round((r.get("test") or {}).get("f1") or 0, 6),
            ]
            for r in rows
        ],
    }


out = {}
for shot, families in STEMS.items():
    out[shot] = {}
    for fam, methods in families.items():
        out[shot][fam] = {}
        for meth, stems in methods.items():
            out[shot][fam][meth] = [s for s in (summarize(x) for x in stems) if s]

print(json.dumps(out, ensure_ascii=False, indent=1))
