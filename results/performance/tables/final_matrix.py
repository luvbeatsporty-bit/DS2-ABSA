#!/usr/bin/env python3
"""汇总 2% / 5% 两档、三骨干 × 三方法的最终结果（及逐轮曲线）。"""
import json
import os
import glob

BASE = "${HOME}/Desktop/表 2（总）/02_逐轮指标"


def rows(p):
    with open(p, encoding="utf-8-sig") as f:
        return [json.loads(l) for l in f if l.strip()]


def best(p):
    r = rows(p)
    if not r:
        return None
    b = max(r, key=lambda x: x["val"]["f1"])
    return {
        "epochs": len(r),
        "ep": b["epoch"],
        "val": b["val"]["f1"] * 100,
        "test": b["test"]["f1"] * 100,
        "p": b["test"]["precision"] * 100,
        "r": b["test"]["recall"] * 100,
        "curve": [(x["epoch"], x["val"]["f1"] * 100, x["test"]["f1"] * 100) for x in r],
    }


def multi(pat):
    fs = sorted(glob.glob(os.path.join(BASE, pat)))
    fs = [f for f in fs if "diag" not in f and "probe" not in f]
    out = []
    for f in fs:
        b = best(f)
        if b:
            b["file"] = os.path.basename(f)
            out.append(b)
    return out


def avg(lst, k):
    return sum(x[k] for x in lst) / len(lst) if lst else float("nan")


PAPER = {
    ("2", "tagbert", "origin"): 37.49, ("2", "tagbert", "melm"): 46.26, ("2", "tagbert", "ds2"): 60.39,
    ("2", "paraphrase", "origin"): 53.40, ("2", "paraphrase", "melm"): 57.11, ("2", "paraphrase", "ds2"): 64.92,
    ("2", "instructabsa", "origin"): 63.36, ("2", "instructabsa", "melm"): 64.24, ("2", "instructabsa", "ds2"): 69.65,
    ("5", "tagbert", "origin"): 51.64, ("5", "tagbert", "melm"): 57.39, ("5", "tagbert", "ds2"): 62.37,
    ("5", "paraphrase", "origin"): 62.01, ("5", "paraphrase", "melm"): 63.42, ("5", "paraphrase", "ds2"): 68.41,
    ("5", "instructabsa", "origin"): 67.59, ("5", "instructabsa", "melm"): 68.15, ("5", "instructabsa", "ds2"): 71.94,
}

# 每个 cell 的最终 run 文件（glob，相对 BASE/{shot}/）
FINAL = {
    ("2", "tagbert", "origin"): "2pct/tagbert_res_all2_origin_mix_sft_iter0_seed*_paperfix_lr5e5.jsonl",
    ("2", "tagbert", "melm"): "2pct/tagbert_res_all2_melmfix_key_iter0_seed*_melmfix_lr5e5.jsonl",
    ("2", "paraphrase", "origin"): "2pct/paraphrase_res_all2_origin_mix_sft_iter0_seed123.jsonl",
    ("2", "paraphrase", "melm"): "2pct/paraphrase_res_all2_melmfix_key_iter0_seed*.jsonl",
    ("2", "instructabsa", "origin"): "2pct/instructabsa_res_all2_origin_mix_sft_iter0_seed*.jsonl",
    ("2", "instructabsa", "melm"): "2pct/instructabsa_res_all2_melmoff_key_iter0_seed*.jsonl",
    ("5", "tagbert", "origin"): "5pct/tagbert_res_all5_origin_mix_sft_iter0_seed*_paperfix_lr5e5.jsonl",
    ("5", "tagbert", "melm"): "5pct/tagbert_res_all5_melm_key_iter0_seed123.jsonl",
    ("5", "paraphrase", "origin"): "5pct/paraphrase_res_all5_origin_mix_sft_iter0_seed123.jsonl",
    ("5", "paraphrase", "melm"): "5pct/paraphrase_res_all5_melm_key_iter0_seed123.jsonl",
    ("5", "instructabsa", "origin"): "5pct/instructabsa_res_all5_origin_mix_sft_iter0_seed123.jsonl",
    ("5", "instructabsa", "melm"): "5pct/instructabsa_res_all5_melm_key_iter0_seed123.jsonl",
}

# DS² 两阶段
DS2 = {
    ("2", "tagbert"): ("2pct/tagbert_res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl",
                       "2pct/tagbert_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl"),
    ("2", "paraphrase"): ("2pct/paraphrase_res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl",
                          "2pct/paraphrase_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl"),
    ("2", "instructabsa"): ("2pct/instructabsa_res_all2_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl",
                            "2pct/instructabsa_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl"),
    ("5", "tagbert"): ("5pct/tagbert_res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl",
                       "5pct/tagbert_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl"),
    ("5", "paraphrase"): ("5pct/paraphrase_res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl",
                          "5pct/paraphrase_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl"),
    ("5", "instructabsa"): ("5pct/instructabsa_res_all5_gpt-3.5-turbo-0125_mix_iter1_noise_seed123.jsonl",
                            "5pct/instructabsa_res_all5_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl"),
}

if __name__ == "__main__":
    print("=== 逐 run 明细 ===")
    for key, pat in FINAL.items():
        rs = multi(pat)
        print(f"\n[{key[0]}% {key[1]} {key[2]}] {len(rs)} runs  paper={PAPER[key]}")
        for x in rs:
            print(f"   {x['file'][:66]:66s} ep{x['ep']:3d}/{x['epochs']:3d} val {x['val']:6.2f} test {x['test']:6.2f} P {x['p']:6.2f} R {x['r']:6.2f}")
        if len(rs) > 1:
            print(f"   AVG val {avg(rs,'val'):.2f} test {avg(rs,'test'):.2f} P {avg(rs,'p'):.2f} R {avg(rs,'r'):.2f}"
                  f"  range {max(x['test'] for x in rs)-min(x['test'] for x in rs):.2f}")

    print("\n=== DS2 两阶段 ===")
    for key, (a, b) in DS2.items():
        xa = best(os.path.join(BASE, a))
        xb = best(os.path.join(BASE, b))
        print(f"[{key[0]}% {key[1]}] 预热 ep{xa['ep']}/{xa['epochs']} val {xa['val']:.2f} test {xa['test']:.2f}"
              f" | gold微调 ep{xb['ep']}/{xb['epochs']} val {xb['val']:.2f} test {xb['test']:.2f} P {xb['p']:.2f} R {xb['r']:.2f}"
              f" | paper {PAPER[(key[0], key[1], 'ds2')]}")
