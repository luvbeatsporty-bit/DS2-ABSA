import json
import os

items = [
    ("TAG-BERT", "Origin", "tagbert_res_all2_origin_mix_sft_iter0_seed123.jsonl"),
    ("TAG-BERT", "MELM", "tagbert_res_all2_melm_key_iter0_seed123.jsonl"),
    ("TAG-BERT", "DS2", "tagbert_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl"),
    ("Paraphrase", "Origin", "paraphrase_res_all2_origin_mix_sft_iter0_seed123.jsonl"),
    ("Paraphrase", "MELM", "paraphrase_res_all2_melm_key_iter0_seed123.jsonl"),
    ("Paraphrase", "DS2", "paraphrase_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl"),
    ("INSTRUCTABSA", "Origin", "instructabsa_res_all2_origin_mix_sft_iter0_seed123.jsonl"),
    ("INSTRUCTABSA", "MELM", "instructabsa_res_all2_melm_key_iter0_seed123.jsonl"),
    ("INSTRUCTABSA", "DS2", "instructabsa_res_all2_gpt-3.5-turbo-0125_mix_sft_iter1_seed123.jsonl"),
]
paper = {
    ("TAG-BERT", "Origin"): 37.49, ("TAG-BERT", "MELM"): 46.26, ("TAG-BERT", "DS2"): 60.39,
    ("Paraphrase", "Origin"): 53.40, ("Paraphrase", "MELM"): 57.11, ("Paraphrase", "DS2"): 64.92,
    ("INSTRUCTABSA", "Origin"): 63.36, ("INSTRUCTABSA", "MELM"): 64.24, ("INSTRUCTABSA", "DS2"): 69.65,
}

print("backbone      method    ep      val     test   paper    diff")
for bb, m, f in items:
    p = os.path.join("outputs/metrics", f)
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    b = max(rows, key=lambda r: r["val"]["f1"])
    t = b.get("test", {}).get("f1", 0.0)
    ref = paper[(bb, m)] / 100
    print("%-12s %-8s %3d %8.4f %8.4f %7.4f %+7.4f" % (bb, m, b["epoch"], b["val"]["f1"], t, ref, t - ref))
