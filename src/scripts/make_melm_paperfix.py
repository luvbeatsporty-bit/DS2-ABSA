#!/usr/bin/env python3
"""MELM-style 2%-shot data generation faithful to the official MELM recipe.

Differences from the earlier make_melm_2pct.py:
  * previous script masked *non-aspect* words with a plain BERT-MLM, which is
    the opposite of MELM's masked-entity language modelling;
  * this script linearises aspect labels as BIO-style special tokens, trains a
    masked-entity BERT on the 2%-shot gold sentences, then samples top-k
    replacements for masked aspect subwords to create 5 variants per seed.

Output: data_synthetic_norm/res/all2_melmfix_key.json
"""
import argparse
import json
import os
import random

import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import BertForMaskedLM, BertTokenizerFast


SPECIAL_TOKENS = [
    "<B-positive>", "<I-positive>",
    "<B-negative>", "<I-negative>",
    "<B-neutral>", "<I-neutral>",
    "<O>",
]


def load_json(path):
    with open(path, encoding="utf-8-sig") as fh:
        return json.load(fh)


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)


def trunc_gauss(mu, sigma, bottom, top):
    for _ in range(100):
        val = round(random.gauss(mu, sigma))
        if bottom <= val <= top:
            return val
    return min(top, max(bottom, round(mu)))


def build_sequence(tok, sentence, aspects, max_len=128):
    enc = tok(sentence, add_special_tokens=False, return_offsets_mapping=True)
    word_tokens = [tok.convert_ids_to_tokens(i) for i in enc["input_ids"]]
    offsets = enc["offset_mapping"]

    groups = []
    for aspect in sorted(aspects, key=lambda a: int(a["from"])):
        start, end = int(aspect["from"]), int(aspect["to"])
        pol = str(aspect["polarity"]).lower()
        idxs = [i for i, (s, e) in enumerate(offsets) if s < end and e > start]
        if not idxs:
            continue
        # Skip overlapping aspects; a token may belong to only one entity group.
        if any(set(idxs) & set(g["word_idx"]) for g in groups):
            continue
        groups.append({"word_idx": idxs, "pol": pol, "target": aspect["target"]})

    seq = []
    seq_groups = []
    for i, token in enumerate(word_tokens):
        for group in groups:
            if i not in group["word_idx"]:
                continue
            if i == group["word_idx"][0]:
                seq.append(f"<B-{group['pol']}>")
            else:
                seq.append(f"<I-{group['pol']}>")
            group.setdefault("seq_pos", []).append(len(seq))
            seq.append(token)
            if i == group["word_idx"][-1]:
                seq.append("<O>")
        else:
            seq.append(token)

    if len(seq) > max_len - 2:
        seq = seq[: max_len - 2]
        for group in groups:
            group["seq_pos"] = [p for p in group.get("seq_pos", []) if p < len(seq)]

    for group in groups:
        if group.get("seq_pos"):
            seq_groups.append({"pos": group["seq_pos"], "pol": group["pol"]})

    ids = tok.convert_tokens_to_ids(["[CLS]"] + seq + ["[SEP]"])
    return ids, seq, seq_groups


def make_masked_ids(ids, seq_groups, mask_ratio):
    masked = list(ids)
    positions = []
    for group in seq_groups:
        pos = group["pos"]
        if not pos:
            continue
        k = trunc_gauss(max(1, len(pos) * mask_ratio), 1.0, 1, len(pos))
        chosen = random.sample(pos, k)
        for p in chosen:
            masked[p] = tok_mask_id
            positions.append(p)
    return masked, positions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="${AUTODL_TMP}/models/bert-base-uncased")
    ap.add_argument("--gold", default="data/res/sample2_all.json")
    ap.add_argument("--output", default="data_synthetic_norm/res/all2_melmfix_key.json")
    ap.add_argument("--n_aug", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    gold = load_json(args.gold)
    tok = BertTokenizerFast.from_pretrained(args.model, local_files_only=True)
    tok.add_tokens(SPECIAL_TOKENS, special_tokens=True)
    global tok_mask_id
    tok_mask_id = tok.convert_tokens_to_ids("[MASK]")

    model = BertForMaskedLM.from_pretrained(args.model, local_files_only=True)
    model.resize_token_embeddings(len(tok))
    with torch.no_grad():
        emb = model.get_input_embeddings().weight
        for token in SPECIAL_TOKENS:
            base = "positive" if "positive" in token else (
                "negative" if "negative" in token else (
                    "neutral" if "neutral" in token else "the"
                )
            )
            emb[tok.convert_tokens_to_ids(token)].copy_(emb[tok.convert_tokens_to_ids(base)])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()

    prepared = []
    for item in gold:
        ids, seq, groups = build_sequence(tok, item["sentence"], item.get("aspects", []))
        versions = []
        for _ in range(30):
            masked, _ = make_masked_ids(ids, groups, mask_ratio=0.7)
            versions.append(masked)
        prepared.append((ids, versions))

    samples = []
    for ids, versions in prepared:
        for v in versions:
            samples.append((v, ids))
    # Sentences have different token lengths; pad before stacking.
    local_max = max(len(x[0]) for x in samples)
    pad_id = tok.pad_token_id

    def pad_stack(seqs):
        return torch.tensor(
            [list(s) + [pad_id] * (local_max - len(s)) for s in seqs],
            dtype=torch.long,
        )

    loader = DataLoader(
        TensorDataset(pad_stack([x[0] for x in samples]), pad_stack([x[1] for x in samples])),
        batch_size=args.batch_size,
        shuffle=True,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        total = 0.0
        for masked, orig in loader:
            masked, orig = masked.to(device), orig.to(device)
            attn = (masked != pad_id).long()
            labels = orig.masked_fill(masked == pad_id, -100)
            loss = model(input_ids=masked, attention_mask=attn, labels=labels).loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"[melm-train] epoch {epoch+1}/{args.epochs} loss={total/len(loader):.4f}", flush=True)

    model.eval()
    banned = {tok_mask_id, tok.convert_tokens_to_ids("[CLS]"), tok.convert_tokens_to_ids("[SEP]")}
    banned.update(tok.convert_tokens_to_ids(t) for t in SPECIAL_TOKENS)

    out = []
    for idx, item in enumerate(gold):
        original = {
            "ID": str(item["ID"]),
            "sentence": item["sentence"],
            "label": [[a["target"], a["polarity"]] for a in item.get("aspects", [])],
            "aspects": item.get("aspects", []),
        }
        out.append(original)

        ids, seq, groups = build_sequence(tok, item["sentence"], item.get("aspects", []))
        if not groups:
            for v in range(args.n_aug):
                dup = dict(original)
                dup["ID"] = len(gold) + idx * args.n_aug + v
                dup["aspects"] = [dict(a) for a in original["aspects"]]
                dup["label"] = [list(x) for x in original["label"]]
                out.append(dup)
            continue

        for v in range(args.n_aug):
            masked, positions = make_masked_ids(ids, groups, mask_ratio=0.5)
            with torch.no_grad():
                logits = model(
                    input_ids=torch.tensor([masked], dtype=torch.long, device=device),
                    attention_mask=torch.ones((1, len(masked)), dtype=torch.long, device=device),
                ).logits[0]
            generated = list(masked)
            for p in positions:
                candidates = [i for i in torch.topk(logits[p], args.top_k * 3).indices.tolist() if i not in banned]
                if not candidates:
                    candidates = [int(torch.argmax(logits[p]).item())]
                generated[p] = candidates[random.randrange(min(len(candidates), args.top_k))]

            seq_ids = generated[1:-1]
            seq_tokens = [tok.convert_ids_to_tokens(i) for i in seq_ids]
            sent = tok.convert_tokens_to_string(
                [t for t in seq_tokens if t not in SPECIAL_TOKENS]
            ).strip()

            new_aspects = []
            cursor = 0
            for group in groups:
                target = tok.convert_tokens_to_string(
                    [seq_tokens[p] for p in group["pos"]]
                ).strip()
                if not target:
                    continue
                pos = sent.lower().find(target.lower(), cursor)
                if pos < 0:
                    pos = sent.lower().find(target.lower())
                if pos < 0:
                    continue
                new_aspects.append({
                    "from": pos,
                    "to": pos + len(target),
                    "target": target,
                    "polarity": group["pol"],
                })
                cursor = pos + len(target)

            out.append({
                "ID": len(gold) + idx * args.n_aug + v,
                "sentence": sent,
                "label": [[a["target"], a["polarity"]] for a in new_aspects],
                "aspects": new_aspects,
            })

    save_json(args.output, out)
    print(f"wrote {len(out)} records ({len(gold)} gold + {len(out)-len(gold)} MELM variants) -> {args.output}")
    for rec in out[1:4]:
        print("  sample:", rec["ID"], rec["sentence"][:120], rec["aspects"][:2])


if __name__ == "__main__":
    main()
