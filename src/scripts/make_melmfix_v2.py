#!/usr/bin/env python3
"""MELM-style 2%-shot augmentation, rewrite v2.

Why a rewrite: the previous token-level implementation rebuilt the sentence by
re-concatenating the linearised sequence (label tokens interleaved with words),
which duplicated words ("staff staff") and leaked polarity tokens ("positive")
into the text.  This version stays at the *string* level:

  1. train a label-conditioned masked-entity BERT on the seed sentences
     ([CLS] <pol> tokens... [SEP], one aspect masked at a time);
  2. for generation, mask one aspect span, sample one of the top-k predictions
     at the masked position, and splice that word into the sentence by
     character offsets;
  3. recompute every aspect offset after the splice, so spans stay valid.

Output: data_synthetic_norm/res/all2_melmfix_key.json  (49 gold + 245 variants)
"""
import argparse
import json
import os
import random
import re

import torch
from transformers import BertForMaskedLM, BertTokenizerFast

POL_TOKENS = {"positive": "<pol-positive>", "negative": "<pol-negative>", "neutral": "<pol-neutral>"}
EXTRA_TOKENS = list(POL_TOKENS.values())
WORD_RE = re.compile(r"^[A-Za-z][A-Za-z\-']*$")


def load_json(path):
    with open(path, encoding="utf-8-sig") as fh:
        return json.load(fh)


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)


def aspect_token_indices(sentence, aspect, offsets):
    """Token indices overlapping the aspect character span."""
    start, end = int(aspect["from"]), int(aspect["to"])
    return [i for i, (s, e) in enumerate(offsets) if s < end and e > start]


def encode(tok, sentence, aspect, max_len=128):
    enc = tok(sentence, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"][: max_len - 3]
    offsets = enc["offset_mapping"][: max_len - 3]
    if not ids:
        return None
    idxs = aspect_token_indices(sentence, aspect, offsets)
    if not idxs:
        return None
    mask_pos = idxs[0]
    masked = list(ids)
    for i in idxs:
        masked[i] = tok.mask_token_id
    pol = str(aspect["polarity"]).lower()
    if pol not in POL_TOKENS:
        pol = "neutral"
    prefix = tok.convert_tokens_to_ids(POL_TOKENS[pol])
    input_ids = [tok.cls_token_id, prefix] + masked + [tok.sep_token_id]
    labels = [-100, -100] + list(ids) + [-100]
    # only supervise the masked span
    for i in range(len(labels)):
        if 2 <= i - 2 < len(ids) and (i - 2) not in idxs:
            labels[i] = -100
    return input_ids, labels, mask_pos + 2


def pad_stack(seqs, pad_id):
    n = max(len(s) for s in seqs)
    return torch.tensor([list(s) + [pad_id] * (n - len(s)) for s in seqs], dtype=torch.long)


def splice(sentence, aspects, target_idx, new_word):
    tgt = aspects[target_idx]
    start, end = int(tgt["from"]), int(tgt["to"])
    new_sentence = sentence[:start] + new_word + sentence[end:]
    delta = len(new_word) - (end - start)
    out = []
    for i, a in enumerate(aspects):
        s, e = int(a["from"]), int(a["to"])
        pol = str(a["polarity"]).lower()
        if i == target_idx:
            out.append({"from": start, "to": start + len(new_word),
                        "target": new_word, "polarity": pol})
        elif s >= end:
            out.append({"from": s + delta, "to": e + delta,
                        "target": a["target"], "polarity": pol})
        elif e <= start:
            out.append({"from": s, "to": e, "target": a["target"], "polarity": pol})
        # overlapping spans are dropped (should not happen for disjoint aspects)
    return new_sentence, out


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

    gold = load_json(args.gold)
    tok = BertTokenizerFast.from_pretrained(args.model, local_files_only=True)
    tok.add_tokens(EXTRA_TOKENS, special_tokens=True)

    model = BertForMaskedLM.from_pretrained(args.model, local_files_only=True)
    model.resize_token_embeddings(len(tok))
    with torch.no_grad():
        emb = model.get_input_embeddings().weight
        for pol, special in POL_TOKENS.items():
            emb[tok.convert_tokens_to_ids(special)].copy_(emb[tok.convert_tokens_to_ids(pol)])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    samples = []
    for item in gold:
        for aspect in item.get("aspects", []):
            enc = encode(tok, item["sentence"], aspect)
            if enc:
                samples.append(enc[0:2])
    if not samples:
        raise SystemExit("no trainable samples")
    print(f"[melm] training samples: {len(samples)} from {len(gold)} gold sentences", flush=True)

    pad_id = tok.pad_token_id
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        order = list(range(len(samples)))
        random.shuffle(order)
        total, nb = 0.0, 0
        for i in range(0, len(order), args.batch_size):
            chunk = [samples[j] for j in order[i:i + args.batch_size]]
            inp = pad_stack([c[0] for c in chunk], pad_id).to(device)
            lab = pad_stack([c[1] for c in chunk], -100).to(device)
            attn = (inp != pad_id).long()
            loss = model(input_ids=inp, attention_mask=attn, labels=lab).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            nb += 1
        print(f"[melm-train] epoch {epoch+1}/{args.epochs} loss={total/nb:.4f}", flush=True)

    model.eval()
    banned = {tok.mask_token_id, tok.unk_token_id, tok.cls_token_id, tok.sep_token_id,
              tok.pad_token_id}
    banned.update(tok.convert_tokens_to_ids(t) for t in EXTRA_TOKENS)

    out = []
    for item in gold:
        out.append({
            "ID": str(item["ID"]),
            "sentence": item["sentence"],
            "label": [[a["target"], a["polarity"]] for a in item.get("aspects", [])],
            "aspects": item.get("aspects", []),
        })

    made = 0
    for gi, item in enumerate(gold):
        aspects = item.get("aspects") or []
        if not aspects:
            continue
        for v in range(args.n_aug):
            target_idx = random.randrange(len(aspects))
            enc = encode(tok, item["sentence"], aspects[target_idx])
            if not enc:
                continue
            input_ids, _, mask_pos = enc
            inp = torch.tensor([input_ids], dtype=torch.long, device=device)
            with torch.no_grad():
                logits = model(input_ids=inp, attention_mask=torch.ones_like(inp)).logits[0, mask_pos]
            probs = torch.softmax(logits, dim=-1)
            top = torch.topk(probs, k=args.top_k * 6).indices.tolist()
            cands = []
            for tid in top:
                if tid in banned:
                    continue
                word = tok.convert_ids_to_tokens(tid)
                if not word or word.startswith("##"):
                    continue
                word = word.strip()
                if not WORD_RE.match(word):
                    continue
                if word.lower() in {"the", "a", "an", "and", "of", "to", "is", "was", "it"}:
                    continue
                if word.lower() == str(aspects[target_idx]["target"]).lower():
                    continue
                if word.lower() in [c.lower() for c in cands]:
                    continue
                cands.append(word)
                if len(cands) >= args.top_k:
                    break
            if not cands:
                continue
            new_word = random.choice(cands)
            sent, new_aspects = splice(item["sentence"], aspects, target_idx, new_word)
            if not new_aspects:
                continue
            out.append({
                "ID": str(item["ID"]) + f"_melm{v}",
                "sentence": sent,
                "label": [[a["target"], a["polarity"]] for a in new_aspects],
                "aspects": new_aspects,
            })
            made += 1

    save_json(args.output, out)
    print(f"wrote {len(out)} records ({len(gold)} gold + {made} MELM variants) -> {args.output}", flush=True)
    for rec in out[len(gold):len(gold) + 4]:
        print("  sample:", rec["sentence"][:130])
        print("          ", rec["label"])


if __name__ == "__main__":
    main()
