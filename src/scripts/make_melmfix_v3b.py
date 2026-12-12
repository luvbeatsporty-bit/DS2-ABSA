#!/usr/bin/env python3
"""MELM-style 2%-shot augmentation, v3.

Fixes over v2 (see 报告 06_结果汇总/2pct/… 诊断):
  A. 负例也参与增强：v2 里 `if not aspects: continue` 让 15 条无 aspect 句子只出现 1 次，
     负例比例从 gold 的 30.6% 塌到 6.8%；官方 5% MELM（704 条）保持 39.2%。
     v3 对无 aspect 句子同样生成 n_aug 份副本。
  B. 按 aspect 轮转生成变体：v2 每条 gold 只随机挑一个 aspect、生成 5 条只改 1 个词的近重复句
     （219 条里只有 183 个唯一句）。v3 让每个 aspect 都轮到，并在同一变体里最多替换 2 个 aspect。
  C. 候选词约束：排除句内已出现的词（尤其其他 aspect）、排除与目标极性相反的情感词
     （用 gold 内的 aspect 词表构造极性词典），替换后若出现重复 aspect 文本则丢弃该变体。
  D. 多词 aspect：整体替换为单词候选时保留 span 完整性，长度变化后重算所有偏移。

输出：--output 指定的 JSON（默认 data_synthetic_norm/res/all2_melm_v3_key.json）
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
STOPWORDS = {"the", "a", "an", "and", "of", "to", "is", "was", "it", "this", "that", "in", "on",
             "for", "with", "as", "at", "but", "or", "be", "are", "were", "i", "we", "you"}


def load_json(path):
    with open(path, encoding="utf-8-sig") as fh:
        return json.load(fh)


def save_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)


def aspect_token_indices(aspect, offsets):
    start, end = int(aspect["from"]), int(aspect["to"])
    return [i for i, (s, e) in enumerate(offsets) if s < end and e > start]


def encode(tok, sentence, aspect, max_len=128):
    enc = tok(sentence, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"][: max_len - 3]
    offsets = enc["offset_mapping"][: max_len - 3]
    if not ids:
        return None
    idxs = aspect_token_indices(aspect, offsets)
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
    for i in range(len(labels)):
        if 2 <= i - 2 < len(ids) and (i - 2) not in idxs:
            labels[i] = -100
    return input_ids, labels, mask_pos + 2


def pad_stack(seqs, pad_id):
    n = max(len(s) for s in seqs)
    return torch.tensor([list(s) + [pad_id] * (n - len(s)) for s in seqs], dtype=torch.long)


def splice(sentence, aspects, targets, new_words):
    """Replace several aspect spans at once; recompute all offsets."""
    repl = sorted(zip(targets, new_words), key=lambda x: int(aspects[x[0]]["from"]), reverse=True)
    sent = sentence
    for idx, word in repl:
        a = aspects[idx]
        sent = sent[: int(a["from"])] + word + sent[int(a["to"]):]
    out = []
    for i, a in enumerate(aspects):
        s, e = int(a["from"]), int(a["to"])
        pol = str(a["polarity"]).lower()
        new_target, new_from, new_to = a["target"], s, e
        for idx, word in repl:
            src = aspects[idx]
            ss, se = int(src["from"]), int(src["to"])
            if i == idx:
                new_target, new_from, new_to = word, ss, ss + len(word)
            elif ss > e:
                delta = len(word) - (se - ss)
                new_from, new_to = s + delta, e + delta
            elif se <= s:
                pass
            else:  # overlapping
                return None, None
        out.append({"from": new_from, "to": new_to, "target": new_target, "polarity": pol})
    # 拒绝产生重复 aspect 文本的变体
    tg = [a["target"].lower() for a in out]
    if len(tg) != len(set(tg)):
        return None, None
    if sent != sentence:
        for a in out:
            if sent[int(a["from"]): int(a["to"])] != a["target"]:
                return None, None
    return sent, out


def polarity_lexicon(gold):
    pos, neg, neu = set(), set(), set()
    for item in gold:
        for a in item.get("aspects") or []:
            w = str(a["target"]).lower().strip()
            pol = str(a["polarity"]).lower()
            if pol == "positive":
                pos.add(w)
            elif pol == "negative":
                neg.add(w)
            else:
                neu.add(w)
    return pos, neg, neu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="${AUTODL_TMP}/models/bert-base-uncased")
    ap.add_argument("--gold", default="data/res/sample2_all.json")
    ap.add_argument("--output", default="data_synthetic_norm/res/all2_melm_v3_key.json")
    ap.add_argument("--n_aug", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--top_k", type=int, default=10)
    ap.add_argument("--max_aspects_per_variant", type=int, default=2)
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
        for aspect in item.get("aspects") or []:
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
        if (epoch + 1) % 5 == 0:
            print(f"[melm-train] epoch {epoch+1}/{args.epochs} loss={total/nb:.4f}", flush=True)

    model.eval()
    banned = {tok.mask_token_id, tok.unk_token_id, tok.cls_token_id, tok.sep_token_id, tok.pad_token_id}
    banned.update(tok.convert_tokens_to_ids(t) for t in EXTRA_TOKENS)
    pos_lex, neg_lex, neu_lex = polarity_lexicon(gold)

    def candidates(sentence, aspect, other_targets):
        enc = encode(tok, sentence, aspect)
        if not enc:
            return []
        input_ids, _, mask_pos = enc
        inp = torch.tensor([input_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(input_ids=inp, attention_mask=torch.ones_like(inp)).logits[0, mask_pos]
        probs = torch.softmax(logits / 0.9, dim=-1)
        top = torch.topk(probs, k=args.top_k * 20).indices.tolist()
        sent_words = {w.strip(".,!?;:'\"").lower() for w in sentence.split()}
        pol = str(aspect["polarity"]).lower()
        out = []
        for tid in top:
            if tid in banned:
                continue
            word = tok.convert_ids_to_tokens(tid)
            if not word or word.startswith("##"):
                continue
            word = word.strip()
            if not WORD_RE.match(word) or len(word) < 3:
                continue
            lw = word.lower()
            if lw in STOPWORDS or lw in sent_words or lw in other_targets:
                continue
            if lw == str(aspect["target"]).lower():
                continue
            # 极性一致：不允许把 positive 换成 gold 里出现过的 negative 词（反之亦然）
            if pol == "positive" and lw in neg_lex:
                continue
            if pol == "negative" and lw in pos_lex:
                continue
            if lw in [c.lower() for c in out]:
                continue
            out.append(word)
            if len(out) >= args.top_k:
                break
        return out

    out = [{"ID": str(it["ID"]), "sentence": it["sentence"],
            "label": [[a["target"], str(a["polarity"]).lower()] for a in (it.get("aspects") or [])],
            "aspects": it.get("aspects") or []} for it in gold]

    made = 0
    for item in gold:
        aspects = item.get("aspects") or []
        # A. 负例同样复制 n_aug 份
        if not aspects:
            for v in range(args.n_aug):
                out.append({"ID": str(item["ID"]) + f"_melm{v}", "sentence": item["sentence"],
                            "label": [], "aspects": []})
                made += 1
            continue
        for v in range(args.n_aug):
            # B. 按 aspect 轮转；若首选 aspect 的候选词全被过滤，依次改用同句其他
            #    aspect 重试（v3 原版直接丢弃整条变体，导致 11/34 条 gold 零增强）
            n = len(aspects)
            primary = v % n
            plans = []
            if n > 1 and args.max_aspects_per_variant > 1:
                plans.append([primary, (primary + 1) % n])
            plans.append([primary])
            for k in range(1, n):
                plans.append([(primary + k) % n])

            sent = new_aspects = None
            for targets in plans:
                if len(set(targets)) != len(targets):
                    continue
                other = {str(a["target"]).lower() for i, a in enumerate(aspects) if i not in targets}
                new_words, ok = [], True
                for t in targets:
                    cands = candidates(item["sentence"], aspects[t], other)
                    if not cands:
                        ok = False
                        break
                    new_words.append(random.choice(cands))
                if not ok:
                    continue
                sent, new_aspects = splice(item["sentence"], aspects, targets, new_words)
                if sent and sent.strip() != item["sentence"].strip():
                    break
                sent = new_aspects = None
            if not sent:
                continue
            out.append({"ID": str(item["ID"]) + f"_melm{v}", "sentence": sent,
                        "label": [[a["target"], a["polarity"]] for a in new_aspects],
                        "aspects": new_aspects})
            made += 1

    save_json(args.output, out)
    neg = sum(1 for r in out if not r["aspects"])
    uniq = len({r["sentence"] for r in out})
    print(f"wrote {len(out)} records ({len(gold)} gold + {made} variants) -> {args.output}", flush=True)
    print(f"[stats] 负例比例 {100*neg/len(out):.1f}% | 唯一句 {uniq}/{len(out)}", flush=True)
    for rec in out[len(gold):len(gold) + 6]:
        print("  sample:", rec["sentence"][:120])
        print("          ", rec["label"])


if __name__ == "__main__":
    main()
