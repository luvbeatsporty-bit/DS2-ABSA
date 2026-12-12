import difflib

import editdistance
from nltk import word_tokenize
from nltk.util import ngrams

try:
    from fuzzywuzzy import process
except ImportError:
    process = None


SENTIMENTS = ["negative", "neutral", "positive", "conflict"]


def fuzzy_matching(review, predicted):
    tokens = word_tokenize(review)
    width = len(predicted.split())
    candidates = [
        " ".join(group)
        for size in range(1, width + 2)
        for group in ngrams(tokens, size)
    ]
    if not candidates:
        return predicted
    if process is not None:
        return process.extractOne(predicted, candidates)[0]
    return difflib.get_close_matches(predicted, candidates, 1, cutoff=0)[0]


def recover_terms_with_editdistance(original, candidates):
    if not candidates:
        return original
    recovered = []
    for word in original.split():
        distances = [editdistance.eval(word, candidate) for candidate in candidates]
        recovered.append(candidates[distances.index(min(distances))])
    return " ".join(recovered)


def normalize_pair(aspect, sentiment, sentence, do_fuzzy):
    if do_fuzzy == "fuzzy" and aspect not in sentence:
        aspect = fuzzy_matching(sentence, aspect)
    elif do_fuzzy == "normalization":
        if aspect not in sentence:
            aspect = recover_terms_with_editdistance(
                aspect, word_tokenize(sentence)
            )
        if sentiment not in SENTIMENTS:
            sentiment = recover_terms_with_editdistance(sentiment, SENTIMENTS)
    if sentiment not in SENTIMENTS:
        return None
    return [aspect, sentiment]


def extract_spans_paraphrase(task, sequence, do_fuzzy=False, sent=None):
    if sequence.lower() == "none":
        return []
    pairs = []
    for part in sequence.split(";"):
        values = part.strip().split(" is ", 1)
        if len(values) != 2:
            continue
        pair = normalize_pair(values[0], values[1], sent, do_fuzzy)
        if pair is not None:
            pairs.append(pair)
    return pairs


def extract_spans_instruct(task, sequence, do_fuzzy=False, sent=None):
    if sequence.lower() in {"noaspectterm:none", "none"}:
        return []
    pairs = []
    for part in sequence.split(", "):
        values = [value.strip() for value in part.split(":", 1)]
        if len(values) != 2 or values[0] == "noaspectterm" or values[1] == "none":
            continue
        pair = normalize_pair(values[0], values[1], sent, do_fuzzy)
        if pair is not None:
            pairs.append(pair)
    return pairs


SENTI_CLASSES_3 = ["positive", "negative", "neutral"]


def _dedup_pairs(pairs):
    """Set-like dedup that keeps a deterministic order (first occurrence wins)."""
    return list(dict.fromkeys(tuple(pair) for pair in pairs))


def _prf(tp, n_pred, n_gold):
    if not n_pred or not n_gold or not tp:
        return 0.0, 0.0, 0.0
    precision = tp / n_pred
    recall = tp / n_gold
    return precision, recall, 2 * precision * recall / (precision + recall)


def _macro_f1(tp, fp, fn, classes):
    """Macro-F1 over the given classes; classes without gold support are skipped."""
    per_class = {}
    scores = []
    for cls in classes:
        if (tp.get(cls, 0) + fn.get(cls, 0)) == 0:
            continue
        p, r, f1 = _prf(tp.get(cls, 0), tp.get(cls, 0) + fp.get(cls, 0), tp.get(cls, 0) + fn.get(cls, 0))
        per_class[cls] = {"precision": p, "recall": r, "f1": f1,
                          "support": tp.get(cls, 0) + fn.get(cls, 0)}
        scores.append(f1)
    macro = sum(scores) / len(scores) if scores else 0.0
    return macro, per_class


def cal_metrics(frame, tokenizer, extract_fn, do_fuzzy=False):
    """Compute the three metrics used by Table 5 of the DS2-ABSA paper.

    * ``asp``   -- micro-F1 over aspect terms only (span/token match, polarity ignored)
    * ``senti`` -- macro-F1 over sentiment polarities, where every gold aspect term
                   is one instance: a missed aspect counts as a false negative for
                   its gold class, a wrong polarity adds a false positive to the
                   predicted class. Both a 4-class (incl. ``conflict`` when present)
                   and a strict 3-class (pos/neg/neu) macro-F1 are reported.
    * ``pair``  -- micro-F1 over (aspect, polarity) pairs, identical to
                   :func:`cal_f1_score`.

    Gold and predicted pairs are deduplicated per sentence, matching the
    set-based evaluation used elsewhere in this repository.
    """
    asp_tp = asp_pred = asp_gold = 0
    pair_tp = pair_pred = pair_gold = 0
    s_tp, s_fp, s_fn = {}, {}, {}

    for sentence, label, prediction in zip(
        frame["sentence"], frame["labels"], frame["preds"]
    ):
        gold_pairs = _dedup_pairs(extract_fn("absa", label, sent=sentence))
        pred_pairs = _dedup_pairs(
            extract_fn("absa", prediction, do_fuzzy=do_fuzzy, sent=sentence)
        )

        gold_aspects = {aspect for aspect, _ in gold_pairs}
        pred_aspects = {aspect for aspect, _ in pred_pairs}
        asp_gold += len(gold_aspects)
        asp_pred += len(pred_aspects)
        asp_tp += len(gold_aspects & pred_aspects)

        gold_set = set(gold_pairs)
        pred_set = set(pred_pairs)
        pair_gold += len(gold_set)
        pair_pred += len(pred_set)
        pair_tp += len(gold_set & pred_set)

        # Greedy one-to-one matching of aspect occurrences for sentiment scoring.
        remaining = list(pred_pairs)
        for aspect, polarity in gold_pairs:
            hits = [p for p in remaining if p[0] == aspect]
            if not hits:
                s_fn[polarity] = s_fn.get(polarity, 0) + 1
                continue
            chosen = (aspect, polarity) if (aspect, polarity) in hits else hits[0]
            remaining.remove(chosen)
            if chosen[1] == polarity:
                s_tp[polarity] = s_tp.get(polarity, 0) + 1
            else:
                s_fn[polarity] = s_fn.get(polarity, 0) + 1
                s_fp[chosen[1]] = s_fp.get(chosen[1], 0) + 1
        for _, polarity in remaining:
            s_fp[polarity] = s_fp.get(polarity, 0) + 1

    asp_p, asp_r, asp_f1 = _prf(asp_tp, asp_pred, asp_gold)
    pair_p, pair_r, pair_f1 = _prf(pair_tp, pair_pred, pair_gold)

    all_classes = sorted({c for c in list(s_tp) + list(s_fn) + list(s_fp)})
    macro_all, per_class = _macro_f1(s_tp, s_fp, s_fn, all_classes)
    macro_3, per_class_3 = _macro_f1(s_tp, s_fp, s_fn, SENTI_CLASSES_3)

    return {
        "asp": {"precision": asp_p, "recall": asp_r, "f1": asp_f1},
        "senti": {
            "macro_f1": macro_all,
            "macro_f1_3class": macro_3,
            "per_class": per_class,
            "per_class_3class": per_class_3,
        },
        "pair": {"precision": pair_p, "recall": pair_r, "f1": pair_f1},
        "counts": {"gold_aspects": asp_gold, "pred_aspects": asp_pred,
                   "gold_pairs": pair_gold, "pred_pairs": pair_pred},
    }


def cal_f1_score(frame, tokenizer, extract_fn, do_fuzzy=False):
    """Compute micro-averaged aspect-sentiment pair P/R/F1.

    ABSA pair evaluation is set-based: within one sentence each distinct
    (aspect, sentiment) pair is counted once.  A generative model such as
    Paraphrase/T5 may emit the same pair several times in one prediction
    (e.g. "food is great; food is great; ...").  Counting every occurrence
    as a separate match can push recall above 1.0 and inflate F1, which in
    turn selects a degenerate checkpoint as "best".  We therefore
    deduplicate both the gold and the predicted pairs per sentence before
    accumulating the micro counts.  This matches the standard pair-level
    F1 used by the DS2-ABSA paper and keeps recall <= 1.0.
    """
    true_count = 0
    predicted_count = 0
    matched_count = 0
    for sentence, label, prediction in zip(
        frame["sentence"], frame["labels"], frame["preds"]
    ):
        true_pairs = {
            tuple(pair) for pair in extract_fn("absa", label, sent=sentence)
        }
        predicted_pairs = {
            tuple(pair)
            for pair in extract_fn(
                "absa", prediction, do_fuzzy=do_fuzzy, sent=sentence
            )
        }
        true_count += len(true_pairs)
        predicted_count += len(predicted_pairs)
        matched_count += len(true_pairs & predicted_pairs)
    if not true_count or not predicted_count or not matched_count:
        return 0.0, 0.0, 0.0
    precision = matched_count / predicted_count
    recall = matched_count / true_count
    return precision, recall, 2 * precision * recall / (precision + recall)
