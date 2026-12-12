TAG_SENTIMENT = {
    1: "negative",
    3: "neutral",
    5: "positive",
    7: "conflict",
}


def decode_tag_spans(labels, offsets):
    spans = []
    index = 0
    while index < len(labels):
        label = int(labels[index])
        if label not in TAG_SENTIMENT:
            index += 1
            continue
        start, end = [int(value) for value in offsets[index]]
        if start == end == 0:
            index += 1
            continue
        cursor = index + 1
        while cursor < len(labels) and int(labels[cursor]) == label + 1:
            next_start, next_end = [int(value) for value in offsets[cursor]]
            if next_start == next_end == 0:
                break
            end = next_end
            cursor += 1
        spans.append((start, end, label))
        index = cursor
    return spans


def decode_tag_sequence(labels, offsets, sentence):
    pairs = []
    for start, end, label in decode_tag_spans(labels, offsets):
        pairs.append([sentence[start:end], TAG_SENTIMENT[label]])
    return pairs


def tag_f1(frame):
    """Pair-level P/R/F1 for BIO tagging, computed over unique spans.

    Deduplicate gold and predicted spans per sentence so that repeated
    predictions cannot be counted multiple times (which could push recall
    above 1.0).  Spans are ``(start, end, label)`` tuples and hashable.
    """
    true_count = 0
    predicted_count = 0
    matched_count = 0
    for sentence, offsets, labels, predictions in zip(
        frame["sentence"], frame["offsets"], frame["labels"], frame["preds"]
    ):
        true_spans = set(decode_tag_spans(labels, offsets))
        predicted_spans = set(decode_tag_spans(predictions, offsets))
        true_count += len(true_spans)
        predicted_count += len(predicted_spans)
        matched_count += len(true_spans & predicted_spans)
    if not true_count or not predicted_count or not matched_count:
        return 0.0, 0.0, 0.0
    precision = matched_count / predicted_count
    recall = matched_count / true_count
    return precision, recall, 2 * precision * recall / (precision + recall)
