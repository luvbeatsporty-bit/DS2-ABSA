import random

from transformers import AutoTokenizer

from utils.instructions import bos_instruct, eos_instruct


SENTIMENT_TAG = {
    "negative": "NEG",
    "neutral": "NEU",
    "positive": "POS",
}


def random_mask(text, probability, mask_token):
    words = text.split()
    if len(words) == 1:
        return text
    return " ".join(
        word
        if "{{aspect_" in word or random.random() > probability
        else mask_token
        for word in words
    )


def random_deletion(text, probability):
    words = text.split()
    if len(words) == 1:
        return text
    kept = [
        word
        for word in words
        if "{{aspect_" in word or random.random() > probability
    ]
    return " ".join(kept or [random.choice(words)])


def add_noise(sentence, aspects, output_type):
    protected = sentence
    adjusted = [dict(aspect) for aspect in aspects]
    offset = 0
    for index, aspect in enumerate(aspects):
        start = int(aspect["from"]) + offset
        end = int(aspect["to"]) + offset
        marker = f"{{{{aspect_{index}}}}}"
        if protected[start:end] != aspect["target"]:
            raise ValueError("Aspect span does not match its sentence")
        protected = protected[:start] + marker + protected[end:]
        offset += len(marker) - (end - start)

    if random.random() < 0.5:
        if random.choice(("mask", "delete")) == "mask":
            token = "[MASK]" if output_type == "bio" else "<extra_id_0>"
            protected = random_mask(protected, 0.1, token)
        else:
            protected = random_deletion(protected, 0.1)

    for index, aspect in enumerate(adjusted):
        marker = f"{{{{aspect_{index}}}}}"
        start = protected.find(marker)
        if start < 0:
            return sentence, [dict(item) for item in aspects]
        target = aspect["target"]
        protected = protected[:start] + target + protected[start + len(marker):]
        aspect["from"] = start
        aspect["to"] = start + len(target)
    return protected, adjusted


class Tokenizer4ABSA:
    def __init__(self, max_seq_len, pretrained_model, llm=False):
        kwargs = {"padding_side": "left"} if llm else {}
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_model, **kwargs)
        if llm and not self.tokenizer.pad_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.max_seq_len = max_seq_len

    def input4llm(self, text):
        return self.tokenizer(
            text,
            max_length=self.max_seq_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

    def txt2enc(self, text, text_pair=None):
        return self.tokenizer(
            text,
            text_pair=text_pair,
            add_special_tokens=True,
            max_length=self.max_seq_len,
            return_attention_mask=True,
            return_token_type_ids=True,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

    def label_tokens(
        self,
        source,
        mode="train",
        task="absa",
        output_type="extraction",
        domain="res",
        noise=False,
    ):
        data = dict(source)
        sentence = data["sentence"]
        aspects = sorted(
            [dict(aspect) for aspect in data.get("aspects", [])],
            key=lambda aspect: int(aspect["from"]),
        )
        encoded_sentence = sentence
        if noise:
            encoded_sentence, aspects = add_noise(sentence, aspects, output_type)

        input_max_length = self.max_seq_len
        if output_type == "instruct":
            encoded_sentence = bos_instruct[domain] + encoded_sentence + eos_instruct
            input_max_length += 128

        encoding = self.tokenizer(
            encoded_sentence,
            return_offsets_mapping=True,
            max_length=input_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].view(-1)
        attention_mask = encoding["attention_mask"].view(-1)
        offsets = encoding["offset_mapping"].squeeze(0)
        bio_tags = ["O"] * len(input_ids)
        labels = self.tokenizer(
            "",
            max_length=self.max_seq_len,
            padding="max_length",
            return_tensors="pt",
        )["input_ids"].squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100

        if mode == "train" and output_type == "bio":
            for aspect in aspects:
                sentiment = SENTIMENT_TAG.get(aspect["polarity"])
                if sentiment is None:
                    continue
                start_char = int(aspect["from"])
                end_char = int(aspect["to"])
                first = True
                for index, (start, end) in enumerate(offsets.tolist()):
                    if start == end == 0:
                        continue
                    if start >= start_char and end <= end_char:
                        prefix = "B" if first else "I"
                        bio_tags[index] = f"{prefix}-{sentiment}"
                        first = False

        if mode == "train" and output_type != "bio":
            pairs = []
            for aspect in aspects:
                if int(aspect["from"]) == -1:
                    continue
                target = aspect["target"]
                sentiment = aspect["polarity"]
                if output_type == "paraphrase":
                    pairs.append(f"{target} is {sentiment}")
                elif output_type == "instruct":
                    pairs.append(f"{target}:{sentiment}")
                else:
                    pairs.append(f"({target}, {sentiment})")

            separator = ", " if output_type == "instruct" else "; "
            empty = {
                "instruct": "noaspectterm:none",
                "paraphrase": "none",
                "extraction": "None",
            }[output_type]
            target_text = separator.join(pairs) or empty
            labels = self.tokenizer(
                target_text,
                max_length=self.max_seq_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )["input_ids"].squeeze(0)
            labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "idx": data["ID"],
            "sentence": sentence,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "offsets": offsets,
            "tokens": self.tokenizer.convert_ids_to_tokens(input_ids),
            "bio": bio_tags,
            "labels": labels,
        }
