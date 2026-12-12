import random

import spacy

from prompts.instance_driven import (
    combination_prompt,
    mask_generate_prompt,
    paraphrase_prompt,
)
from prompts.templates import get_input_template
from utils.utils import data_file, output_path, read_json, write_json


spacy.require_cpu()
nlp = spacy.load("en_core_web_sm")


def mask_aspect_terms(sentence, aspects, window_size=2):
    doc = nlp(sentence)
    masks = [False] * len(doc)
    for aspect in aspects:
        start_token = next(
            token.i for token in doc if token.idx >= int(aspect["from"])
        )
        end_token = next(
            token.i
            for token in doc
            if token.idx + len(token.text) >= int(aspect["to"])
        )
        start = max(start_token - window_size, 0)
        end = min(end_token + window_size, len(doc) - 1)
        for index in range(start, end + 1):
            masks[index] = True
    words = ["<mask>" if masks[index] else token.text for index, token in enumerate(doc)]
    output = []
    for word in words:
        if word == "<mask>" and output and output[-1] == "<mask>":
            continue
        output.append(word)
    return " ".join(output)


def mask_context(sentence, aspects, sample_times=2):
    doc = nlp(sentence)
    aspect_tokens = [False] * len(doc)
    for aspect in aspects:
        start = int(aspect["from"])
        end = int(aspect["to"])
        for token in doc:
            if not (token.idx >= end or token.idx + len(token.text) <= start):
                aspect_tokens[token.i] = True
    outputs = []
    for _ in range(sample_times):
        start = random.randint(0, int(len(doc) * 0.4))
        end = min(start + int(len(doc) * 0.6), len(doc))
        words = [
            "<mask>" if start <= index < end and not aspect_tokens[index] else token.text
            for index, token in enumerate(doc)
        ]
        output = []
        for word in words:
            if word == "<mask>" and output and output[-1] == "<mask>":
                continue
            output.append(word)
        outputs.append(" ".join(output))
    return outputs


def example_text(example):
    label = [
        [aspect["target"], aspect["polarity"]]
        for aspect in example["aspects"]
    ]
    return get_input_template(example) + f"{label}\n\n"


def get_instance_prompts(domain, dataset, seed, num_shots):
    train = read_json(data_file(domain, f"sample{num_shots}_{dataset}.json"))
    train = [example for example in train if example["aspects"]]
    random.seed(seed)
    output = []
    domain_name = "restaurant" if "res" in domain else "laptop"

    for example in train:
        prompt = paraphrase_prompt.replace("{domain}", domain_name)
        output.append(
            {
                "ID": f"{example['ID']}_paraphrase_one",
                "prompt_aug": (
                    prompt
                    + example_text(example)
                    + "4 Diverse Paraphrased Sentences with Labels:\n\n1. Sentence: "
                ),
            }
        )

    combinations = set()
    maximum = min(1000, len(train) * (len(train) - 1))
    while len(combinations) < maximum:
        first = random.randint(0, len(train) - 1)
        second = random.randint(0, len(train) - 1)
        if first == second:
            continue
        identifier = f"{train[first]['ID']}_{train[second]['ID']}_paraphrase_comb"
        if identifier in combinations:
            continue
        combinations.add(identifier)
        prompt = combination_prompt.replace("{domain}", domain_name)
        output.append(
            {
                "ID": identifier,
                "prompt_aug": (
                    prompt
                    + "1. "
                    + example_text(train[first])
                    + "2. "
                    + example_text(train[second])
                    + "4 Diverse Combined Sentences with Labels:\n\n1. Sentence: "
                ),
            }
        )

    for example in train:
        for window in [0, 2]:
            masked = mask_aspect_terms(
                example["sentence"], example["aspects"], window_size=window
            )
            prompt = mask_generate_prompt.replace("{domain}", domain_name).replace(
                "{mask}", masked
            )
            output.append(
                {
                    "ID": f"{example['ID']}_aspect_mask_{window}",
                    "prompt_aug": (
                        prompt
                        + example_text(example)
                        + "4 Diverse Reconstructed Sentences with Labels:\n\n1. Sentence: "
                    ),
                }
            )
        for index, masked in enumerate(
            mask_context(example["sentence"], example["aspects"])
        ):
            prompt = mask_generate_prompt.replace("{domain}", domain_name).replace(
                "{mask}", masked
            )
            output.append(
                {
                    "ID": f"{example['ID']}_context_mask_{index}",
                    "prompt_aug": (
                        prompt
                        + example_text(example)
                        + "4 Diverse Reconstructed Sentences with Labels:\n\n1. Sentence: "
                    ),
                }
            )

    write_json(
        output_path("prompts", f"instance_{domain}_{dataset}{num_shots}.json"),
        output,
    )
    return output
