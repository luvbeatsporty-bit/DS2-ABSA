import torch
from torch.utils.data import Dataset


LABEL_LIST = {
    "absa": [
        "O",
        "B-NEG",
        "I-NEG",
        "B-NEU",
        "I-NEU",
        "B-POS",
        "I-POS",
    ]
}


class ABSADataset(Dataset):
    def __init__(self, data, cfg, tokenizer, mode="train", output_type="extraction", noise=False):
        self.data = data
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.mode = mode
        self.output_type = output_type
        self.noise = noise
        self.label_map = {label: index for index, label in enumerate(LABEL_LIST[cfg.task])}

    def __getitem__(self, index):
        encoded = self.tokenizer.label_tokens(
            self.data[index],
            mode=self.mode,
            task=self.cfg.task,
            output_type=self.output_type,
            domain=self.cfg.domain,
            noise=self.noise,
        )
        return {
            "ID": str(encoded["idx"]),
            "sentence": encoded["sentence"],
            "offsets": encoded["offsets"],
            "input_ids": encoded["input_ids"].long(),
            "attention_mask": encoded["attention_mask"].long(),
            "tokens": encoded["tokens"],
            "label_ids": torch.tensor(
                [self.label_map[tag] for tag in encoded["bio"]], dtype=torch.long
            ),
            "de_labels": encoded["labels"].long(),
        }

    def __len__(self):
        return len(self.data)
