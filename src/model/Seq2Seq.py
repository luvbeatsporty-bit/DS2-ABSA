import torch.nn as nn
from transformers import AutoModelForSeq2SeqLM


class Seq2SeqModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.model = AutoModelForSeq2SeqLM.from_pretrained(args.model_path)

    def forward(self, input_ids, attention_mask=None, labels=None):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True,
        ).loss
