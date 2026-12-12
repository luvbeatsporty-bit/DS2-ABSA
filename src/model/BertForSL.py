import torch
import torch.nn as nn
from torchcrf import CRF
from transformers import BertConfig, BertModel


class BertForSequenceLabeling(nn.Module):
    def __init__(self, args, num_labels=9):
        super().__init__()
        self.num_labels = num_labels
        self.bert = BertModel.from_pretrained(args.model_path)
        self.config = BertConfig.from_pretrained(args.model_path)
        self.dropout = nn.Dropout(args.dropout)
        self.classifier = nn.Linear(self.config.hidden_size, num_labels)
        self.classifier.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
        self.classifier.bias.data.zero_()
        self.crf = CRF(num_labels, batch_first=True)

    def decode(self, logits, attention_mask, input_ids):
        decoded = self.crf.decode(logits, mask=attention_mask.bool())
        predictions = torch.full_like(input_ids, -1, dtype=torch.long)
        for index, (sequence, mask) in enumerate(zip(decoded, attention_mask)):
            predictions[index, mask.bool()] = torch.tensor(
                sequence, dtype=torch.long, device=input_ids.device
            )
        return predictions

    def forward(self, input_ids, attention_mask=None, token_type_ids=None, labels=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        logits = self.classifier(self.dropout(outputs.last_hidden_state))
        predictions = self.decode(logits, attention_mask, input_ids)
        if labels is None:
            return predictions
        loss = -self.crf(
            logits, labels, mask=attention_mask.bool(), reduction="mean"
        )
        return loss, predictions
