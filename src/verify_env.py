#!/usr/bin/env python3
"""DS2-ABSA 环境自检脚本：验证依赖、语言资源、三个模型、两条训练链路。

用法（在 DS2-ABSA-main 目录下）：
    source env.sh
    python verify_env.py
"""
import argparse
import sys

import torch

ROOT = "${HOME}/Desktop/复现论文"
MODELS = f"{ROOT}/models"
BERT = f"{MODELS}/bert-base-uncased"
T5 = f"{MODELS}/t5-base"
TK = f"{MODELS}/tk-instruct-large-def-pos"


def check_deps():
    import numpy, pandas, transformers, torchcrf, nltk, fuzzywuzzy, editdistance, sentencepiece  # noqa
    print(f"[1/5] 依赖包 OK  (numpy {numpy.__version__}, torch {torch.__version__}, "
          f"transformers {transformers.__version__}, MPS={torch.backends.mps.is_available()})")


def check_nltk():
    from nltk import word_tokenize
    assert word_tokenize("The food was delicious.")[-1] == "."
    print("[2/5] NLTK punkt OK")


def check_models():
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, BertTokenizer, BertModel
    for name, path in [("bert-base-uncased", BERT), ("t5-base", T5),
                       ("tk-instruct-large-def-pos", TK)]:
        tok = AutoTokenizer.from_pretrained(path)
        if "bert" in name:
            m = BertModel.from_pretrained(path)
        else:
            m = AutoModelForSeq2SeqLM.from_pretrained(path)
        print(f"[3/5] 模型 {name} OK  (vocab {tok.vocab_size}, "
              f"params {sum(p.numel() for p in m.parameters()):,})")
        del m


def _run_one_device(device):
    """在数据+模型上跑一个 batch 的前向+反向。"""
    from utils.utils import read_json, synthetic_file
    from utils.ABSATokenizer import Tokenizer4ABSA
    from utils.data_utils import ABSADataset
    from model.BertForSL import BertForSequenceLabeling
    from model.Seq2Seq import Seq2SeqModel
    from torch.utils.data import DataLoader

    dev = torch.device(device)
    data = read_json(synthetic_file("res", "all", 5, "gpt-3.5-turbo-0125", "key", 0))[:8]

    # --- TAG-BERT ---
    sys.argv = ["x", "--domain", "res", "--mode", "synthetic_data",
                "--device", device, "--num_workers", "0", "--model_path", BERT]
    from train_tag_bert import build_parser as bert_parser
    a = bert_parser().parse_args(); a.task = "absa"
    tok = Tokenizer4ABSA(a.max_len, BERT, llm=False)
    ds = ABSADataset(data, a, tok, output_type="bio")
    b = next(iter(DataLoader(ds, batch_size=4, num_workers=0)))
    m = BertForSequenceLabeling(a, num_labels=9).to(dev)
    loss, _ = m(input_ids=b["input_ids"].to(dev), attention_mask=b["attention_mask"].to(dev),
                labels=b["label_ids"].to(dev))
    loss.backward()
    print(f"[4/5] TAG-BERT 训练链路 OK  (loss {loss.item():.3f})")

    # --- Paraphrase (T5) ---
    sys.argv = ["x", "--domain", "res", "--mode", "synthetic_data",
                "--device", device, "--num_workers", "0", "--model_path", T5]
    from utils.seq2seq_train import build_parser as sl_parser
    a2 = sl_parser("paraphrase").parse_args(); a2.task = "absa"
    tok2 = Tokenizer4ABSA(a2.max_len, T5, llm=False)
    ds2 = ABSADataset(data, a2, tok2, output_type="paraphrase")
    b2 = next(iter(DataLoader(ds2, batch_size=2, num_workers=0)))
    m2 = Seq2SeqModel(a2).to(dev)
    loss2 = m2(input_ids=b2["input_ids"].to(dev), attention_mask=b2["attention_mask"].to(dev),
               labels=b2["de_labels"].to(dev))
    loss2.backward()
    print(f"[5/5] Paraphrase(T5) 训练链路 OK  (loss {loss2.item():.3f})")


if __name__ == "__main__":
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"使用设备: {dev}\n")
    check_deps()
    check_nltk()
    check_models()
    _run_one_device(dev)
    print("\n========== 全部自检通过，环境可用于复现 ==========")
