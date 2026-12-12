"""TAG-BERT 正式标签体系一致性测试（标准库 unittest，无 pytest / 无训练依赖）。

运行方式（在项目 src 目录）：
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python test_label_consistency.py -v

背景（正式实现口径，见 docs/PHASE3_6_标签体系与MELM隔离审计报告.md）：
- 三组正式实验的 BIO 编码为 7 类：O + B/I × 3 种情感（NEG/NEU/POS）。
- 模型输出头保留 9 维，是给 Conflict 预留的结构维度，不等于正式训练使用 9 类标签。
- ABSATokenizer.SENTIMENT_TAG 只含 negative/neutral/positive；未知情感（含 conflict）
  在 label_tokens 中走 SENTIMENT_TAG.get(...) -> None -> continue，被静默跳过，
  对应 token 保持 "O"，不会产生 B-CONFLICT / I-CONFLICT。
- 2026-12-06 的 9 类标签修改属于后续本地扩展，不属于正式实验版本；
  本测试按正式 7 类实现编写，不作为 conflict-9class 扩展的验收项。

覆盖内容：
A. 标签映射：7 类、ID 0-6 连续、无 B/I-CONFLICT、映射顺序正确。
B. 正常情感编码：negative/neutral/positive 的 B/I 边界正确，且能被解码逻辑还原。
C. Conflict 行为：实际调用编码函数验证其被跳过、token 全 O、不产生 CONFLICT BIO 标签。
D. 模型结构：模型头与 train/infer 仍为 9 维（静态解析，不加载权重）。
"""

import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from utils.data_utils import LABEL_LIST
from utils.tagging import TAG_SENTIMENT, decode_tag_sequence
from utils.ABSATokenizer import SENTIMENT_TAG, Tokenizer4ABSA

# 正式 7 类 BIO 标签（id 0-6）
FORMAL_LABELS = [
    "O",
    "B-NEG",
    "I-NEG",
    "B-NEU",
    "I-NEU",
    "B-POS",
    "I-POS",
]
# 正式情感映射：只有 3 种，无 conflict
FORMAL_SENTIMENT_TAG = {
    "negative": "NEG",
    "neutral": "NEU",
    "positive": "POS",
}


class LabelDefinitionTest(unittest.TestCase):
    """A. 正式 7 类标签映射检查。"""

    def test_01_label_list_is_formal_7(self):
        self.assertEqual(LABEL_LIST["absa"], FORMAL_LABELS)
        self.assertEqual(len(LABEL_LIST["absa"]), 7)

    def test_02_ids_contiguous_and_no_conflict(self):
        labels = LABEL_LIST["absa"]
        self.assertEqual(list(range(len(labels))), list(range(7)))
        self.assertNotIn("B-CONFLICT", labels)
        self.assertNotIn("I-CONFLICT", labels)
        self.assertTrue(all("CONFLICT" not in tag for tag in labels))

    def test_03_sentiment_mapping_correct(self):
        self.assertEqual(SENTIMENT_TAG, FORMAL_SENTIMENT_TAG)
        self.assertNotIn("conflict", SENTIMENT_TAG)

    def test_04_id_name_order_consistent(self):
        labels = LABEL_LIST["absa"]
        for idx, tag in enumerate(labels):
            self.assertEqual(labels.index(tag), idx)
        # 每个 B 标签都存在对应 I 标签，且 I = B 的 id + 1
        for idx, tag in enumerate(labels):
            if tag.startswith("B-"):
                self.assertEqual(labels[idx + 1], "I-" + tag[2:])


class ModelStructureTest(unittest.TestCase):
    """D. 模型结构检查：9 维输出头保持不变（静态解析，不加载权重）。"""

    def test_05_model_head_is_9_dim(self):
        src = (ROOT / "model" / "BertForSL.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        default_num_labels = None
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "__init__":
                for arg, default in zip(
                    node.args.args[-len(node.args.defaults):], node.args.defaults
                ):
                    if arg.arg == "num_labels":
                        default_num_labels = ast.literal_eval(default)
        self.assertEqual(default_num_labels, 9)
        self.assertIn("nn.Linear(self.config.hidden_size, num_labels)", src)
        self.assertIn("CRF(num_labels, batch_first=True)", src)
        for name in ("train_tag_bert.py", "infer_tag_bert.py"):
            script = (ROOT / name).read_text(encoding="utf-8")
            self.assertIn("num_labels=9", script, name)

    def test_06_decode_table_keeps_reserved_conflict_id(self):
        # 解码表仍保留 id=7 的 conflict 映射，印证 9 维输出头是预留结构；
        # 但正式 BIO 编码标签只有 7 类（id 0-6），不会产出 id 7/8。
        self.assertEqual(TAG_SENTIMENT[7], "conflict")
        self.assertGreater(max(TAG_SENTIMENT), len(FORMAL_LABELS) - 1)


class EncodeDecodeTest(unittest.TestCase):
    """B/C. 正常情感编码与 Conflict 跳过行为（真实调用编码函数）。"""

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = Tokenizer4ABSA(128, "bert-base-uncased", llm=False)
        cls.id_of = {tag: idx for idx, tag in enumerate(LABEL_LIST["absa"])}

    def _encode(self, sentence, target, polarity):
        start = sentence.find(target)
        self.assertGreaterEqual(start, 0, "target must appear in sentence")
        source = {
            "ID": "TEST",
            "sentence": sentence,
            "aspects": [
                {
                    "target": target,
                    "polarity": polarity,
                    "from": start,
                    "to": start + len(target),
                }
            ],
        }
        return self.tokenizer.label_tokens(
            source, mode="train", task="absa", output_type="bio", domain="res"
        )

    def test_07_normal_sentiments_encode(self):
        """negative/neutral/positive 的 B/I 边界正确，并能被解码逻辑还原。"""
        cases = [
            ("The food is great.", "food", "positive", ["B-POS"]),
            ("The slow service was bad.", "slow service", "negative", ["B-NEG", "I-NEG"]),
            ("The chicken wings were tasty.", "chicken wings", "neutral", ["B-NEU", "I-NEU"]),
        ]
        for sentence, target, polarity, expected in cases:
            enc = self._encode(sentence, target, polarity)
            tags = [tag for tag in enc["bio"] if tag != "O"]
            self.assertEqual(tags, expected, (sentence, tags))
            ids = [self.id_of[tag] for tag in enc["bio"]]
            pairs = decode_tag_sequence(ids, enc["offsets"].tolist(), sentence)
            self.assertIn([target, polarity], pairs, (sentence, pairs))

    def test_08_conflict_is_skipped_not_fourth_class(self):
        """Conflict 不是正式第 4 类：被 continue 跳过，token 保持 O，不产生 CONFLICT BIO。"""
        # 单词 conflict
        enc = self._encode("The food is good but bad.", "food", "conflict")
        self.assertTrue(all(tag == "O" for tag in enc["bio"]))
        self.assertNotIn("B-CONFLICT", enc["bio"])
        self.assertNotIn("I-CONFLICT", enc["bio"])
        ids = [self.id_of[tag] for tag in enc["bio"]]
        self.assertEqual(decode_tag_sequence(ids, enc["offsets"].tolist(), "The food is good but bad."), [])
        # 多词 conflict 同样被整体跳过
        enc2 = self._encode("The crispy chicken was good then bad.", "crispy chicken", "conflict")
        self.assertTrue(all(tag == "O" for tag in enc2["bio"]))

    def test_09_unknown_polarity_silently_skipped(self):
        """未知情感符合现有 continue 行为：不报错、不产生非 O 标签。"""
        enc = self._encode("The food is good.", "food", "surprise")
        self.assertTrue(all(tag == "O" for tag in enc["bio"]))
        self.assertNotIn("B-CONFLICT", enc["bio"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
