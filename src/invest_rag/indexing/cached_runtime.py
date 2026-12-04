"""已转换OpenVINO模型的轻量分词运行时，不导入训练框架。"""

import json
import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
from tokenizers import Tokenizer


class CachedTokenizer:
    def __init__(self, path, max_length):
        self.raw = Tokenizer.from_file(str(path / "tokenizer.json"))
        config = json.loads((path / "tokenizer_config.json").read_text(encoding="utf-8"))
        self.pad_token = config.get("pad_token", "[PAD]")
        self.pad_token_id = self.raw.token_to_id(self.pad_token)
        self.model_max_length = max_length
        self.lock = threading.RLock()

    def __call__(self, texts, add_special_tokens=True, truncation=False, padding=False,
                 max_length=None, return_tensors=None, return_offsets_mapping=False, return_length=False, **kwargs):
        single = isinstance(texts, str)
        with self.lock:
            if truncation:
                self.raw.enable_truncation(max_length or self.model_max_length)
            else:
                self.raw.no_truncation()
            if padding:
                self.raw.enable_padding(pad_id=self.pad_token_id, pad_token=self.pad_token,
                                        length=max_length if padding == "max_length" else None)
            else:
                self.raw.no_padding()
            encoded = self.raw.encode_batch([texts] if single else texts, add_special_tokens=add_special_tokens)
            result: dict[str, Any] = {"input_ids": [e.ids for e in encoded], "attention_mask": [e.attention_mask for e in encoded],
                      "token_type_ids": [e.type_ids for e in encoded]}
            if return_offsets_mapping:
                result["offset_mapping"] = [e.offsets for e in encoded]
            if return_length:
                result["length"] = [len(e.ids) for e in encoded]
            if return_tensors == "np":
                return {k: np.asarray(v, dtype=np.int64) for k, v in result.items()}
            return {k: v[0] if single else v for k, v in result.items()}

    def encode(self, text, add_special_tokens=True, **kwargs):
        return self(text, add_special_tokens=add_special_tokens, **kwargs)["input_ids"]

    def decode(self, ids, skip_special_tokens=True, **kwargs):
        with self.lock:
            return self.raw.decode(ids, skip_special_tokens=skip_special_tokens)


def cached_model(path):
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    pooling = json.loads((path / "1_Pooling/config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "bert" or not pooling.get("pooling_mode_cls_token") or any(
        value for key, value in pooling.items() if key.startswith("pooling_mode_") and key != "pooling_mode_cls_token"
    ):
        raise ValueError("轻量运行时仅支持已验证的BERT CLS池化模型")
    length = json.loads((path / "sentence_bert_config.json").read_text(encoding="utf-8"))["max_seq_length"]
    return SimpleNamespace(cached_openvino_runtime=True, max_seq_length=length,
                           tokenizer=CachedTokenizer(path, length),
                           get_sentence_embedding_dimension=lambda: config["hidden_size"])
