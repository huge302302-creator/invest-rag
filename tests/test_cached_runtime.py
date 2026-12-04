import json

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from invest_rag.core.config import Settings
from invest_rag.indexing.cached_runtime import cached_model


def test_cached_tokenizer_padding_does_not_leak_into_chunk_offsets(tmp_path):
    tokenizer = Tokenizer(WordPiece({"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "hello": 4, "world": 5}))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    for name, value in [("config.json", {"model_type": "bert", "hidden_size": 512}),
                        ("sentence_bert_config.json", {"max_seq_length": 512}),
                        ("tokenizer_config.json", {"pad_token": "[PAD]"})]:
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")
    (tmp_path / "1_Pooling").mkdir()
    pooling = tmp_path / "1_Pooling/config.json"
    pooling.write_text(json.dumps({"pooling_mode_cls_token": True}), encoding="utf-8")
    model = cached_model(tmp_path)
    assert model.tokenizer(["hello", "hello world"], padding=True, return_tensors="np")["input_ids"].shape == (2, 4)
    assert model.tokenizer("hello world", add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"] == [(0, 5), (6, 11)]
    assert model.tokenizer("hello", add_special_tokens=False)["input_ids"] == [4]
    pooling.write_text(json.dumps({"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": True}), encoding="utf-8")
    with pytest.raises(ValueError):
        cached_model(tmp_path)


def test_eight_slots_are_explicitly_supported_but_not_the_default():
    assert Settings().agent_workers == 2
    assert Settings(agent_workers=8).agent_workers == 8
    with pytest.raises(ValueError):
        Settings(agent_workers=9)


@pytest.mark.parametrize("text", ['[]', '[1, {"text":"中文"}, ["重复", "重复"]]', '  [1,2]  '])
def test_array_reader_matches_standard_json(tmp_path, text):
    from invest_rag.indexing.store import array_items

    path = tmp_path / "data.json"
    path.write_text(text, encoding="utf-8")
    assert list(array_items(path)) == json.loads(text)


@pytest.mark.parametrize("text", ['[1,]', '[1] garbage', '{}', '[1 2]', '['])
def test_array_reader_rejects_malformed_or_trailing_data(tmp_path, text):
    from invest_rag.indexing.store import array_items

    path = tmp_path / "data.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        list(array_items(path))
