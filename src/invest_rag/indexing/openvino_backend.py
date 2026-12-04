"""可选 Intel 推理后端，沿用 BGE 的 CLS 池化和归一化，缓存独立于 PyTorch。"""

from pathlib import Path

import numpy as np


def compile_bge(model, directory: Path, device):
    import openvino as ov

    if getattr(model, "cached_openvino_runtime", False):
        return compile_cached(directory, device)
    pool = model[1]
    mode = getattr(pool, "pooling_mode", None)
    cls_only = mode == "cls" if mode is not None else (
        getattr(pool, "pooling_mode_cls_token", False) and not any(getattr(pool, name, False) for name in
        ["pooling_mode_mean_tokens", "pooling_mode_max_tokens", "pooling_mode_mean_sqrt_len_tokens",
         "pooling_mode_weightedmean_tokens", "pooling_mode_lasttoken"]))
    if not cls_only or model[0].auto_model.config.model_type != "bert":
        raise ValueError("OpenVINO 适配器仅支持已验证的 BERT CLS 池化模型")
    core = ov.Core()
    if device not in core.available_devices:
        raise ValueError(f"OpenVINO 设备不可用：{device}")
    path = directory / "model.xml"
    if not path.exists():
        import torch

        directory.mkdir(parents=True, exist_ok=True)

        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = model[0].auto_model

            def forward(self, input_ids, attention_mask, token_type_ids):
                hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                                      token_type_ids=token_type_ids, return_dict=False)[0]
                return torch.nn.functional.normalize(hidden[:, 0, :], p=2, dim=1)

        example = dict(model.tokenizer(["公开财报营业收入"], return_tensors="pt"))
        shape = [ov.Dimension(1, 64), ov.Dimension(1, model.max_seq_length)]
        with torch.no_grad():
            converted = ov.convert_model(Encoder().eval(), example_input=example,
                                         input=[(name, shape) for name in example])
        ov.save_model(converted, str(path), compress_to_fp16=False)
    return compile_cached(directory, device)


def compile_cached(directory, device):
    import openvino as ov

    core = ov.Core()
    if device not in core.available_devices:
        raise ValueError(f"OpenVINO 设备不可用：{device}")
    compiled = core.compile_model(str(directory / "model.xml"), device, {"INFERENCE_PRECISION_HINT": "f16",
                                                                        "CACHE_DIR": str(directory / "compiled")})
    return compiled, core.get_property(device, "FULL_DEVICE_NAME")


def encode(compiled, tokenizer, texts, max_length):
    inputs = dict(tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="np"))
    vectors = compiled(inputs)[0].copy().astype("float32")
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
