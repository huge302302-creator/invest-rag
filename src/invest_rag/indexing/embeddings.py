"""真实 BGE 编码，归一化；缓存按模型文件内容及文本区分。"""

import hashlib
import json
import os
import threading
from pathlib import Path

import numpy as np

QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


class BGEEncoder:
    def __init__(self, model: str, cache_dir: Path):
        def load_torch():
            import torch
            from sentence_transformers import SentenceTransformer

            torch.set_num_threads(min(4, torch.get_num_threads()))
            return SentenceTransformer(model, device="cpu", trust_remote_code=False)

        self.backend = os.getenv("RAG_EMBEDDING_BACKEND", "torch")
        path = Path(model)
        if self.backend == "openvino" and (path / "tokenizer.json").is_file():
            from invest_rag.indexing.cached_runtime import cached_model

            self.model = cached_model(path)
        else:
            self.model = load_torch()
        # 本地路径时对权重/词表/配置计算内容哈希，防止原地换模型后误用旧索引。
        path = Path(model)
        config = {"model": model, "prefix": QUERY_PREFIX, "max_length": self.model.max_seq_length}
        self.backend_info = {"engine": self.backend, "device": "CPU", "precision": "float32"}
        if self.backend == "openvino":
            import openvino as ov

            self.backend_info.update(device=os.getenv("RAG_EMBEDDING_DEVICE", "GPU"),
                                     precision="float16", version=ov.__version__)
            config["backend"] = self.backend_info
        elif self.backend != "torch":
            raise ValueError("未知嵌入后端")
        signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
        if path.is_dir():
            for p in sorted(path.rglob("*")):
                if p.is_file() and p.suffix in {".safetensors", ".bin", ".json", ".txt"}:
                    signature.update(str(p.relative_to(path)).encode())
                    with p.open("rb") as stream:
                        for block in iter(lambda: stream.read(1024 * 1024), b""):
                            signature.update(block)
        else:
            # 远端模型的缓存提交号；无法解析时拒绝创建无版本索引。
            from huggingface_hub import snapshot_download

            snapshot = snapshot_download(model, local_files_only=True)
            signature.update(Path(snapshot).name.encode())
        self.signature = signature.hexdigest()
        self.cache_dir = cache_dir / self.signature
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.compiled = None
        self.progress = None
        # OpenVINO 的单个 CompiledModel 隐式 InferRequest 与 torch 前向都不是线程安全的；
        # 串行化前向计算，缓存命中路径不取锁，保证并发请求安全。
        self._forward_lock = threading.Lock()
        self.batch_size = int(os.getenv("RAG_EMBEDDING_BATCH_SIZE", "64" if self.backend == "openvino" else "24"))
        if not 1 <= self.batch_size <= 64:
            raise ValueError("嵌入 batch_size 须为 1 至 64")
        if self.backend == "openvino":
            from invest_rag.indexing.openvino_backend import compile_bge

            if not (self.cache_dir / "openvino/model.xml").exists():
                self.model = load_torch()
            self.compiled, name = compile_bge(self.model, self.cache_dir / "openvino", self.backend_info["device"])
            self.backend_info["device_name"] = name

    @property
    def tokenizer(self):
        return self.model.tokenizer

    def encode(self, texts: list[str], query=False) -> np.ndarray:
        if not texts:
            return np.empty((0, self.model.get_sentence_embedding_dimension()), dtype="float32")
        prepared = [(QUERY_PREFIX + t) if query else t for t in texts]
        paths = [self.cache_dir / (hashlib.sha256(t.encode()).hexdigest() + ".npy") for t in prepared]
        results, missing = {}, []
        for i, p in enumerate(paths):
            if p.exists():
                results[i] = np.load(p, allow_pickle=False)
            else:
                missing.append(i)
        if missing:
            missing.sort(key=lambda i: len(prepared[i]), reverse=True)
            with self._forward_lock:
                for start in range(0, len(missing), self.batch_size):
                    indices = missing[start:start + self.batch_size]
                    batch = [prepared[i] for i in indices]
                    if self.compiled is not None:
                        from invest_rag.indexing.openvino_backend import encode

                        vectors = encode(self.compiled, self.tokenizer, batch, self.model.max_seq_length)
                    else:
                        vectors = self.model.encode(batch, batch_size=self.batch_size, normalize_embeddings=True,
                                                    convert_to_numpy=True, show_progress_bar=False).astype("float32")
                    for i, vector in zip(indices, vectors, strict=True):
                        results[i] = vector
                        tmp = paths[i].with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
                        with tmp.open("wb") as stream:
                            np.save(stream, vector, allow_pickle=False)
                        tmp.replace(paths[i])
                    if self.progress is not None:
                        self.progress(len(results), len(texts))
        return np.ascontiguousarray([results[i] for i in range(len(texts))], dtype="float32")
