"""真实 BGE 编码，归一化；缓存按模型文件内容及文本区分。"""

import hashlib
import json
from pathlib import Path

import numpy as np

QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


class BGEEncoder:
    def __init__(self, model: str, cache_dir: Path):
        from sentence_transformers import SentenceTransformer
        import torch

        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.model = SentenceTransformer(model, device="cpu", trust_remote_code=False)
        # 本地路径时对权重/词表/配置计算内容哈希，防止原地换模型后误用旧索引。
        path = Path(model)
        config = {"model": model, "prefix": QUERY_PREFIX, "max_length": self.model.max_seq_length}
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
            vectors = self.model.encode(
                [prepared[i] for i in missing],
                batch_size=24,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype("float32")
            for i, vector in zip(missing, vectors):
                results[i] = vector
                # 每个进程使用自己的临时文件，再原子替换。
                import os

                tmp = paths[i].with_suffix(f".{os.getpid()}.tmp")
                with tmp.open("wb") as stream:
                    np.save(stream, vector, allow_pickle=False)
                tmp.replace(paths[i])
        return np.ascontiguousarray([results[i] for i in range(len(texts))], dtype="float32")
