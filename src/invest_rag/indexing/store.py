"""版本目录 + CURRENT 指针；JSON/NPY/FAISS 持久化，无 pickle 反序列化。"""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np

from invest_rag.core.models import Chunk
from invest_rag.data.documents import load_chunks
from invest_rag.data.manifest import digest


def embedding_text(chunk: Chunk):
    return f"{chunk.company} {chunk.period} {chunk.title} {chunk.section}\n{chunk.text}"


class IndexStore:
    def __init__(self, chunks, vectors, manifest):
        self.chunks = chunks
        self.vectors = np.ascontiguousarray(vectors, dtype="float32")
        self.manifest = manifest
        self.faiss: faiss.Index = faiss.IndexFlatIP(self.vectors.shape[1])
        self.faiss.add(self.vectors)

    @classmethod
    def build(cls, settings, encoder, persist=True):
        chunks = load_chunks(settings.corpus_dir, settings.chunk_size, settings.overlap)
        vectors = encoder.encode([embedding_text(c) for c in chunks])
        manifest = {
            "schema": 1,
            "model_signature": encoder.signature,
            "model": settings.model,
            "chunk_size": settings.chunk_size,
            "overlap": settings.overlap,
            "corpus_fingerprint": digest(json.dumps([c.to_dict() for c in chunks], ensure_ascii=False)),
            "documents": len({c.doc_id for c in chunks}),
            "chunks": len(chunks),
            "dimension": vectors.shape[1],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        store = cls(chunks, vectors, manifest)
        if persist:
            store.save(settings.index_dir)
        return store

    def save(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        version = uuid.uuid4().hex
        target = directory / version
        target.mkdir()
        (target / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in self.chunks], ensure_ascii=False), encoding="utf-8"
        )
        np.save(target / "vectors.npy", self.vectors, allow_pickle=False)
        faiss.write_index(self.faiss, str(target / "index.faiss"))
        for name in ["chunks.json", "vectors.npy", "index.faiss"]:
            import hashlib

            self.manifest.setdefault("files", {})[name] = hashlib.sha256(
                (target / name).read_bytes()
            ).hexdigest()
        (target / "manifest.json").write_text(
            json.dumps(self.manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        pointer = directory / (version + ".tmp")
        pointer.write_text(version, encoding="ascii")
        pointer.replace(directory / "CURRENT")

    @classmethod
    def load(cls, settings, encoder, check_corpus=True):
        version = (settings.index_dir / "CURRENT").read_text(encoding="ascii").strip()
        if len(version) != 32 or any(c not in "0123456789abcdef" for c in version):
            raise ValueError("无效索引版本")
        target = settings.index_dir / version
        manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        if manifest["model_signature"] != encoder.signature:
            raise ValueError("索引模型与查询模型不一致，请重新 build")
        if (manifest["chunk_size"], manifest["overlap"]) != (settings.chunk_size, settings.overlap):
            raise ValueError("分块配置已改变，请重新 build")
        import hashlib

        for name, expected in manifest["files"].items():
            if hashlib.sha256((target / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"索引文件校验失败：{name}")
        chunks = [Chunk(**c) for c in json.loads((target / "chunks.json").read_text(encoding="utf-8"))]
        if check_corpus:
            fresh = load_chunks(settings.corpus_dir, settings.chunk_size, settings.overlap)
            if (
                digest(json.dumps([c.to_dict() for c in fresh], ensure_ascii=False))
                != manifest["corpus_fingerprint"]
            ):
                raise ValueError("语料发生变化，请重新 build")
        vectors = np.load(target / "vectors.npy", allow_pickle=False)
        if vectors.shape != (len(chunks), manifest["dimension"]):
            raise ValueError("向量与文本数量不匹配")
        store = cls(chunks, vectors, manifest)
        store.faiss = faiss.read_index(str(target / "index.faiss"))
        return store
