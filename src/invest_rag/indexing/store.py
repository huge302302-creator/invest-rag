"""版本目录 + CURRENT 指针；JSON/NPY/FAISS 持久化，无 pickle 反序列化。"""

import json
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np

from invest_rag.core.config import Settings
from invest_rag.core.models import Chunk
from invest_rag.data.corpus import chunk_spec, load_corpus, source_fingerprint
from invest_rag.data.manifest import digest
from invest_rag.retrieval.lexical import tokens


def array_items(path):
    """逐项解码数组，避免同时驻留整份JSON对象及规范化后的第二份对象树。"""
    text = path.read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    pos = 0
    while pos < len(text) and text[pos].isspace():
        pos += 1
    if pos == len(text) or text[pos] != "[":
        raise ValueError("索引JSON必须是数组")
    pos += 1
    first = True
    while True:
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos < len(text) and text[pos] == "]":
            if text[pos + 1:].strip():
                raise ValueError("JSON数组后有额外内容")
            return
        if not first:
            if pos == len(text) or text[pos] != ",":
                raise ValueError("JSON数组缺少分隔符")
            pos += 1
            while pos < len(text) and text[pos].isspace():
                pos += 1
        value, pos = decoder.raw_decode(text, pos)
        first = False
        yield value


def embedding_text(chunk: Chunk):
    return f"{chunk.company} {chunk.period} {chunk.title} {chunk.section}\n{chunk.text}"


class IndexStore:
    @staticmethod
    def index_config(settings=None):
        settings = settings or Settings()
        return {"type": "hnsw", "metric": "inner_product", "m": settings.hnsw_m,
                "ef_construction": settings.hnsw_ef_construction, "ef_search": settings.hnsw_ef_search}

    def __init__(self, chunks, vectors, manifest, *, index=None, lexical=None):
        self.chunks = chunks
        self.vectors = np.ascontiguousarray(vectors, dtype="float32")
        self.manifest = manifest
        self.lexical = lexical
        config = self.manifest.setdefault("index", self.index_config())
        if index is None:
            index = faiss.IndexHNSWFlat(self.vectors.shape[1], config["m"], faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = config["ef_construction"]
            index.hnsw.efSearch = config["ef_search"]
            index.add(self.vectors)
        self.faiss: faiss.Index = index

    @classmethod
    def build(cls, settings, encoder, persist=True):
        source_hash = source_fingerprint(settings) if settings.archive_path is not None else None
        chunks = load_corpus(settings, getattr(encoder, "tokenizer", None))
        lexical = None
        if settings.archive_path is not None:
            # CPU 分词和 GPU 编码并行；持久化词项，服务启动不再逐块重做分词。
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(cls.prepare_lexical, chunks, getattr(encoder, "lexical_progress", None))
                vectors = encoder.encode([embedding_text(c) for c in chunks])
                lexical = pending.result()
        else:
            vectors = encoder.encode([embedding_text(c) for c in chunks])
        if source_hash and source_fingerprint(settings) != source_hash:
            raise ValueError("构建期间语料发生变化，未发布索引，请重新 build")
        manifest = {
            "schema": 2,
            "index": cls.index_config(settings),
            "chunking": chunk_spec(settings).to_dict(),
            "archive_included": settings.archive_path is not None,
            "model_signature": encoder.signature,
            "model": settings.model,
            "chunk_size": settings.chunk_size,
            "overlap": settings.overlap,
            "corpus_fingerprint": digest(source_hash + json.dumps(chunk_spec(settings).to_dict()))
            if source_hash else digest(json.dumps([c.to_dict() for c in chunks], ensure_ascii=False)),
            "documents": len({c.doc_id for c in chunks}),
            "chunks": len(chunks),
            "pages": len({(c.doc_id, c.page) for c in chunks}),
            "dimension": vectors.shape[1],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if source_hash:
            manifest["source_fingerprint"] = source_hash
        if hasattr(encoder, "backend_info"):
            manifest["embedding_backend"] = encoder.backend_info
        store = cls(chunks, vectors, manifest, lexical=lexical)
        if persist:
            store.save(settings.index_dir)
        return store

    @staticmethod
    def prepare_lexical(chunks, progress=None):
        rows = []
        for i, c in enumerate(chunks):
            rows.append([sys.intern(t) for t in tokens(f"{c.company} {c.period} {c.title} {c.text}")])
            if progress is not None and (i % 128 == 0 or i + 1 == len(chunks)):
                progress(i + 1, len(chunks))
        return rows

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
        names = ["chunks.json", "vectors.npy", "index.faiss"]
        if self.lexical is not None:
            (target / "lexical.json").write_text(json.dumps(self.lexical, ensure_ascii=False), encoding="utf-8")
            names.append("lexical.json")
        for name in names:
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
        if (manifest.get("chunking", {}).get("method", "paragraph_chars") != settings.chunk_method
                or manifest.get("archive_included", False) != (settings.archive_path is not None)):
            raise ValueError("分块方法或全文档案配置已改变，请重新 build")
        config = cls.index_config(settings)
        saved_config = manifest.get("index", {})
        if any(saved_config.get(key) != config[key] for key in ("type", "metric", "m", "ef_construction")):
            raise ValueError("向量索引类型或 HNSW 构建参数已改变，请重新 build")
        import hashlib

        for name, expected in manifest["files"].items():
            with (target / name).open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"索引文件校验失败：{name}")
        parents: dict[str, str] = {}
        chunks = []
        for c in array_items(target / "chunks.json"):
            for key, value in c.items():
                if isinstance(value, str) and key not in {"text", "parent_text", "id"}:
                    c[key] = sys.intern(value)
            parent = c.get("parent_text", "")
            c["parent_text"] = parents.setdefault(parent, parent)
            chunks.append(Chunk(**c))
        del parents
        if check_corpus:
            if manifest.get("source_fingerprint"):
                changed = source_fingerprint(settings) != manifest["source_fingerprint"]
            else:
                fresh = load_corpus(settings, getattr(encoder, "tokenizer", None))
                changed = digest(json.dumps([c.to_dict() for c in fresh], ensure_ascii=False)) != manifest["corpus_fingerprint"]
            if changed:
                raise ValueError("语料发生变化，请重新 build")
        vectors = np.load(target / "vectors.npy", allow_pickle=False, mmap_mode="r")
        if vectors.shape != (len(chunks), manifest["dimension"]):
            raise ValueError("向量与文本数量不匹配")
        index = faiss.read_index(str(target / "index.faiss"))
        if (not isinstance(index, faiss.IndexHNSWFlat) or index.metric_type != faiss.METRIC_INNER_PRODUCT
                or index.d != vectors.shape[1] or index.ntotal != len(chunks)
                or getattr(index.hnsw, "nb_neighbors")(0) != 2 * config["m"]
                or index.hnsw.efConstruction != config["ef_construction"]):
            raise ValueError("HNSW 索引与向量或元数据不匹配，请重新 build")
        index.hnsw.efSearch = config["ef_search"]
        manifest["index"] = config
        lexical = None
        if "lexical.json" in manifest["files"]:
            lexical = [[sys.intern(t) for t in row] for row in array_items(target / "lexical.json")]
            if len(lexical) != len(chunks):
                raise ValueError("词项缓存与文本数量不匹配")
        return cls(chunks, vectors, manifest, index=index, lexical=lexical)
