"""显式元数据、结构分块及可核验的原文字符偏移。PDF 不做 OCR。"""

import json
import re
from pathlib import Path

import yaml
from pypdf import PdfReader

from invest_rag.core.models import Chunk
from invest_rag.data.manifest import REQUIRED, digest, validate_metadata


def read_document(path: Path):
    if path.suffix.lower() in {".md", ".txt"}:
        raw = path.read_text(encoding="utf-8-sig")
        if raw.startswith("---\n"):
            _, front, body = raw.split("---\n", 2)
            meta = yaml.safe_load(front)
        else:
            sidecar = path.with_suffix(path.suffix + ".json")
            if not sidecar.exists():
                raise ValueError(f"缺少元数据：{path.name}，需要 YAML front matter 或同名 .json")
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            body = raw
        pages = [(meta.get("page"), body)]
    elif path.suffix.lower() == ".pdf":
        meta = json.loads(path.with_suffix(".pdf.json").read_text(encoding="utf-8"))
        pages = [(i + 1, p.extract_text() or "") for i, p in enumerate(PdfReader(path).pages)]
        if sum(len(t.strip()) for _, t in pages) < 80:
            raise ValueError(f"PDF 无有效文本层，不支持扫描件：{path.name}")
    else:
        raise ValueError(f"不支持的格式：{path.suffix}")
    return validate_metadata(meta, path.name), pages


def split_text(text: str, size: int, overlap: int):
    if size < 80 or not 0 <= overlap < size:
        raise ValueError("chunk_size >= 80 且 0 <= overlap < chunk_size")
    # 标题和自然段作为优先边界；长表格仍按字符窗口截断，偏移始终指向原文。
    sections = list(re.finditer(r"(?m)^#{1,6}\s+.+$", text))
    bounds = sorted({0, len(text), *(m.start() for m in sections)})
    for left, right in zip(bounds, bounds[1:]):
        pos = left
        while pos < right:
            end = min(pos + size, right)
            if end < right:
                candidates = [text.rfind(mark, pos + size // 2, end) for mark in ["\n", "。", "；"]]
                cut = max(candidates)
                if cut >= pos + size // 2:
                    end = cut + 1
            if text[pos:end].strip():
                heading = [m.group().lstrip("# ") for m in sections if m.start() <= pos]
                yield pos, end, heading[-1] if heading else "正文"
            if end == right:
                break
            pos = max(pos + 1, end - overlap)


def load_chunks(directory: Path, size=500, overlap=100) -> list[Chunk]:
    chunks, document_ids = [], set()
    paths = sorted(p for p in directory.rglob("*") if p.suffix.lower() in {".md", ".txt", ".pdf"})
    for path in paths:
        meta, pages = read_document(path)
        if meta["doc_id"] in document_ids:
            raise ValueError(f"重复 doc_id：{meta['doc_id']}")
        document_ids.add(meta["doc_id"])
        for page, text in pages:
            for start, end, section in split_text(text, size, overlap):
                content = text[start:end]
                chunk_id = digest(f"{meta['doc_id']}:{page}:{start}:{end}:{content}")[:24]
                chunks.append(
                    Chunk(
                        id=chunk_id,
                        text=content,
                        source_file=str(path.relative_to(directory)),
                        page=page,
                        section=section,
                        start=start,
                        end=end,
                        parent_text=text,
                        **{key: meta[key] for key in REQUIRED},
                    )
                )
    if not chunks:
        raise ValueError(f"语料为空：{directory}")
    return chunks
