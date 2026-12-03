"""显式元数据、结构分块及可核验的原文字符偏移。PDF 不做 OCR。"""

import json
import re
from pathlib import Path

import yaml
from langchain_core.documents import Document
from langchain_text_splitters import TextSplitter

from invest_rag.core.models import Chunk
from invest_rag.data.manifest import REQUIRED, digest, validate_metadata

from .loaders import load_pdf_pages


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
        pages = load_pdf_pages(path)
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


class SourceTextSplitter(TextSplitter):
    """使用已验证的标题与自然边界规则，显式携带偏移而非事后查找。"""

    def split_text(self, text):
        return [text[start:end] for start, end, _ in split_text(text, self._chunk_size, self._chunk_overlap)]

    def split_documents(self, documents):
        result = []
        for document in documents:
            for start, end, section in split_text(document.page_content, self._chunk_size, self._chunk_overlap):
                result.append(Document(
                    page_content=document.page_content[start:end],
                    metadata={**document.metadata, "start": start, "end": end, "section": section},
                ))
        return result


def load_chunks(directory: Path, size=500, overlap=100) -> list[Chunk]:
    chunks = []
    document_paths: dict[str, Path] = {}
    splitter = SourceTextSplitter(chunk_size=size, chunk_overlap=overlap, strip_whitespace=False)
    paths = sorted(p for p in directory.rglob("*") if p.suffix.lower() in {".md", ".txt", ".pdf"})
    for path in paths:
        meta, pages = read_document(path)
        doc_id = meta["doc_id"]
        previous = document_paths.get(doc_id)
        if previous is not None:
            # 旧版导入器曾允许完全相同的文本同时以 .md 和 .txt 落盘。
            if (re.fullmatch(r"user_[0-9a-f]{20}", doc_id) and previous.stem == path.stem == doc_id
                    and {previous.suffix.lower(), path.suffix.lower()} == {".md", ".txt"}
                    and read_document(previous) == (meta, pages)):
                continue
            raise ValueError(f"重复 doc_id：{doc_id}")
        document_paths[doc_id] = path
        for page, text in pages:
            for document in splitter.split_documents([Document(page_content=text)]):
                start, end, section = (document.metadata[k] for k in ("start", "end", "section"))
                content = document.page_content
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
                        **{key: meta[key] for key in ["source_type", "fetched_at"] if key in meta},
                    )
                )
    if not chunks:
        raise ValueError(f"语料为空：{directory}")
    return chunks
