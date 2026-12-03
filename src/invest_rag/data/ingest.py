"""显式导入，不覆盖已有材料；新增语料后由 build 切换新索引。"""

import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from .documents import read_document
from .manifest import digest, validate_metadata


def ingest_file(
    source: Path, directory: Path, company: str, period: str, doc_type: str, source_url: str, title=None,
    source_type="report", fetched_at=None,
):
    if source.suffix.lower() not in {".md", ".txt", ".pdf"}:
        raise ValueError("仅支持 Markdown、TXT 和带文本层的 PDF")
    if not source.is_file() or source.stat().st_size > 50 * 1024 * 1024:
        raise ValueError("文件不存在或大于 50 MB")
    if not re.fullmatch(r"20\d{2}(?:Q[1-4]|H[12])?", period):
        raise ValueError("报告期使用 2024、2024Q1 或 2024H1 格式")
    if not company.strip() or not re.match(r"^https?://", source_url):
        raise ValueError("必须提供公司名称和 HTTP(S) 原始来源链接")
    file_hash = digest(source.read_bytes().hex())
    doc_id = "user_" + digest(f"{file_hash}:{company}:{period}:{doc_type}:{source_url}")[:20]
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / doc_id
    filename = doc_id + source.suffix.lower()
    if destination.exists() or any((directory / (doc_id + ext)).exists() for ext in (".md", ".txt", ".pdf")):
        raise ValueError(f"相同文档及元数据已存在：{filename}")
    with TemporaryDirectory(dir=directory.parent) as scratch:
        staged = Path(scratch) / doc_id
        staged.mkdir()
        target = staged / filename
        metadata = dict(
            doc_id=doc_id,
            title=title or source.stem,
            company=company.strip(),
            period=period,
            doc_type=doc_type,
            source_url=source_url,
        )
        if source_type != "report" or fetched_at is not None:
            metadata.update(source_type=source_type, fetched_at=fetched_at)
        validate_metadata(metadata, source.name)
        if source.suffix.lower() == ".pdf":
            shutil.copyfile(source, target)
            sidecar = target.with_suffix(".pdf.json")
            sidecar.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            read_document(target)
        else:
            body = source.read_text(encoding="utf-8-sig")
            if body.startswith("---\n"):
                body = body.split("---\n", 2)[-1]
            target.write_text(
                "---\n" + yaml.safe_dump(metadata, allow_unicode=True, sort_keys=False) + "---\n" + body,
                encoding="utf-8",
            )
        try:
            staged.rename(destination)
        except OSError as exc:
            if destination.exists():
                raise ValueError(f"相同文档及元数据已存在：{filename}") from exc
            raise
    return destination / filename
