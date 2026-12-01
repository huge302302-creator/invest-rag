"""文档清单：必填元数据字段、校验与内容指纹。"""

import hashlib
import re
from datetime import datetime

REQUIRED = ("doc_id", "title", "company", "period", "doc_type", "source_url")


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def validate_metadata(meta, name):
    if not isinstance(meta, dict) or any(not str(meta.get(k, "")).strip() for k in REQUIRED):
        raise ValueError(f"元数据字段不完整：{name}，必填 {REQUIRED}")
    for key in REQUIRED:
        meta[key] = str(meta[key])
    if not re.match(r"^https?://", meta["source_url"]):
        raise ValueError("source_url 必须是 HTTP(S) 原始来源")
    if meta.get("source_type", "report") not in {"report", "web", "quote"}:
        raise ValueError("source_type必须为report、web或quote")
    if meta.get("fetched_at") is not None:
        if datetime.fromisoformat(meta["fetched_at"]).tzinfo is None:
            raise ValueError("fetched_at必须包含时区")
    return meta
