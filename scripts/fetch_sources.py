"""只下载固定的原始公开报告，不抓取新闻或实时行情。"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    dict(
        id="moutai_2024",
        company="贵州茅台",
        period="2024",
        published="2025-04-03",
        url="https://static.cninfo.com.cn/finalpage/2025-04-03/1222993920.PDF",
    ),
    dict(
        id="byd_2024",
        company="比亚迪",
        period="2024",
        published="2025-03-25",
        url="https://static.cninfo.com.cn/finalpage/2025-03-25/1222881496.PDF",
    ),
    dict(
        id="moutai_2023",
        company="贵州茅台",
        period="2023",
        published="2024-04-03",
        url="https://static.cninfo.com.cn/finalpage/2024-04-03/1219506510.PDF",
    ),
]


def fetch(source):
    directory = ROOT / "data/raw"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (source["id"] + ".pdf")
    if not path.exists():
        with httpx.Client(timeout=120, follow_redirects=True) as client:
            response = client.get(source["url"])
            response.raise_for_status()
            if not response.content.startswith(b"%PDF"):
                raise ValueError(f"下载内容不是 PDF：{source['id']}")
            path.write_bytes(response.content)
    source = dict(source, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(source["id"], path.stat().st_size, flush=True)
    return source


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        sources = list(pool.map(fetch, SOURCES))
    (ROOT / "data/sources.json").write_text(
        json.dumps(sources, ensure_ascii=False, indent=2), encoding="utf-8"
    )
