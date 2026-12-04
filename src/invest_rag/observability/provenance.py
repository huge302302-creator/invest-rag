"""记录工作区源码与索引版本，不采集 .env 或模型密钥。"""

import hashlib
import subprocess

from invest_rag.core.config import ROOT


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot():
    paths = [*sorted((ROOT / "src").rglob("*.py")), *sorted((ROOT / "scripts").glob("*.py")),
             *sorted((ROOT / "tests").glob("*.py")), ROOT / "pyproject.toml", ROOT / "uv.lock"]
    files = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    current = ROOT / "data/index/CURRENT"
    index = current.read_text(encoding="utf-8").strip() if current.exists() else None
    manifest = ROOT / "data/index" / (index or "missing") / "manifest.json"
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        head = None
    return {"source_sha256": hashlib.sha256(str(sorted(files.items())).encode()).hexdigest(), "files": files,
            "git_head": head,
            "index_generation": index, "index_manifest_sha256": digest(manifest) if manifest.exists() else None}
