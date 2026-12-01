"""固定CFQA公开测试集及抽样规则，准备独立全文年报评测索引。"""

import hashlib
import json
import re
import sys
from collections import defaultdict
from dataclasses import replace

import httpx
from pypdf import PdfReader

from invest_rag.core.config import ROOT, Settings
from invest_rag.data.ingest import ingest_file
from invest_rag.indexing.embeddings import BGEEncoder
from invest_rag.indexing.store import IndexStore

COMMIT = "61c9ec3c4335d0411a1735cd228af8b3ead114fc"
REPOSITORY = "https://github.com/ygan/CFQA"
EXTERNAL = ROOT / "data/external/cfqa"
BENCHMARK = ROOT / "data/benchmarks/cfqa"
SEED = "invest-rag-cfqa-v1"
SOURCES = {
    "LICENSE": ("LICENSE", "4e5a9270cfd7beef665b99c124262a0322e904bc7a9a0026a3ed61e9dfdd7f85"),
    "README.md": ("README.md", "3b0be1cbacfe0f4d2d085de579c16a15f4eb566cd0c806a3caaa0e009a3f417f"),
    "split_by_company_test.json": ("dataset/split_by_company/split_by_company_test.json", "e4c08332a1f6aada430ac94fe62106fd557c3d80cd68c495118412bb7704bc7d"),
    "split_by_year_test.json": ("dataset/split_by_year/split_by_year_test.json", "9e14d2659a155d3f0f27cac1687c36fb8bcb5b3040ad054547bc3ccf0c320085"),
}
REPORT_URL = "https://static.cninfo.com.cn/finalpage/2023-04-26/1216595423.PDF"
REPORT_SHA256 = "b23d6decaa7ea3007ce920927c3bbc0c07246f2832abe49e221a715b97cc03c9"


def fetch(path, url, digest):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        response = httpx.get(url, timeout=60, follow_redirects=True)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != digest:
            raise ValueError(f"下载摘要不一致：{path.name}")
        path.write_bytes(response.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"本地来源摘要不一致：{path.name}")


def sample(rows):
    """仅按来源元数据和固定ID哈希抽样，不读取系统输出。"""
    groups = defaultdict(list)
    eligible = [r for r in rows if r.get("答案出自") and re.findall(r"20\d{2}", r["问题"]) == ["2022"]]
    for row in eligible:
        groups[(row["股票代码"], row["公司"])].append(row)
    company = min(groups, key=lambda k: (-len(groups[k]), k))
    if company != ("603288", "海天味业"):
        raise ValueError("冻结来源的公司选择发生变化")

    def order(row):
        return hashlib.sha256(f"{SEED}:{row['id']}".encode()).hexdigest()

    positive = sorted(groups[company], key=order)[:15]
    negative, seen = [], set()
    for row in sorted(eligible, key=order):
        code = row["股票代码"]
        if code != company[0] and code not in seen:
            negative.append(row)
            seen.add(code)
        if len(negative) == 15:
            break
    if len(positive) != 15 or len(negative) != 15:
        raise ValueError("无法构造冻结的15可答/15缺报告用例")
    cases = []
    for answerable, selected in [(True, positive), (False, negative)]:
        for row in selected:
            cases.append({
                "id": f"CFQA-{row['id']}", "question": row["问题"], "answerable": answerable,
                "filters": {"company": row["公司"], "period": "2022"},
                "reference_answer": row["答案"], "gold_page_groups": row["答案出自"],
                "label_reason": "report_available_with_upstream_gold_pages" if answerable else "report_withheld",
                "upstream_id": row["id"], "stock_code": row["股票代码"],
            })
    return sorted(cases, key=lambda r: order({"id": r["upstream_id"]}))


def main():
    for filename, (path, digest) in SOURCES.items():
        fetch(EXTERNAL / filename, f"https://raw.githubusercontent.com/ygan/CFQA/{COMMIT}/{path}", digest)
    rows = json.loads((EXTERNAL / "split_by_year_test.json").read_text(encoding="utf-8"))
    cases = sample(rows)
    serialized = "\n".join(json.dumps(r, ensure_ascii=False) for r in cases) + "\n"
    BENCHMARK.mkdir(parents=True, exist_ok=True)
    dataset = BENCHMARK / "questions.jsonl"
    if dataset.exists() and dataset.read_text(encoding="utf-8") != serialized:
        raise ValueError("冻结题集已被修改，请使用新版本")
    dataset.write_text(serialized, encoding="utf-8", newline="\n")
    pdf = ROOT / "data/raw/cfqa_haitian_2022.pdf"
    fetch(pdf, REPORT_URL, REPORT_SHA256)
    reader = PdfReader(pdf)
    if len(reader.pages) != 191 or "2022" not in reader.pages[0].extract_text():
        raise ValueError("年报版本与冻结元数据不符")
    if any(not 1 <= page <= 191 for row in cases if row["answerable"] for group in row["gold_page_groups"] for page in group):
        raise ValueError("参考证据页码超出对应PDF")
    corpus = BENCHMARK / "corpus"
    if not corpus.exists():
        ingest_file(pdf, corpus, "海天味业", "2022", "年报", REPORT_URL, "海天味业2022年年度报告全文")
    settings = replace(Settings(), corpus_dir=corpus, index_dir=BENCHMARK / "index")
    encoder = BGEEncoder(settings.model, settings.cache_dir)
    store = IndexStore.build(settings, encoder)
    local_questions = {json.loads(line)["question"] for line in (ROOT / "data/eval/retrieval.jsonl").read_text(encoding="utf-8").splitlines()}
    overlap = sorted(local_questions & {r["question"] for r in cases})
    if overlap:
        raise ValueError("抽样题与本地开发题重叠")
    manifest = {
        "dataset_kind": "public_external_holdout", "repository": REPOSITORY, "commit": COMMIT,
        "license": "MIT", "source_split": "dataset/split_by_year/split_by_year_test.json",
        "source_records": len(rows), "questions": 30, "positive": 15, "negative": 15,
        "selection_seed": SEED,
        "selection_rule": "2022单年度且有gold页码；按可用题数降序及股票代码选公司；固定ID哈希选15题；其余公司按相同哈希各选1题共15题并扣留其报告",
        "question_policy": "上游问题与参考答案逐字保留，公司和年份使用上游元数据作为显式过滤",
        "independence": "公开外部测试题，抽样者已查看样例；不宣称人工密封盲测，不按模型结果选题或回调阈值",
        "answerability": "相对于本评测索引；15题参考页对应已入库报告，15题公司报告被扣留",
        "limitations": "正例仅海天味业2022年报；负例均缺报告，未覆盖同报告内细粒度缺证；上游答案需人工核验",
        "corpus_dir": corpus.relative_to(ROOT).as_posix(), "index_dir": settings.index_dir.relative_to(ROOT).as_posix(),
        "corpus_fingerprint": store.manifest["corpus_fingerprint"],
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "local_development_overlap": overlap,
        "report": {"company": "海天味业", "period": "2022", "stock_code": "603288", "pages": 191,
                   "url": REPORT_URL, "sha256": REPORT_SHA256},
        "source_files": {name: {"path": path, "sha256": digest} for name, (path, digest) in SOURCES.items()},
    }
    (BENCHMARK / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"dataset": str(dataset), "chunks": len(store.chunks), "manifest": manifest}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
