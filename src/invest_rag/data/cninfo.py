"""巨潮官网公告标题搜索与全文获取，保留可回放快照及抓取时间。"""

import hashlib
import html
import json
import re
from pathlib import Path
from urllib.parse import urlencode

from invest_rag.data.loaders import load_pdf_pages
from invest_rag.data.online import PublicSourceClient, utc_now, validate_url
from invest_rag.guardrails.injection import scan_document

SEARCH_URL = "https://www.cninfo.com.cn/new/fulltextSearch/full"


def clean_markup(text):
    return html.unescape(re.sub(r"<[^>]+>", "", text or ""))


def matches_annual_report(title, name, company, period):
    compact = re.sub(r"\s+", "", title)
    subject = re.escape(re.sub(r"\s+", "", company))
    pattern = (rf"(?:{subject}[：:])?(?:{subject})?{period}年年度报告"
               r"(?:[（(](?:修订版|修订稿|修订|更新版|更新后|更正版|更正后)[）)])?")
    return re.sub(r"\s+", "", name) == re.sub(r"\s+", "", company) and re.fullmatch(pattern, compact) is not None


class CNInfoSource:
    def __init__(self, cache_dir: Path, client=None, offline=False):
        self.cache_dir = cache_dir
        self.client = client or PublicSourceClient()
        self.offline = offline
        self.events: list[dict] = []

    def query(self, company, period, search_query):
        code = re.search(r"(?<!\d)\d{6}(?!\d)", search_query or "")
        if code:
            # 模型只提出检索词；证券代码必须经官方主体元数据核对。
            issuer = self.resolve_stock(code.group(), company)
            return self.client.post("https://www.cninfo.com.cn/new/hisAnnouncement/query", {
                "stock": code.group() + "," + issuer["orgId"], "tabName": "fulltext",
                "pageSize": "30", "pageNum": "1", "column": "sse" if code.group().startswith("6") else "szse",
                "category": "category_ndbg_szsh", "searchkey": f"{period}年年度报告",
                "seDate": f"{int(period) + 1}-01-01~{int(period) + 2}-12-31",
            })
        params = {"searchkey": search_query or f"{company}{period}年年度报告", "isfulltext": "false",
                  "sortName": "time", "sortType": "desc", "pageNum": 1, "pageSize": 10, "sdate": "", "edate": ""}
        return self.client.get(SEARCH_URL + "?" + urlencode(params), limit=2_000_000)

    def resolve_stock(self, code, company):
        if not re.fullmatch(r"[036]\d{5}", code):
            raise ValueError("只支持沪深A股证券代码")
        lookup = self.client.post("https://www.cninfo.com.cn/new/information/topSearch/query",
                                  {"keyWord": code, "maxNum": "10"}).json()
        matches = [item for item in lookup if item.get("code") == code
                   and re.sub(r"\s+", "", clean_markup(item.get("zwjc"))) == re.sub(r"\s+", "", company)]
        if len(matches) != 1 or not re.fullmatch(r"[A-Za-z0-9_]+", matches[0].get("orgId", "")):
            raise ValueError("官方证券代码与原问题主体不匹配")
        return matches[0]

    def reports(self, company, period, search_query=None):
        if not company or not re.fullmatch(r"20\d{2}", period):
            return []
        default_query = f"{company}{period}年年度报告"
        cache_key = f"{company}:{period}:annual-v1"
        if search_query is not None and search_query != default_query:
            cache_key += ":query:" + search_query
        key = hashlib.sha256(cache_key.encode()).hexdigest()[:24]
        directory = self.cache_dir / key
        snapshot = directory / "snapshot.json"
        if snapshot.exists():
            records = json.loads(snapshot.read_text(encoding="utf-8"))
            self.events.append({"snapshot": str(snapshot), "replayed": True})
        else:
            if self.offline:
                raise FileNotFoundError(f"未找到联网快照：{company} {period}")
            response = self.query(company, period, search_query)
            data = response.json()
            if not isinstance(data, dict) or "announcements" not in data:
                raise ValueError("公告搜索响应不符合预期结构")
            fetched_at, records = utc_now(), []
            for item in data.get("announcements") or []:
                title = clean_markup(item.get("announcementTitle"))
                name = clean_markup(item.get("secName"))
                # 只接受明确主体与年度，摘要、英文版、取消公告不作为完整年报。
                if not matches_annual_report(title, name, company, period):
                    continue
                findings = scan_document(title + "\n" + (item.get("announcementContent") or ""))
                if findings:
                    self.events.append({"quarantined": title, "findings": findings})
                    continue
                path = item.get("adjunctUrl", "")
                if not re.fullmatch(r"finalpage/\d{4}-\d{2}-\d{2}/\d+\.PDF", path, re.I):
                    continue
                url = "https://static.cninfo.com.cn/" + path
                validate_url(url)
                content = self.client.get(url).content
                if not content.startswith(b"%PDF"):
                    raise ValueError("公告附件不是PDF")
                directory.mkdir(parents=True, exist_ok=True)
                filename = path.rsplit("/", 1)[-1]
                (directory / filename).write_bytes(content)
                records.append({"title": title, "company": company, "period": period,
                                "source_url": url, "fetched_at": fetched_at,
                                "published_at": item.get("announcementTime"), "file": filename,
                                "sha256": hashlib.sha256(content).hexdigest(), "search_url": str(response.url)})
                if len(records) == 2:
                    break
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "search.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            snapshot.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
            (directory / "requests.json").write_text(json.dumps(self.client.events, ensure_ascii=False, indent=2), encoding="utf-8")
        documents = []
        for record in records:
            if not matches_annual_report(record["title"], record["company"], company, period):
                continue
            path = directory / record["file"]
            if path.parent.resolve() != directory.resolve() or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError("公告快照路径或文件校验失败")
            validate_url(record["source_url"])
            pages = load_pdf_pages(path)
            if len(pages) > 350:
                raise ValueError("公告页数超过350页上限")
            findings = scan_document(record["title"] + "\n" + "\n".join(text for _, text in pages))
            if findings:
                self.events.append({"source_url": record["source_url"], "quarantined": True, "findings": findings})
                continue
            if sum(len(text.strip()) for _, text in pages) < 80:
                raise ValueError("公告缺少有效文本层")
            documents.append({**record, "path": path, "pages": pages})
        return documents
