"""腾讯财经行情字段快照，先核验证券主体，保留提供方时刻与原始响应摘要。"""

import hashlib
import re
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import httpx

from invest_rag.core.models import Chunk, Hit
from invest_rag.data.online import USER_AGENT, PublicSourceClient, utc_now
from invest_rag.guardrails.injection import scan_document


class QuoteSource:
    def __init__(self, issuer_source, client=None):
        self.issuer_source = issuer_source
        self.client = client or PublicSourceClient(
            httpx.Client(timeout=8, trust_env=False, follow_redirects=False, headers={"User-Agent": USER_AGENT}),
            allowed_hosts={"qt.gtimg.cn"})

    def close(self):
        self.client.close()

    def fetch(self, company, code):
        self.issuer_source.resolve_stock(code, company)
        symbol = ("sh" if code.startswith("6") else "sz") + code
        url = "https://qt.gtimg.cn/q=" + symbol
        response = self.client.get(url, limit=100_000)
        try:
            body = response.content.decode("utf-8")
        except UnicodeDecodeError:
            body = response.content.decode("gb18030")
        match = re.fullmatch(r'\s*v_' + symbol + r'="([^"\r\n]+)";\s*', body)
        if not match or scan_document(body):
            raise ValueError("行情响应格式无效或存在注入")
        fields = match[1].split("~")
        if len(fields) < 31 or fields[2] != code or re.sub(r"\s+", "", fields[1]) != re.sub(r"\s+", "", company):
            raise ValueError("行情响应的主体不匹配")
        price = Decimal(fields[3])
        if not price.is_finite() or not 0 < price < 1_000_000:
            raise ValueError("行情价格无效")
        provider_time = datetime.strptime(fields[30], "%Y%m%d%H%M%S").replace(tzinfo=timezone(timedelta(hours=8)))
        age = (datetime.now(timezone.utc) - provider_time).total_seconds()
        if age < -300 or age > 4 * 86400:
            raise ValueError("行情快照已过期或时刻异常")
        fetched = utc_now()
        text = f"{company}（{code}）行情快照，非报告。提供方行情时间：{provider_time.isoformat()}。股价/价格：{price}元。"
        fingerprint = hashlib.sha256(body.encode()).hexdigest()
        chunk = Chunk("quote_" + fingerprint[:20], "quote_" + code, company + "行情快照（非报告）", text,
                      company, str(provider_time.year), "行情快照（非报告）", url, "provider_snapshot",
                      section="行情字段", end=len(text), parent_text=text, source_type="quote", fetched_at=fetched)
        # 行情经过结构和主体校验，不伪装成向量相似度分数。
        return Hit(chunk, 0, 0, 0, 0), {"source_url": url, "fetched_at": fetched,
            "provider_time": provider_time.isoformat(), "raw_sha256": fingerprint, "raw_response": body,
            "price": str(price), "code": code, "company": company, "source_type": "quote"}
