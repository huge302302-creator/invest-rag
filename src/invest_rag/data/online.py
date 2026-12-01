"""限域、robots与限频的公开来源客户端，不跟随未经检查的跳转。"""

import hashlib
import time
from datetime import datetime, timezone
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import httpx

ALLOWED_HOSTS = frozenset({"www.cninfo.com.cn", "static.cninfo.com.cn"})
USER_AGENT = "InvestRAG/0.2 (academic public disclosure retrieval)"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def validate_url(url, allowed_hosts=ALLOWED_HOSTS):
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.hostname not in allowed_hosts
            or parsed.username or parsed.password or parsed.port not in {None, 443}):
        raise ValueError("来源URL不在HTTPS官方域名白名单内")
    return f"https://{parsed.hostname}"


class PublicSourceClient:
    def __init__(self, client=None, interval=1.0, clock=time.monotonic, sleep=time.sleep, allowed_hosts=ALLOWED_HOSTS):
        self.allowed_hosts = frozenset(allowed_hosts)
        self.client = client or httpx.Client(timeout=httpx.Timeout(20, connect=8), follow_redirects=False,
                                            headers={"User-Agent": USER_AGENT})
        self.interval = max(1.0, interval)
        self.clock, self.sleep = clock, sleep
        self.last_request = {}
        self.robots = {}
        self.events = []

    def close(self):
        self.client.close()

    def _read(self, url, limit, interval, method="GET", data=None):
        origin = validate_url(url, self.allowed_hosts)
        if origin in self.last_request:
            delay = interval - (self.clock() - self.last_request[origin])
            if delay > 0:
                self.sleep(delay)
        self.last_request[origin] = self.clock()
        with self.client.stream(method, url, data=data) as response:
            content = bytearray()
            for part in response.iter_bytes():
                content.extend(part)
                if len(content) > limit:
                    raise ValueError("外部内容超过大小上限")
            # iter_bytes已解压，重建响应时移除编码头，避免httpx再次解压。
            headers = {k: v for k, v in response.headers.items() if k.lower() not in {"content-encoding", "content-length"}}
            result = httpx.Response(response.status_code, headers=headers,
                                    content=bytes(content), request=response.request)
        self.events.append({"url": url, "method": method, "fetched_at": utc_now(), "status": result.status_code,
                            "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()})
        return result

    def _policy(self, origin):
        if origin not in self.robots:
            url = origin + "/robots.txt"
            response = self._read(url, 512_000, self.interval)
            parser = RobotFileParser(url)
            if response.status_code in {404, 410}:
                parser.parse(["User-agent: *", "Disallow:"])
            elif response.status_code == 200:
                parser.parse(response.text.splitlines())
            else:
                raise ValueError(f"无法确认robots访问规则，停止访问：HTTP {response.status_code}")
            self.robots[origin] = parser
        return self.robots[origin]

    def get(self, url, limit=20 * 1024 * 1024):
        return self.request(url, limit=limit)

    def post(self, url, data, limit=2_000_000):
        return self.request(url, limit=limit, method="POST", data=data)

    def request(self, url, limit, method="GET", data=None):
        for _ in range(4):
            origin = validate_url(url, self.allowed_hosts)
            policy = self._policy(origin)
            if not policy.can_fetch(USER_AGENT, url):
                raise ValueError("robots禁止访问该路径")
            delay = policy.crawl_delay(USER_AGENT) or policy.crawl_delay("*") or 0
            rate = policy.request_rate(USER_AGENT) or policy.request_rate("*")
            spacing = rate.seconds / rate.requests if rate and rate.requests else 0
            response = self._read(url, limit, max(self.interval, delay, spacing), method=method, data=data)
            if response.status_code in {301, 302, 303, 307, 308}:
                url = urljoin(url, response.headers["location"])
                if response.status_code in {301, 302, 303}:
                    method, data = "GET", None
                continue
            response.raise_for_status()
            return response
        raise ValueError("来源跳转次数超限")
