"""限频下载巨潮公开年报，逐份事务入库，重跑跳过已完成公司年度。"""

import argparse
import json
import time

from invest_rag.core.config import ROOT
from invest_rag.data.archive import ReportArchive
from invest_rag.data.cninfo import CNInfoSource
from invest_rag.data.online import utc_now

# 跨行业样本，证券代码由巨潮主体接口再次核验。
ISSUERS = [
    ("贵州茅台", "600519"), ("比亚迪", "002594"), ("宁德时代", "300750"), ("美的集团", "000333"),
    ("格力电器", "000651"), ("海尔智家", "600690"), ("五粮液", "000858"), ("泸州老窖", "000568"),
    ("山西汾酒", "600809"), ("海天味业", "603288"), ("伊利股份", "600887"), ("双汇发展", "000895"),
    ("三一重工", "600031"), ("中联重科", "000157"), ("徐工机械", "000425"), ("潍柴动力", "000338"),
    ("万华化学", "600309"), ("紫金矿业", "601899"), ("洛阳钼业", "603993"), ("宝钢股份", "600019"),
    ("中国神华", "601088"), ("陕西煤业", "601225"), ("中国石化", "600028"), ("中国石油", "601857"),
    ("长江电力", "600900"), ("国电南瑞", "600406"), ("隆基绿能", "601012"), ("阳光电源", "300274"),
    ("立讯精密", "002475"), ("歌尔股份", "002241"), ("京东方A", "000725"), ("TCL科技", "000100"),
    ("中兴通讯", "000063"), ("海康威视", "002415"), ("科大讯飞", "002230"), ("金山办公", "688111"),
    ("恒瑞医药", "600276"), ("迈瑞医疗", "300760"), ("云南白药", "000538"), ("片仔癀", "600436"),
    ("顺丰控股", "002352"), ("中远海控", "601919"), ("中国中免", "601888"), ("福耀玻璃", "600660"),
    ("长城汽车", "601633"), ("上汽集团", "600104"), ("中国建筑", "601668"), ("中国中车", "601766"),
    ("招商银行", "600036"), ("中国平安", "601318"),
    ("中国联通", "600050"), ("中国电信", "601728"), ("中国移动", "600941"),
    ("中国海油", "600938"), ("中国铝业", "601600"), ("江西铜业", "600362"),
    ("山东黄金", "600547"), ("中金黄金", "600489"), ("天齐锂业", "002466"),
    ("赣锋锂业", "002460"), ("华友钴业", "603799"), ("亿纬锂能", "300014"),
    ("天合光能", "688599"), ("晶澳科技", "002459"), ("通威股份", "600438"),
    ("晶科能源", "688223"), ("福斯特", "603806"), ("德业股份", "605117"),
    ("东方电缆", "603606"), ("特变电工", "600089"), ("正泰电器", "601877"),
    ("公牛集团", "603195"), ("苏泊尔", "002032"), ("老板电器", "002508"),
    ("石头科技", "688169"), ("科沃斯", "603486"), ("安克创新", "300866"),
    ("小熊电器", "002959"), ("珀莱雅", "603605"), ("贝泰妮", "300957"),
    ("华熙生物", "688363"), ("爱美客", "300896"), ("上海家化", "600315"),
    ("安井食品", "603345"), ("洽洽食品", "002557"), ("桃李面包", "603866"),
    ("千禾味业", "603027"), ("中炬高新", "600872"), ("今世缘", "603369"),
    ("古井贡酒", "000596"), ("洋河股份", "002304"), ("迎驾贡酒", "603198"),
    ("重庆啤酒", "600132"), ("青岛啤酒", "600600"), ("燕京啤酒", "000729"),
    ("华润三九", "000999"), ("同仁堂", "600085"), ("东阿阿胶", "000423"),
    ("华东医药", "000963"), ("丽珠集团", "000513"), ("华兰生物", "002007"),
    ("长春高新", "000661"), ("复星医药", "600196"), ("爱尔眼科", "300015"),
    ("通策医疗", "600763"), ("鱼跃医疗", "002223"), ("万泰生物", "603392"),
    ("中航光电", "002179"), ("汇川技术", "300124"), ("大族激光", "002008"),

]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", nargs="+", default=["2025", "2024"])
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    if not 1 <= args.limit <= 1000 or any(not year.isdigit() or len(year) != 4 for year in args.years):
        parser.error("数量须为1至1000，年度为四位数字")
    archive = ReportArchive(ROOT / "data/report_archive/archive.sqlite")
    archive.initialize()
    source = CNInfoSource(ROOT / "data/report_archive/downloads")
    progress = ROOT / "data/report_archive/progress.json"
    events = json.loads(progress.read_text(encoding="utf-8")).get("attempts", []) if progress.exists() else []
    try:
        for company, code in ISSUERS:
            for year in args.years:
                if len(archive.catalog()["documents"]) >= args.limit:
                    return
                if archive.contains(company, year):
                    continue
                event = {"company": company, "period": year, "at": utc_now()}
                for attempt in range(3):
                    try:
                        documents = source.reports(company, year, search_query=f"{code} {year} 年度报告")
                        if documents:
                            # 优先采用提供方按时间倒序返回的最新版本。
                            archive.ingest(documents[0])
                            event.update(status="indexed", pages=len(documents[0]["pages"]),
                                         source_url=documents[0]["source_url"])
                        else:
                            event["status"] = "not_found_or_quarantined"
                        break
                    except Exception as exc:
                        event.update(status="failed", error=type(exc).__name__, detail=str(exc)[:200])
                        if isinstance(exc, ValueError):
                            break
                        if attempt < 2:
                            time.sleep(3 * (attempt + 1))
                events.append(event)
                temporary = progress.with_suffix(".tmp")
                temporary.write_text(json.dumps({"updated_at": utc_now(), "catalog": archive.catalog(),
                                                "attempts": events}, ensure_ascii=False, indent=2), encoding="utf-8")
                temporary.replace(progress)
                print(json.dumps(event, ensure_ascii=False), flush=True)
    finally:
        source.client.close()
        archive.export_manifest(ROOT / "data/report_archive/manifest.json")


if __name__ == "__main__":
    main()
