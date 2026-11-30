"""从三份固定报告提取 30 个页级摘录，明确区别于 30 份独立报告。"""

import hashlib
import json
from pathlib import Path
import re
import sys

from pypdf import PdfReader
import yaml

ROOT = Path(__file__).resolve().parents[1]
SELECTION = {
    "moutai_2024": {
        2: "重要提示与利润分配预案",
        5: "主要会计数据与财务指标",
        6: "分季度财务数据",
        8: "经营情况与科目变动",
        9: "分产品地区渠道毛利率",
        10: "成本及主要客户供应商",
        11: "研发投入与研发人员",
        12: "现金流变动原因",
        14: "基酒产能与库存",
        16: "销售渠道经销商与线上销售",
    },
    "moutai_2023": {
        2: "重要提示与利润分配预案",
        5: "主要会计数据与财务指标",
        6: "分季度财务数据",
        8: "经营情况与科目变动",
        9: "分产品地区渠道毛利率",
        10: "产销成本分析",
        11: "主要客户与研发投入",
        12: "研发人员与现金流",
        15: "在建产能与库存",
        17: "线上销售与主营业务构成",
    },
    "byd_2024": {
        3: "董事长致辞业务研发与技术",
        5: "重要提示与利润分配预案",
        11: "主要会计数据与财务指标",
        15: "新能源市场与核心技术",
        20: "仰望品牌与新能源商用车",
        21: "海外市场与全球布局",
        23: "汽车产销数据",
        25: "分产品地区营业收入与毛利率",
        34: "研发投入与现金流",
        39: "外汇衍生品套期保值",
    },
}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sources = json.loads((ROOT / "data/sources.json").read_text(encoding="utf-8"))
    directory = ROOT / "data/corpus"
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for source in sources:
        pdf = ROOT / "data/raw" / (source["id"] + ".pdf")
        if hashlib.sha256(pdf.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"来源文件哈希不匹配：{pdf.name}")
        reader = PdfReader(pdf)
        for page, topic in SELECTION[source["id"]].items():
            doc_id = f"{source['id']}_p{page:03d}"
            meta = dict(
                doc_id=doc_id,
                title=f"{source['company']}{source['period']}年报 · {topic}",
                company=source["company"],
                period=source["period"],
                doc_type="年报",
                source_url=source["url"],
                page=page,
                source_report=pdf.name,
                published=source["published"],
                extraction="pypdf；页级原文摘录，未改写财务数字",
            )
            text = reader.pages[page - 1].extract_text() or ""
            # 仅去除重复页眉/页码和多余空白，不改写数字、单位或勾选符号。
            lines = text.splitlines()
            lines = [
                line.rstrip()
                for i, line in enumerate(lines)
                if not (i < 2 and ("年度报告" in line or re.match(r"^\s*\d+(?:\s*/\s*\d+)?\s*$", line)))
            ]
            text = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", "\n".join(lines)).strip()
            body = f"# {topic}\n\n{text}\n"
            path = directory / (doc_id + ".md")
            path.write_text(
                "---\n" + yaml.safe_dump(meta, allow_unicode=True, sort_keys=False) + "---\n" + body,
                encoding="utf-8",
            )
            records.append(dict(doc_id=doc_id, source_report=pdf.name, page=page, characters=len(text)))
    (ROOT / "data/corpus_manifest.json").write_text(
        json.dumps(
            {"original_reports": len(sources), "page_excerpts": len(records), "records": records},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"原始 PDF：{len(sources)}；页级 Markdown 摘录：{len(records)}")


if __name__ == "__main__":
    main()
