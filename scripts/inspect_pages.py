import json
from pathlib import Path

from pypdf import PdfReader

root = Path(__file__).resolve().parents[1]
for file in (root / "data/raw").glob("*.pdf"):
    output = root / "tmp" / (file.stem + ".pages.json")
    output.parent.mkdir(exist_ok=True)
    if output.exists():
        pages = json.loads(output.read_text(encoding="utf-8"))
    else:
        pages = [p.extract_text() or "" for p in PdfReader(file).pages[:65]]
        output.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    print("\n", file.stem)
    for i, page in enumerate(pages[:46], 1):
        lines = [line.strip() for line in page.splitlines() if line.strip()]
        print(i, " | ".join(lines[2:6])[:140])
