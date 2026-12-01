"""运行宿主机工程检查并保存真实退出码，由报告渲染器读取。"""

import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone

from invest_rag.core.config import ROOT


def main():
    commands = {
        "pytest": ["-m", "pytest", "-q"],
        "ruff": ["-m", "ruff", "check", "src", "scripts", "tests"],
        "mypy": ["-m", "mypy"],
    }
    rows = []
    for name, arguments in commands.items():
        result = subprocess.run([sys.executable, *arguments], cwd=ROOT, capture_output=True,
                                text=True, encoding="utf-8", errors="replace", check=False)
        output = result.stdout + result.stderr
        row = {"check": name, "command": [sys.executable, *arguments],
               "exit_code": result.returncode, "output": output.strip()}
        if name == "pytest":
            match = re.search(r"(\d+) passed", output)
            row["passed_tests"] = int(match[1]) if match else None
        rows.append(row)
        print(f"{name}: exit={result.returncode}", flush=True)
    report = {"created_at": datetime.now(timezone.utc).isoformat(),
              "status": "passed" if all(r["exit_code"] == 0 for r in rows) else "failed",
              "python": platform.python_version(), "platform": platform.platform(),
              "checks": rows}
    (ROOT / "reports/review.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
