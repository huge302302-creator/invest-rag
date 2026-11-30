$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
$taskPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $taskPython)) {
    uv sync --extra dev --index-url https://pypi.tuna.tsinghua.edu.cn/simple
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
}
if (-not (Test-Path -LiteralPath 'data\index\CURRENT')) {
    & $taskPython -m invest_rag.interfaces.cli build
    if ($LASTEXITCODE -ne 0) { throw 'Index build failed.' }
}
Write-Host 'Open http://127.0.0.1:8765 in your browser. Press Ctrl+C to stop.'
& $taskPython -m invest_rag.interfaces.cli serve --port 8765
exit $LASTEXITCODE
