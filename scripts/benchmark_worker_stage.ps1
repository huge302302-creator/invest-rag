param([ValidateSet(2,4,8)][int]$Workers = 2, [switch]$SkipBench)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
$listener = Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue
if ($listener) {
    $server = Get-CimInstance Win32_Process -Filter "ProcessId=$($listener.OwningProcess)"
    if ($server.CommandLine -notmatch 'uvicorn invest_rag.interfaces.api:app.*--port 8765') { throw 'Unexpected listener' }
    foreach ($child in (Get-CimInstance Win32_Process -Filter "ParentProcessId=$($server.ProcessId)")) {
        if ($child.CommandLine -match 'multiprocessing.spawn') { Stop-Process -Id $child.ProcessId }
    }
    Stop-Process -Id $server.ProcessId
}
$env:RAG_AGENT_WORKERS = "$Workers"
$env:RAG_AGENT_MIN_FREE_MB = '2048'
$taskPython = Join-Path $taskRoot '.venv/Scripts/python.exe'
$taskProcess = Start-Process -FilePath $taskPython -ArgumentList '-m','uvicorn','invest_rag.interfaces.api:app','--host','127.0.0.1','--port','8765','--no-access-log' -WorkingDirectory $taskRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $taskRoot "tmp/worker-$Workers.stdout.log") -RedirectStandardError (Join-Path $taskRoot "tmp/worker-$Workers.stderr.log") -PassThru
Write-Output "Starting $Workers workers, launcher $($taskProcess.Id)"
$deadline = (Get-Date).AddSeconds(600)
$ready = $false
while ((Get-Date) -lt $deadline) {
    if ($taskProcess.HasExited) { throw "Startup exited; see tmp/worker-$Workers.stderr.log" }
    try {
        $health = Invoke-RestMethod -Uri 'http://127.0.0.1:8765/api/health' -TimeoutSec 2
        if ($health.backend.agent.workers -eq $Workers) { $ready = $true; break }
    } catch {}
    Start-Sleep -Seconds 2
}
if (-not $ready) { throw 'Startup deadline exceeded' }
$owner = (Get-NetTCPConnection -LocalPort 8765 -State Listen).OwningProcess
$processes = Get-CimInstance Win32_Process -Filter "Name='python.exe'"
$ids = @($owner) + @($processes | Where-Object { $_.ParentProcessId -eq $owner } | Select-Object -ExpandProperty ProcessId)
$memory = [ordered]@{
    workers = $Workers
    free_physical_mb = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
    processes = @($processes | Where-Object { $_.ProcessId -in $ids } | ForEach-Object {
        $native = Get-Process -Id $_.ProcessId
        [ordered]@{ pid=$_.ProcessId; rss_mb=[math]::Round($native.WorkingSet64/1MB); private_mb=[math]::Round($native.PrivateMemorySize64/1MB) }
    })
}
$memory | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath "reports/worker-$Workers-memory.json" -Encoding utf8
$memory | ConvertTo-Json -Depth 5 | Write-Output
if (-not $SkipBench) {
    $levels = if ($Workers -eq 8) { @(8) } else { @($Workers,8) }
    & $taskPython -X utf8 scripts/benchmark_llm_concurrency.py --concurrency @levels --requests 32 --output "reports/llm-workers-$Workers.json"
    if ($LASTEXITCODE -ne 0) { throw 'LLM benchmark failed' }
}
