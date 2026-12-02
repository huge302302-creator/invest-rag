param(
    [ValidateSet('layered', 'redis')][string]$MemoryBackend = 'redis',
    [ValidateSet('strict', 'multi', 'crag')][string]$AgentMode = 'crag',
    [switch]$Mcp,
    [int]$Port = 8765
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:RAG_MEMORY_BACKEND = $MemoryBackend
$env:RAG_ENABLE_AGENT_LOOP = 'true'
$env:RAG_ENABLE_LLM = 'true'
$env:RAG_AGENT_MODE = $AgentMode
if ($Mcp) {
    & "$PSScriptRoot\.venv\Scripts\python.exe" -m invest_rag.interfaces.mcp_server
} else {
    & "$PSScriptRoot\.venv\Scripts\python.exe" -m uvicorn invest_rag.interfaces.api:app --host 127.0.0.1 --port $Port
}
exit $LASTEXITCODE
