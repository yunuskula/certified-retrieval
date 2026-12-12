# Local release checks on a full checkout. No scheduled or network operations.
param([string]$Python = ".\.venv\Scripts\python.exe")
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true
Push-Location $PSScriptRoot
try {
    Write-Output "windows-cpu / verify"
    & $Python -c "from retrieval.bench import environment; environment()"
    & $Python -m retrieval verify
    Write-Output "windows-cpu / replay"
    $options = @()
    if ($env:RETRIEVAL_PORTABLE -eq "1") { $options += "--portable" }
    & $Python -m retrieval.report evidence/raw --audit --check evidence/RESULTS.md @options
    & $Python -m retrieval.charts --check
    Write-Output "windows-cpu / provenance"
    $revision = (Get-Content -Raw evidence/raw/plan.json | ConvertFrom-Json).revision
    git merge-base --is-ancestor $revision HEAD
    git diff --exit-code $revision HEAD -- .python-version requirements.lock fixtures retrieval/engine.py retrieval/bench.py retrieval/data.py retrieval/reference.py retrieval/__main__.py
    git fsck --strict
    if (git status --porcelain) { throw "Expected a clean checkout" }
} finally {
    Pop-Location
}
