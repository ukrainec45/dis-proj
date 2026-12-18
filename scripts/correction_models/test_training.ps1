[CmdletBinding()]
param(
    [string]$Python
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $Python) {
    $Python = Join-Path $projectRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
        throw "Project Python was not found at $Python. Pass -Python with a Python executable that has the training dependencies and pytest installed."
    }
}
$pythonExecutable = Get-Command -Name $Python -CommandType Application | Select-Object -First 1

$tempRoot = Join-Path $projectRoot 'misc'
New-Item -ItemType Directory -Path $tempRoot -Force | Out-Null
$runId = [guid]::NewGuid().ToString('N')
$pytestTemp = Join-Path $tempRoot "pytest-correction-models-$runId"

Push-Location -LiteralPath $projectRoot
try {
    & $pythonExecutable.Source -B -m pytest -q -p no:cacheprovider --basetemp $pytestTemp scripts/correction_models/tests
    $exitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}
exit $exitCode
