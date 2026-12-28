<#
.SYNOPSIS
    Start the Streamlit app (diagnosis agent + quality agent) in one step.

.DESCRIPTION
    Finds the python.exe of the conda environment "agents" and runs
        python -m streamlit run app/Home.py
    from the project root, then the browser opens http://localhost:<Port>.

    Python lookup order:
      1. $env:IDAM_PYTHON (full path to python.exe), if set;
      2. the active conda environment, if it is named "agents" ($env:CONDA_PREFIX);
      3. <user>\.conda\envs\agents, <user>\miniconda3\envs\agents, <user>\anaconda3\envs\agents,
         and the same under %LOCALAPPDATA% and %ProgramData%;
      4. "conda env list --json", if conda is on PATH;
      5. fallback: conda run --no-capture-output -n agents python -m streamlit ...

    Before starting, the script reports (without stopping) what is missing: the LLM key (.env or
    environment variables; the key itself is never printed), the diagnosis models, the YOLO11n
    weights, the NEU split table and the process-document index. Pages degrade gracefully without
    them, see README.

    The app listens on localhost only (--server.address localhost), because the chat calls the LLM
    with the key from .env. Append "--server.address 0.0.0.0" to the arguments to allow other hosts.

    Messages are in English on purpose: Windows PowerShell 5.1 reads .ps1 files without a BOM in the
    system code page, so the script is kept ASCII-only.

.EXAMPLE
    pwsh -ExecutionPolicy Bypass -File scripts\start_app.ps1
.EXAMPLE
    pwsh -ExecutionPolicy Bypass -File scripts\start_app.ps1 -Port 8502 -Headless
.EXAMPLE
    pwsh -ExecutionPolicy Bypass -File scripts\start_app.ps1 -CheckOnly
.NOTES
    Prefer PowerShell 7 (pwsh). Windows PowerShell 5.1 ("powershell" instead of "pwsh") also works,
    and start_app.bat falls back to it when pwsh is not installed.
#>
param(
    [int]$Port = 8501,
    [switch]$Headless,    # do not open a browser (e.g. when the browser is opened by hand)
    [switch]$CheckOnly,   # only print the python found and the prerequisites, do not start
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$StreamlitArgs
)

$ErrorActionPreference = "Stop"
$EnvName = "agents"   # the project's conda environment (.kiro/steering/python-env.md)
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONUTF8 = "1"   # UTF-8 mode, so that Chinese output is not garbled (.kiro/steering/shell.md)

function Find-EnvPython([string]$Name) {
    if ($env:IDAM_PYTHON) {
        if (Test-Path $env:IDAM_PYTHON) { return $env:IDAM_PYTHON }
        Write-Warning "IDAM_PYTHON is set but does not exist: $env:IDAM_PYTHON"
    }
    if ($env:CONDA_PREFIX -and ((Split-Path -Leaf $env:CONDA_PREFIX) -eq $Name)) {
        $p = Join-Path $env:CONDA_PREFIX "python.exe"
        if (Test-Path $p) { return $p }
    }
    $bases = @(
        (Join-Path $env:USERPROFILE ".conda"),
        (Join-Path $env:USERPROFILE "miniconda3"),
        (Join-Path $env:USERPROFILE "anaconda3")
    )
    if ($env:LOCALAPPDATA) { $bases += (Join-Path $env:LOCALAPPDATA "miniconda3"), (Join-Path $env:LOCALAPPDATA "anaconda3") }
    if ($env:ProgramData) { $bases += (Join-Path $env:ProgramData "miniconda3"), (Join-Path $env:ProgramData "anaconda3") }
    foreach ($base in $bases) {
        $p = Join-Path $base "envs\$Name\python.exe"
        if (Test-Path $p) { return $p }
    }
    if (Get-Command conda -ErrorAction SilentlyContinue) {
        try {
            $envs = (conda env list --json | Out-String | ConvertFrom-Json).envs
            foreach ($e in $envs) {
                if ((Split-Path -Leaf $e) -eq $Name) {
                    $p = Join-Path $e "python.exe"
                    if (Test-Path $p) { return $p }
                }
            }
        } catch {
            Write-Warning "conda env list failed: $($_.Exception.GetType().Name)"
        }
    }
    return $null
}

function Get-BearingSplit {
    $config = Join-Path $Root "configs\bearing.toml"
    if (Test-Path $config) {
        foreach ($line in Get-Content $config) {
            if ($line -match '^\s*split\s*=\s*"([^"]+)"') { return $Matches[1] }
        }
    }
    return "within_bearing_time"
}

function Test-Prerequisites {
    $ok = $true
    $hasKey = $false
    if ($env:IDAM_LLM_API_KEY -or $env:DEEPSEEK_API_KEY) { $hasKey = $true }
    $dotenv = Join-Path $Root ".env"
    if ($env:IDAM_LLM_DOTENV) { $dotenv = $env:IDAM_LLM_DOTENV }   # same override as idam/llm.py
    if ((-not $hasKey) -and (Test-Path $dotenv)) {
        foreach ($line in Get-Content $dotenv) {
            if ($line -match '^\s*(IDAM_LLM_API_KEY|DEEPSEEK_API_KEY)\s*=\s*\S+') { $hasKey = $true }
        }
    }
    if ($hasKey) {
        Write-Host "[ok]   LLM key found (.env or environment variable)"
    } else {
        Write-Host "[miss] LLM key: copy .env.example to .env and fill in IDAM_LLM_API_KEY. Chat is disabled without it."
        $ok = $false
    }

    $split = Get-BearingSplit
    $checks = @(
        @("results\bearing\health_baselines_$split.csv", "diagnosis page: health baselines (python -m idam.bearing.fit_preprocessor)"),
        @("results\bearing\cls\$split\svm\model.joblib", "diagnosis page: SVM classifier (python -m idam.bearing.train_classifier)"),
        @("results\bearing\rul\$split\random_forest", "diagnosis page: random forest RUL models (python -m idam.bearing.train_rul)"),
        @("results\bearing\diagnosis\$split\anomaly_detector", "diagnosis page: Isolation Forest (python -m idam.bearing.diagnosis fit)"),
        @("results\neu\split.csv", "quality page: shared NEU split (python -m idam.neu.export_split)"),
        @("results\neu\det\yolo11n\weights\best.pt", "quality page: YOLO11n weights (python -m idam.neu.train_detector)"),
        @("results\neu\rag\chroma", "quality page: process-document index (python -m idam.neu.rag build)")
    )
    foreach ($c in $checks) {
        if (Test-Path (Join-Path $Root $c[0])) {
            Write-Host "[ok]   $($c[1])"
        } else {
            Write-Host "[miss] $($c[1]): $($c[0]) not found"
            $ok = $false
        }
    }
    if (-not $ok) { Write-Host "Missing items only disable the related parts of the pages; see README." }
}

$python = Find-EnvPython $EnvName
# Listen on localhost only: the chat uses the LLM key from .env, so the app should not be reachable from the LAN.
# Pass e.g. "--server.address 0.0.0.0" after the other arguments to override.
$appArgs = @("-m", "streamlit", "run", "app/Home.py", "--server.port", "$Port", "--server.address", "localhost")
if ($Headless) { $appArgs += @("--server.headless", "true") }
if ($StreamlitArgs) { $appArgs += $StreamlitArgs }

Write-Host "Project root: $Root"
if ($python) {
    Write-Host "Python: $python"
} else {
    Write-Host "Python of conda env '$EnvName' not found, falling back to: conda run -n $EnvName"
}
Test-Prerequisites

if ($CheckOnly) { exit 0 }

Write-Host "Starting Streamlit on http://localhost:$Port (Ctrl+C to stop)"
if ($python) {
    & $python @appArgs
} elseif (Get-Command conda -ErrorAction SilentlyContinue) {
    & conda run --no-capture-output -n $EnvName python @appArgs
} else {
    Write-Error "Neither the python of conda env '$EnvName' nor conda was found. Set IDAM_PYTHON to the full path of python.exe."
    exit 1
}
exit $LASTEXITCODE
