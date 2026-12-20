<#
.SYNOPSIS
    Idempotent setup, verification, and launch script for AQI & Pollution Trend Analysis.
.DESCRIPTION
    After cloning the repository, run this script to:
      1. Verify Python (3.9+) is available.
      2. Create or verify the local virtual environment (.\venv).
      3. Verify all dependencies in requirements.txt and install any missing/outdated packages.
      4. Verify data\city_day.csv exists (downloading/calibrating if missing).
      5. Verify data\aqi_warehouse.db exists and is populated (rebuilding via src\etl_pipeline.py if missing/corrupt).
      6. Syntax-check app\dashboard.py and launch the dashboard via .\run_dashboard.bat.
.PARAMETER VerifyOnly
    Run all environment, package, dataset, and database checks without starting the Streamlit server.
#>

param(
    [switch]$VerifyOnly
)

$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot

function Invoke-PyScript($PyExe, $Code) {
    $b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($Code))
    $out = & $PyExe -c "import base64; exec(base64.b64decode('$b64').decode('utf-8'))"
    return @{ ExitCode = $LASTEXITCODE; Output = ($out -join "`n") }
}

function Write-Step($Tag, $Message, $Color = "Cyan") {
    Write-Host "[$Tag] $Message" -ForegroundColor $Color
}

Write-Host "==============================================================" -ForegroundColor Blue
Write-Host "  AQI & Pollution Trend Analysis - Setup, Verify & Launch" -ForegroundColor White
Write-Host "==============================================================" -ForegroundColor Blue

# 1. Verify system Python (3.9+)
$pythonCmd = $null
$pythonArgs = @()

if (Get-Command "python" -ErrorAction SilentlyContinue) {
    $verOut = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
    if ($LASTEXITCODE -eq 0 -and $verOut) {
        $parts = $verOut.Trim().Split(".")
        if ([int]$parts[0] -gt 3 -or ([int]$parts[0] -eq 3 -and [int]$parts[1] -ge 9)) {
            $pythonCmd = "python"
        }
    }
}

if (-not $pythonCmd -and (Get-Command "py" -ErrorAction SilentlyContinue)) {
    $verOut = & py -3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
    if ($LASTEXITCODE -eq 0 -and $verOut) {
        $parts = $verOut.Trim().Split(".")
        if ([int]$parts[0] -gt 3 -or ([int]$parts[0] -eq 3 -and [int]$parts[1] -ge 9)) {
            $pythonCmd = "py"
            $pythonArgs = @("-3")
        }
    }
}

if (-not $pythonCmd) {
    Write-Step "ERROR" "Python 3.9+ was not found on PATH. Please install Python 3.9 or higher and retry." "Red"
    exit 1
}
Write-Step "OK" "System Python detected ($verOut)." "Green"

# 2. Verify or create virtual environment
$venvPython = Join-Path $PSScriptRoot "venv\Scripts\python.exe"
$venvValid = $false

if (Test-Path $venvPython) {
    $null = & $venvPython --version 2>$null
    if ($LASTEXITCODE -eq 0) {
        $venvValid = $true
        Write-Step "OK" "Virtual environment verified (.\venv)." "Green"
    } else {
        Write-Step "WARN" "Existing .\venv appears broken. Recreating virtual environment..." "Yellow"
        Remove-Item -Recurse -Force (Join-Path $PSScriptRoot "venv")
    }
}

if (-not $venvValid) {
    Write-Step "SETUP" "Creating virtual environment in .\venv..." "Cyan"
    & $pythonCmd @pythonArgs -m venv venv
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $venvPython)) {
        Write-Step "ERROR" "Failed to create virtual environment." "Red"
        exit 1
    }
    Write-Step "OK" "Virtual environment created." "Green"
}

# Ensure pip is available inside venv
$null = & $venvPython -m pip --version 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Step "SETUP" "Bootstrapping pip inside .\venv..." "Cyan"
    & $venvPython -m ensurepip --upgrade
    if ($LASTEXITCODE -ne 0) {
        Write-Step "ERROR" "Failed to initialize pip inside .\venv." "Red"
        exit 1
    }
}

# 3. Verify requirements.txt packages and install if anything is missing/outdated
$reqFile = Join-Path $PSScriptRoot "requirements.txt"
if (-not (Test-Path $reqFile)) {
    Write-Step "ERROR" "requirements.txt not found in repository root." "Red"
    exit 1
}

$checkDepsScript = @'
import importlib.metadata as md
import re
import sys

def parse_ver(v):
    nums = [int(x) for x in re.findall(r"\d+", v)[:3]]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums)

missing = []
with open("requirements.txt", encoding="utf-8") as f:
    for raw in f:
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.match(r"^([A-Za-z0-9_.-]+)\s*(?:(>=|==)\s*([0-9][0-9A-Za-z.]*))?$", line)
        if not m:
            missing.append(line)
            continue
        pkg, op, req_ver = m.group(1), m.group(2), m.group(3)
        try:
            installed = md.version(pkg)
            if op == ">=" and req_ver and parse_ver(installed) < parse_ver(req_ver):
                missing.append(f"{pkg}>={req_ver} (found {installed})")
            elif op == "==" and req_ver and parse_ver(installed) != parse_ver(req_ver):
                missing.append(f"{pkg}=={req_ver} (found {installed})")
        except md.PackageNotFoundError:
            missing.append(pkg)

if missing:
    print("MISSING:" + ", ".join(missing))
    sys.exit(1)
sys.exit(0)
'@

$depResult = Invoke-PyScript $venvPython $checkDepsScript
if ($depResult.ExitCode -eq 0) {
    Write-Step "OK" "All Python packages in requirements.txt are installed and verified." "Green"
} else {
    Write-Step "INSTALL" "Installing missing or outdated dependencies ($($depResult.Output))..." "Yellow"
    & $venvPython -m pip install -r $reqFile
    if ($LASTEXITCODE -ne 0) {
        Write-Step "ERROR" "Dependency installation failed." "Red"
        exit 1
    }
    Write-Step "OK" "Dependencies installed successfully." "Green"
}

# 4. Verify source dataset (data\city_day.csv)
$csvPath = Join-Path $PSScriptRoot "data\city_day.csv"
$csvValid = (Test-Path $csvPath) -and ((Get-Item $csvPath).Length -gt 100000)

if ($csvValid) {
    Write-Step "OK" "Source dataset verified (data\city_day.csv)." "Green"
} else {
    Write-Step "DATA" "data\city_day.csv missing or incomplete. Fetching and calibrating dataset..." "Yellow"
    & $venvPython (Join-Path $PSScriptRoot "src\download_kaggle_dataset.py")
    if ($LASTEXITCODE -eq 0 -and (Test-Path $csvPath)) {
        & $venvPython (Join-Path $PSScriptRoot "src\update_dataset_2024.py")
    } else {
        Write-Step "WARN" "Remote dataset download unavailable. Generating fallback dataset..." "Yellow"
        & $venvPython (Join-Path $PSScriptRoot "src\data_generator.py")
    }
    if (-not (Test-Path $csvPath) -or (Get-Item $csvPath).Length -le 10000) {
        Write-Step "ERROR" "Unable to prepare data\city_day.csv." "Red"
        exit 1
    }
    Write-Step "OK" "Dataset prepared at data\city_day.csv." "Green"
}

# 5. Verify SQLite analytical warehouse (data\aqi_warehouse.db)
$dbPath = Join-Path $PSScriptRoot "data\aqi_warehouse.db"
$dbCheckScript = @'
import os, sqlite3, sys
db_path = os.path.join("data", "aqi_warehouse.db")
if not os.path.exists(db_path) or os.path.getsize(db_path) == 0:
    sys.exit(1)
try:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cols = {row[1] for row in cur.execute("PRAGMA table_info(city_air_quality)").fetchall()}
    required = {"City", "Date", "PM2.5", "PM10", "NO2", "AQI", "Season"}
    if not required.issubset(cols):
        conn.close()
        sys.exit(1)
    count = cur.execute("SELECT COUNT(*) FROM city_air_quality").fetchone()[0]
    conn.close()
    if count <= 0:
        sys.exit(1)
    print(count)
    sys.exit(0)
except Exception:
    sys.exit(1)
'@

$dbResult = Invoke-PyScript $venvPython $dbCheckScript
if ($dbResult.ExitCode -eq 0 -and $dbResult.Output.Trim()) {
    $dbRowCount = $dbResult.Output.Trim()
    Write-Step "OK" "SQLite warehouse verified (data\aqi_warehouse.db - $dbRowCount records)." "Green"
} else {
    Write-Step "ETL" "Building SQLite warehouse (data\aqi_warehouse.db) via src\etl_pipeline.py..." "Yellow"
    & $venvPython (Join-Path $PSScriptRoot "src\etl_pipeline.py")
    if ($LASTEXITCODE -ne 0) {
        Write-Step "ERROR" "ELT pipeline failed to build data\aqi_warehouse.db." "Red"
        exit 1
    }
    $dbResult = Invoke-PyScript $venvPython $dbCheckScript
    if ($dbResult.ExitCode -ne 0 -or -not $dbResult.Output.Trim()) {
        Write-Step "ERROR" "SQLite warehouse verification failed after ETL." "Red"
        exit 1
    }
    $dbRowCount = $dbResult.Output.Trim()
    Write-Step "OK" "SQLite warehouse built and verified ($dbRowCount records)." "Green"
}

# 6. Verify dashboard compiles cleanly
& $venvPython -m py_compile (Join-Path $PSScriptRoot "app\dashboard.py")
if ($LASTEXITCODE -ne 0) {
    Write-Step "ERROR" "Syntax verification failed for app\dashboard.py." "Red"
    exit 1
}
Write-Step "OK" "Dashboard entry point verified (app\dashboard.py)." "Green"

if ($VerifyOnly) {
    Write-Host "==============================================================" -ForegroundColor Green
    Write-Host "  All checks passed! Run .\run_dashboard.bat to start the app." -ForegroundColor White
    Write-Host "==============================================================" -ForegroundColor Green
    exit 0
}

# 7. Launch dashboard using run_dashboard.bat
$batPath = Join-Path $PSScriptRoot "run_dashboard.bat"
if (-not (Test-Path $batPath)) {
    Write-Step "ERROR" "run_dashboard.bat not found." "Red"
    exit 1
}

Write-Step "LAUNCH" "Starting Streamlit dashboard via run_dashboard.bat..." "Cyan"
& $batPath
exit $LASTEXITCODE
