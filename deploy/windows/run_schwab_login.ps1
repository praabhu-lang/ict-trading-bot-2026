# Task Scheduler action for "ICT Schwab login" (see setup_schwab_login.ps1). Checks the saved Schwab login in the
# bucket; when less than 2.5 days are left it opens Chrome, logs in, saves the new 7-day token and emails you.
# -Force logs in now whatever the token age (for testing). Places no orders: Schwab is market data only.
param([switch]$Force)
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location $Repo
$LogDir = Join-Path $env:LOCALAPPDATA "ict-bot"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Log = Join-Path $LogDir "schwab-login.log"
$env:STATE_DIR = Join-Path $LogDir "state"   # local mirror only; the token itself goes to the bucket
$env:PYTHONUTF8 = "1"
$argsList = @("-m", "src.schwab_autologin", "--laptop")
if ($Force) { $argsList += "--force" }
"==== $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 $Log
& "$Repo\.venv-login\Scripts\python.exe" @argsList *>&1 | Tee-Object -Append -FilePath $Log
exit $LASTEXITCODE
