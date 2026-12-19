# One-time setup of the weekly Schwab login on your Windows laptop (real Google Chrome, visible window).
# Run from the repo folder in PowerShell:   powershell -ExecutionPolicy Bypass -File deploy\windows\setup_schwab_login.ps1
# Needs: Python 3.12 (python.org, "Add to PATH"), Google Chrome, Google Cloud SDK (gcloud). No admin rights needed.
# What it does:
#   1. makes a small Python venv (.venv-login) with only what src/schwab_autologin.py needs
#   2. signs gcloud in as YOU (user login + application-default login: reads Secret Manager, writes the bucket token)
#   3. writes env.yaml (gitignored) with the Schwab app / bucket / email settings, copied from the ai-trading-engine job
#   4. registers Task Scheduler task "ICT Schwab login": daily 08:00 and at logon; it only opens Chrome when the
#      Schwab login has less than 2.5 days left (about once a week)
$ErrorActionPreference = "Stop"
$Project = if ($env:PROJECT) { $env:PROJECT } else { "ai-trading-bot-507921" }
$Region = "us-central1"
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location $Repo

function Quiet([scriptblock]$b) {  # run a native command without PowerShell 5 turning its stderr into an error
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try { & $b 2>$null } finally { $ErrorActionPreference = $old }
}
function Need($cmd, $hint) { if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) { throw "$cmd not found: $hint" } }
Need python "install Python 3.12 from python.org and tick 'Add python.exe to PATH'"
Need gcloud "install the Google Cloud SDK: https://cloud.google.com/sdk/docs/install"
$Chrome = @("$env:ProgramFiles\Google\Chrome\Application\chrome.exe", "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
            "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Chrome) { throw "Google Chrome not found: install it from google.com/chrome" }

Write-Host "1/4 Python venv (.venv-login)"
if (-not (Test-Path ".venv-login\Scripts\python.exe")) { python -m venv .venv-login }
& .venv-login\Scripts\python.exe -m pip install -q --upgrade pip
& .venv-login\Scripts\python.exe -m pip install -q playwright==1.66.1 requests==2.34.2 pandas==3.0.6 numpy==2.5.3 `
    google-cloud-storage==3.15.0 pyotp==2.10.0 python-dotenv==1.2.3
# no "playwright install": it drives the Chrome you already have (channel="chrome")

Write-Host "2/4 gcloud sign-in (a browser opens twice: pick your Google account both times)"
$acct = Quiet { gcloud auth list --filter=status:ACTIVE --format="value(account)" }
if (-not $acct) { gcloud auth login }
gcloud config set project $Project | Out-Null
gcloud auth application-default login
gcloud auth application-default set-quota-project $Project

Write-Host "3/4 env.yaml (Schwab app keys, bucket, email) from the ai-trading-engine job"
if (Test-Path env.yaml) {
    Write-Host "   env.yaml already exists: kept"
} else {
    $job = gcloud run jobs describe ai-trading-engine --project $Project --region $Region --format=json | ConvertFrom-Json
    $want = "GCS_BUCKET_NAME", "SCHWAB_CLIENT_ID", "SCHWAB_CLIENT_SECRET", "SCHWAB_REDIRECT_URI",
            "RESEND_API_KEY", "ALERT_EMAIL_TO", "ALERT_EMAIL_FROM"
    $lines = foreach ($e in $job.spec.template.spec.template.spec.containers[0].env) {
        if ($want -contains $e.name -and $e.value) { '{0}: "{1}"' -f $e.name, $e.value }
    }
    Set-Content -Path env.yaml -Value $lines -Encoding utf8
    Write-Host ("   wrote " + ($lines.Count) + " settings")
}
$sec = @(@("schwab-login-id", "schwab-password", "schwab-totp-secret") | Where-Object {
    $n = $_; Quiet { gcloud secrets describe $n --project $Project } | Out-Null; $LASTEXITCODE -eq 0 })
if ($sec.Count -lt 3) {
    Write-Host "   Secret Manager has $($sec.Count)/3 Schwab login secrets: the Chrome window will stop for you to type"
    Write-Host "   what is missing (password and/or the text code). Run deploy/schwab_vip_setup.sh in Cloud Shell to make it hands-free."
}

Write-Host "4/4 Task Scheduler: 'ICT Schwab login' (daily 08:00 + at logon, only while you are logged on)"
$ps = (Get-Command powershell).Source
$action = New-ScheduledTaskAction -Execute $ps -WorkingDirectory $Repo `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Minimized -File `"$Repo\deploy\windows\run_schwab_login.ps1`""
$triggers = @((New-ScheduledTaskTrigger -Daily -At 8:00am), (New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME))
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 30) -MultipleInstances IgnoreNew
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName "ICT Schwab login" -Action $action -Trigger $triggers -Settings $settings `
    -Principal $principal -Force | Out-Null

Write-Host ""
Write-Host "Done. Test it now (logs in even though the token is fresh):"
Write-Host "   powershell -ExecutionPolicy Bypass -File deploy\windows\run_schwab_login.ps1 -Force"
Write-Host "Log: $env:LOCALAPPDATA\ict-bot\schwab-login.log"
