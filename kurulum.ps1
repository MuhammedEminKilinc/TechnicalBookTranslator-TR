<#
.SYNOPSIS
  TechnicalBookTranslator-TR tek komutla kurulum (Windows 10/11, PowerShell).
.DESCRIPTION
  Python 3.12+ bulur, bu klasorde .venv olusturur, paketi web arayuzuyle kurar ve
  surum kontrolu yapar. Yerel model (Ollama) indirmesi yalnizca -Model ile yapilir.
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\kurulum.ps1
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\kurulum.ps1 -Model     # qwen3:8b de indirilir
#>
param(
    [switch]$Model,
    [string]$Extras = "web"
)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

function Step($t) { Write-Host "`n==> $t" -ForegroundColor Cyan }

Step "Python 3.12+ araniyor"
$py = $null
foreach ($c in @(@("py", "-3.13"), @("py", "-3.12"), @("python"), @("python3"))) {
    if (-not (Get-Command $c[0] -ErrorAction SilentlyContinue)) { continue }
    $extra = @($c | Select-Object -Skip 1)
    $ErrorActionPreference = "Continue"
    $v = & $c[0] @extra -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($code -eq 0 -and $v -match '^(\d+)\.(\d+)$' -and ([int]$Matches[1] -gt 3 -or ([int]$Matches[1] -eq 3 -and [int]$Matches[2] -ge 12))) {
        $py = $c; Write-Host "Bulundu: Python $v"; break
    }
}
if (-not $py) {
    Write-Host "Python 3.12 veya uzeri bulunamadi. Once su komutu calistirin:" -ForegroundColor Yellow
    Write-Host "    winget install Python.Python.3.12"
    exit 1
}
$pyExe = $py[0]; $pyArgs = @($py | Select-Object -Skip 1)

Step "Sanal ortam (.venv)"
if (-not (Test-Path ".venv\Scripts\python.exe")) { & $pyExe @pyArgs -m venv .venv }
$vpy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

Step "Paket kuruluyor (pip install -e `".[$Extras]`")"
& $vpy -m pip install --upgrade pip
& $vpy -m pip install -e ".[$Extras]"

Step "Dogrulama"
& (Join-Path $PSScriptRoot ".venv\Scripts\techbook-tr.exe") --version

if ($Model) {
    Step "Yerel model (Ollama + qwen3:8b)"
    if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) { winget install Ollama.Ollama }
    ollama pull qwen3:8b
}

Write-Host "`nKurulum tamam." -ForegroundColor Green
Write-Host "Baslatmak icin:  .\Baslat.bat          (LLM'siz deneme: .\Baslat.bat --demo)"
if (-not $Model) { Write-Host "Yerel model icin: ollama pull qwen3:8b   (ya da kurulumu -Model ile tekrarlayin)" }
