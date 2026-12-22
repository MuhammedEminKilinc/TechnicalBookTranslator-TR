@echo off
chcp 65001 >nul
setlocal EnableExtensions DisableDelayedExpansion

cd /d "%~dp0"

rem --- ANSI renkler (Windows 10/11 Terminal ve CMD) ---
for /f %%E in ('echo prompt $E^| cmd') do set "ESC=%%E"
set "C_RESET=%ESC%[0m"
set "C_BOLD=%ESC%[1m"
set "C_DIM=%ESC%[90m"
set "C_CYAN=%ESC%[96m"
set "C_GREEN=%ESC%[92m"
set "C_YELLOW=%ESC%[93m"
set "C_RED=%ESC%[91m"

rem --- Varsayilan ayarlar ve argumanlar (--lan, --clean, --port N, --demo) ---
set "HOST=127.0.0.1"
set "PORT=8000"
if defined TECHBOOK_PORT set "PORT=%TECHBOOK_PORT%"
set "DO_CLEAN=0"
set "DEMO_MODE=0"
set "ALLOW_REMOTE=0"
set "OPEN_BROWSER=1"

:parse_args
if "%~1"=="" goto args_done
if /i "%~1"=="--lan" (
    set "HOST=0.0.0.0"
    set "ALLOW_REMOTE=1"
    shift
    goto parse_args
)
if /i "%~1"=="--clean" (
    set "DO_CLEAN=1"
    shift
    goto parse_args
)
if /i "%~1"=="--demo" (
    set "DEMO_MODE=1"
    shift
    goto parse_args
)
if /i "%~1"=="--fake" (
    set "DEMO_MODE=1"
    shift
    goto parse_args
)
if /i "%~1"=="--no-open" (
    set "OPEN_BROWSER=0"
    shift
    goto parse_args
)
if /i "%~1"=="--port" (
    if "%~2"=="" (
        echo %C_RED%[HATA]%C_RESET% --port icin 1-65535 arasi bir port numarasi girin.
        pause
        exit /b 1
    )
    set "PORT=%~2"
    shift
    shift
    goto parse_args
)
shift
goto parse_args
:args_done

rem --- Port dogrulama (1..65535, PowerShell enjeksiyonunu engeller) ---
set "TB_PORT=%PORT%"
powershell -NoProfile -Command "$v = 0; if ([int]::TryParse($env:TB_PORT, [ref]$v) -and $v -ge 1 -and $v -le 65535) { exit 0 } else { exit 1 }"
if errorlevel 1 (
    echo %C_RED%[HATA]%C_RESET% Gecersiz port numarasi: "%PORT%" ^(1-65535 arasi tamsayi olmali^).
    pause
    exit /b 1
)

rem --- 0) Sanal ortam, dinamik surum ve yerel model adi ---
if not exist ".venv\Scripts\techbook-tr.exe" (
    echo %C_RED%[HATA]%C_RESET% .venv sanal ortami bulunamadi.
    echo        Proje klasorunde kurulum adimlarini tamamlayin:
    echo        py -3.12 -m venv .venv ^&^& .venv\Scripts\pip install -e ".[all]"
    echo.
    pause
    exit /b 1
)

set "APP_VER=?"
set "TB_MODEL=qwen3:8b"
set "APP_LANGS=EN"
for /f "usebackq tokens=1-3 delims=|" %%A in (`.venv\Scripts\python.exe -c "import techbook_tr as t; from techbook_tr.config import Settings; from techbook_tr.languages import source_langs_banner; print(t.__version__ + '|' + Settings().profiles['local'].fast_model.split('/',1)[-1] + '|' + source_langs_banner())" 2^>nul`) do (
    set "APP_VER=%%A"
    set "TB_MODEL=%%B"
    set "APP_LANGS=%%C"
)

title TechnicalBookTranslator-TR v%APP_VER%

echo.
echo %C_CYAN%============================================================%C_RESET%
echo   %C_BOLD%TechnicalBookTranslator-TR%C_RESET% %C_CYAN%v%APP_VER%%C_RESET%
echo   %C_DIM%Yerel Teknik PDF Ceviri Motoru (%APP_LANGS% -^> TR)%C_RESET%
echo %C_CYAN%============================================================%C_RESET%
echo.

rem --- 0b) Web arayuzu secili portta zaten aciksa yeni Ollama/sunucu baslatmadan ac ---
powershell -NoProfile -Command "try { $m = Invoke-RestMethod -Uri ('http://127.0.0.1:' + $env:TB_PORT + '/api/meta') -TimeoutSec 2; if ($m.version) { exit 0 } else { exit 1 } } catch { exit 1 }"
if errorlevel 1 goto after_running_check
echo %C_GREEN%[OK]%C_RESET% Web arayuzu http://127.0.0.1:%PORT% adresinde zaten calisiyor; tarayici aciliyor...
if "%DO_CLEAN%"=="1" echo %C_YELLOW%[UYARI]%C_RESET% Sunucu acikken --clean atlandi; arayuzdeki Gecmis ^& Depolama panelinden temizleyebilirsiniz.
start "" "http://127.0.0.1:%PORT%"
timeout /t 2 /nobreak >nul
exit /b 0

:after_running_check
if not "%DO_CLEAN%"=="1" goto step_ollama
echo %C_CYAN%[TEMIZLIK]%C_RESET% Tamamlanmis islerin ara dosyalari temizleniyor (LLM onbellegi korunuyor)...
".venv\Scripts\techbook-tr.exe" clean --mode artifacts
echo.

rem --- 1) Ollama kontrolu + Flash Attention / KV Cache optimizasyonu ---
:step_ollama
set "OLLAMA_FLASH_ATTENTION=1"
set "OLLAMA_KV_CACHE_TYPE=q8_0"
set "OLLAMA_KEEP_ALIVE=10m"
set "STARTED_OLLAMA=0"
set "OLLAMA_PID="

if "%DEMO_MODE%"=="1" (
    echo %C_YELLOW%[1/4]%C_RESET% DEMO modu etkin ^(Ollama baslatilmiyor^).
    goto step_storage
)

echo %C_CYAN%[1/4]%C_RESET% Ollama kontrol ediliyor %C_DIM%(http://127.0.0.1:11434)%C_RESET%...
set "OLLAMA_VER="
for /f "usebackq delims=" %%V in (`powershell -NoProfile -Command "try { $r = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/version' -TimeoutSec 2; if ($r.version) { Write-Output $r.version } } catch {}" 2^>nul`) do set "OLLAMA_VER=%%V"
if defined OLLAMA_VER (
    echo       %C_GREEN%[OK]%C_RESET% Ollama zaten calisiyor %C_DIM%^(v%OLLAMA_VER%^)%C_RESET%
    goto step_storage
)

set "OLLAMA_EXE=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
set "FOUND_OLLAMA="
if not exist "%OLLAMA_EXE%" (
    for /f "delims=" %%P in ('where ollama 2^>nul') do if not defined FOUND_OLLAMA set "FOUND_OLLAMA=%%P"
)
if not exist "%OLLAMA_EXE%" if defined FOUND_OLLAMA set "OLLAMA_EXE=%FOUND_OLLAMA%"

if not exist "%OLLAMA_EXE%" (
    echo       %C_YELLOW%[UYARI]%C_RESET% Ollama kurulu bulunamadi. Yerel ceviri icin https://ollama.com adresinden kurun.
    goto step_storage
)

echo       Ollama Flash Attention + q8_0 KV bellek ile baslatiliyor...
set "TB_OLLAMA_EXE=%OLLAMA_EXE%"
for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command "try { $p = Start-Process -FilePath $env:TB_OLLAMA_EXE -ArgumentList 'serve' -WindowStyle Hidden -PassThru; if ($p -and $p.Id -gt 0) { Write-Output $p.Id } } catch {}" 2^>nul`) do set "OLLAMA_PID=%%I"
if not defined OLLAMA_PID (
    echo       %C_YELLOW%[UYARI]%C_RESET% Ollama sureci baslatilamadi.
    goto step_storage
)
set "STARTED_OLLAMA=1"
for /f "usebackq delims=" %%V in (`powershell -NoProfile -Command "for ($i=0; $i -lt 20; $i++) { try { $r = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/version' -TimeoutSec 1; if ($r.version) { Write-Output $r.version; break } } catch { Start-Sleep -Milliseconds 750 } }" 2^>nul`) do set "OLLAMA_VER=%%V"
if defined OLLAMA_VER (
    echo       %C_GREEN%[OK]%C_RESET% Ollama v%OLLAMA_VER% hazir %C_DIM%^(PID %OLLAMA_PID%, Flash Attention + q8_0^)%C_RESET%
) else (
    echo       %C_YELLOW%[UYARI]%C_RESET% Ollama zamaninda yanit vermedi; yerel ceviri baslatilamayabilir.
)

rem --- 2) Model ve yerel onbellek durumu ---
:step_storage
echo %C_CYAN%[2/4]%C_RESET% Model ve yerel depolama kontrol ediliyor...
if "%DEMO_MODE%"=="1" goto check_cache
powershell -NoProfile -Command "try { $t = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2; $want = $env:TB_MODEL; if ($t.models | Where-Object { $_.name -eq $want -or $_.name -like ($want + '*') }) { exit 0 } else { exit 1 } } catch { exit 2 }"
if errorlevel 2 (
    echo       %C_DIM%Model listesi alinamadi ^(Ollama erisilemiyor^).%C_RESET%
) else if errorlevel 1 (
    echo       %C_YELLOW%[UYARI]%C_RESET% %TB_MODEL% modeli bulunamadi. Indirmek icin: ollama pull %TB_MODEL%
) else (
    echo       %C_GREEN%[OK]%C_RESET% Model hazir: %TB_MODEL%
)

:check_cache
set "CACHE_MB=0"
for /f "usebackq delims=" %%M in (`powershell -NoProfile -Command "$p = '.techbook_tr'; if (Test-Path $p) { $b = (Get-ChildItem $p -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum; if (-not $b) { $b = 0 }; [math]::Round($b / 1MB, 1) } else { 0 }" 2^>nul`) do set "CACHE_MB=%%M"
echo       %C_DIM%Yerel is/onbellek boyutu (.techbook_tr): %CACHE_MB% MB (arayuzde Gecmis ^& Depolama'dan temizlenebilir)%C_RESET%

rem --- 3) Bos port bul (secili port baska uygulama tarafindan mesgulse sonrakine gec) ---
echo %C_CYAN%[3/4]%C_RESET% Web portu kontrol ediliyor %C_DIM%(baslangic %PORT%)%C_RESET%...
set "FREE_PORT="
for /f "usebackq delims=" %%P in (`powershell -NoProfile -Command "$base = [int]$env:TB_PORT; for ($i=0; $i -lt 20; $i++) { $p = $base + $i; if ($p -gt 65535) { break }; $c = New-Object System.Net.Sockets.TcpClient; try { $ar = $c.BeginConnect('127.0.0.1', $p, $null, $null); if ($ar.AsyncWaitHandle.WaitOne(150, $false) -and $c.Connected) { $c.Close() } else { $c.Close(); Write-Output $p; break } } catch { $c.Close(); Write-Output $p; break } }" 2^>nul`) do set "FREE_PORT=%%P"
if not defined FREE_PORT (
    echo       %C_RED%[HATA]%C_RESET% %PORT% itibariyle 20 ardisik port dolu.
    goto cleanup_err
)
set "PORT=%FREE_PORT%"
set "LOCAL_URL=http://127.0.0.1:%PORT%"
echo       %C_GREEN%[OK]%C_RESET% Adres: %C_BOLD%%LOCAL_URL%%C_RESET%
if not "%HOST%"=="0.0.0.0" goto skip_lan
set "LAN_IP="
for /f "usebackq delims=" %%A in (`powershell -NoProfile -Command "(Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' -and $_.PrefixOrigin -ne 'WellKnown' } | Select-Object -First 1 -ExpandProperty IPAddress)" 2^>nul`) do set "LAN_IP=%%A"
if defined LAN_IP echo       %C_YELLOW%[AG]%C_RESET% Yerel ag erisimi: http://%LAN_IP%:%PORT%

:skip_lan
rem --- 4) Web sunucusu baslat + hazir olunca tarayiciyi ac + temiz kapanis ---
echo %C_CYAN%[4/4]%C_RESET% Web sunucusu baslatiliyor... Tarayici hazir olunca otomatik acilacak.
echo       %C_DIM%Kapatmak ve VRAM/Ollama'yi serbest birakmak icin Ctrl+C basin veya pencereyi kapatin.%C_RESET%
echo.

set "WEB_ARGS=--host %HOST% --port %PORT%"
if "%OPEN_BROWSER%"=="1" (set "WEB_ARGS=%WEB_ARGS% --open") else (set "WEB_ARGS=%WEB_ARGS% --no-open")
if "%ALLOW_REMOTE%"=="1" set "WEB_ARGS=%WEB_ARGS% --allow-remote"
if "%DEMO_MODE%"=="1" set "WEB_ARGS=%WEB_ARGS% --fake"
if "%STARTED_OLLAMA%"=="1" if defined OLLAMA_PID set "WEB_ARGS=%WEB_ARGS% --owned-ollama-pid %OLLAMA_PID%"

".venv\Scripts\techbook-tr.exe" web %WEB_ARGS%
set "WEB_EXIT=%ERRORLEVEL%"

:cleanup
echo.
if "%STARTED_OLLAMA%"=="1" (
    echo %C_CYAN%[KAPANIS]%C_RESET% Bu oturumda baslatilan Ollama kapatiliyor, VRAM bosaltiliyor...
    powershell -NoProfile -Command "try { $body = @{model=$env:TB_MODEL; keep_alive=0} | ConvertTo-Json -Compress; Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/generate' -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 2 | Out-Null } catch {}" >nul 2>&1
    if defined OLLAMA_PID taskkill /PID %OLLAMA_PID% /T /F >nul 2>&1
    echo          %C_GREEN%[OK]%C_RESET% Ollama kapatildi, VRAM/RAM serbest birakildi.
) else (
    echo %C_GREEN%[OK]%C_RESET% Web sunucusu kapatildi.
)

if not "%WEB_EXIT%"=="0" if not "%WEB_EXIT%"=="-1073741510" (
    echo %C_RED%[HATA]%C_RESET% Web sunucusu beklenmedik sekilde sonlandi ^(kod %WEB_EXIT%^).
    pause
)
exit /b 0

:cleanup_err
set "WEB_EXIT=1"
goto cleanup
