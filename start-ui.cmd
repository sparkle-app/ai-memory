@echo off
setlocal EnableExtensions
chcp 65001 >nul 2>nul

rem --- Настройки запуска (можно переопределить под свой профиль и порт) ---
set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"
set "APP_LOCAL_ROOT=%LOCALAPPDATA%\ai-memory"
if not defined LOCALAPPDATA set "APP_LOCAL_ROOT=%USERPROFILE%\AppData\Local\ai-memory"
set "DEFAULT_DATA_DIR=%APP_LOCAL_ROOT%\my_profile"
set "BROWSER_PROFILE_DIR=%APP_LOCAL_ROOT%\browser-profile"
set "UI_HOST=127.0.0.1"
set "UI_PORT=8765"
set "STARTUP_TIMEOUT_SEC=20"

set "DATA_DIR=%DEFAULT_DATA_DIR%"
if not "%~1"=="" set "DATA_DIR=%~f1"

cd /d "%REPO_DIR%"
if errorlevel 1 (
  echo [ai-memory] Не удалось перейти в каталог репозитория: "%REPO_DIR%"
  pause
  exit /b 1
)

set "UI_URL=http://%UI_HOST%:%UI_PORT%/"
set "STATUS_URL=http://%UI_HOST%:%UI_PORT%/api/v1/status"
set "AI_MEM_EXE=%REPO_DIR%\.venv\Scripts\ai-memory.exe"
set "PY_EXE=%REPO_DIR%\.venv\Scripts\python.exe"

rem --- 1. Проверяем, не запущен ли уже сервер ai-memory UI ---
call :check_status
if not errorlevel 1 goto :open_ui

rem --- 2. Проверяем наличие виртуального окружения ---
if not exist "%AI_MEM_EXE%" (
  echo [ai-memory] Не найден исполняемый файл: "%AI_MEM_EXE%"
  echo Создайте окружение .venv и установите пакет: pip install -e ".[dev]"
  pause
  exit /b 1
)

rem --- 3. Мягкий запуск локального сервера LM Studio (если lms есть в PATH) ---
where lms >nul 2>nul
if not errorlevel 1 (
  echo [ai-memory] Проверка локального сервера LM Studio ^(lms^)...
  call lms server start >nul 2>nul
)

rem --- 4. Запускаем сервер в свёрнутом окне без автооткрытия второй вкладки ---
echo [ai-memory] Запуск локального сервера UI ^(%UI_URL%^) для профиля "%DATA_DIR%"...
start "ai-memory UI" /min "%AI_MEM_EXE%" ui --data-dir "%DATA_DIR%" --host %UI_HOST% --port %UI_PORT% --no-browser

rem --- 5. Ждём готовности /api/v1/status ---
set /a "ELAPSED=0"
:wait_loop
call :check_status
if not errorlevel 1 goto :open_ui
set /a "ELAPSED+=1"
if %ELAPSED% GEQ %STARTUP_TIMEOUT_SEC% (
  echo.
  echo [ai-memory] Ошибка: сервер не ответил по адресу %STATUS_URL% за %STARTUP_TIMEOUT_SEC% с.
  echo Проверьте свёрнутое окно "ai-memory UI" на панели задач ^(возможно, порт %UI_PORT% занят^).
  echo.
  pause
  exit /b 1
)
ping -n 2 127.0.0.1 >nul
goto :wait_loop

:open_ui
set "BROWSER_EXE="
set "BROWSER_KIND="
set "DEFAULT_PROGID="
for /f "tokens=2,*" %%A in ('reg query "HKCU\Software\Microsoft\Windows\Shell\Associations\UrlAssociations\https\UserChoice" /v ProgId 2^>nul ^| find /i "ProgId"') do set "DEFAULT_PROGID=%%B"

set "PREFER_EDGE=0"
if defined DEFAULT_PROGID (
  if /i "%DEFAULT_PROGID:~0,9%"=="MSEdgeHTM" set "PREFER_EDGE=1"
)

if "%PREFER_EDGE%"=="1" (
  call :find_edge
  if not defined BROWSER_EXE call :find_chrome
) else (
  call :find_chrome
  if not defined BROWSER_EXE call :find_edge
)

if not defined BROWSER_EXE (
  start "" "%UI_URL%"
  exit /b 0
)
set "ACTIVE_BROWSER_PROFILE=%BROWSER_PROFILE_DIR%\%BROWSER_KIND%"
if not exist "%ACTIVE_BROWSER_PROFILE%" mkdir "%ACTIVE_BROWSER_PROFILE%" >nul 2>nul
start "" "%BROWSER_EXE%" "--user-data-dir=%ACTIVE_BROWSER_PROFILE%" --no-first-run --no-default-browser-check --disable-extensions "--app=%UI_URL%"
exit /b 0

:find_chrome
if exist "%ProgramFiles%\Google\Chrome\Application\chrome.exe" (
  set "BROWSER_EXE=%ProgramFiles%\Google\Chrome\Application\chrome.exe"
  set "BROWSER_KIND=chrome"
  exit /b 0
)
if exist "%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe" (
  set "BROWSER_EXE=%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"
  set "BROWSER_KIND=chrome"
  exit /b 0
)
if exist "%LocalAppData%\Google\Chrome\Application\chrome.exe" (
  set "BROWSER_EXE=%LocalAppData%\Google\Chrome\Application\chrome.exe"
  set "BROWSER_KIND=chrome"
  exit /b 0
)
for /f "delims=" %%B in ('where chrome 2^>nul') do if not defined BROWSER_EXE (
  set "BROWSER_EXE=%%B"
  set "BROWSER_KIND=chrome"
)
exit /b 0

:find_edge
if exist "%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe" (
  set "BROWSER_EXE=%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
  set "BROWSER_KIND=edge"
  exit /b 0
)
if exist "%ProgramFiles%\Microsoft\Edge\Application\msedge.exe" (
  set "BROWSER_EXE=%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"
  set "BROWSER_KIND=edge"
  exit /b 0
)
for /f "delims=" %%B in ('where msedge 2^>nul') do if not defined BROWSER_EXE (
  set "BROWSER_EXE=%%B"
  set "BROWSER_KIND=edge"
)
exit /b 0

:check_status
where curl.exe >nul 2>nul
if errorlevel 1 goto :check_status_py
curl.exe -fsS -o nul -I --connect-timeout 1 --max-time 2 "%STATUS_URL%" >nul 2>nul
exit /b %errorlevel%

:check_status_py
if not exist "%PY_EXE%" exit /b 1
"%PY_EXE%" -c "import sys, urllib.request; req = urllib.request.Request(sys.argv[1], method='HEAD'); resp = urllib.request.urlopen(req, timeout=2); sys.exit(0 if 200 <= resp.status < 300 else 1)" "%STATUS_URL%" >nul 2>nul
exit /b %errorlevel%
