@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"
set "ROOT=%~dp0maps"
if not exist "%ROOT%" mkdir "%ROOT%"
if not exist "%ROOT%" goto folderfail
if exist ".venv\Scripts\python.exe" goto ready
where py >nul 2>nul
if errorlevel 1 goto usepython
py -3 -m venv .venv
if errorlevel 1 goto failsetup
goto install
:usepython
python -m venv .venv
if errorlevel 1 goto failsetup
:install
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failsetup
:ready
set /p "SONG=Audio file path (you can drag a file here): "
set "SONG=%SONG:"=%"
echo.
echo   Difficulty table (generator scale, NOT official stars):
echo     1 Beginner - very sparse notes, tiny steps
echo     2 Easy     - beats only, short sweeps
echo     3 Easy Plus - first off-beats, small steps
echo     4 Normal   - steady beat map, wider movement
echo     5 Normal Plus - regular 8ths, accent-driven movement
echo     6 Hard     - 16th grid, faster cursor, occasional jumps
echo     7 Hard Plus - faster streams, sharper turns
echo     8 Very Hard - dense streams, occasional bursts
echo     9 Expert   - 32nd grid, very dense streams
echo    10 Extreme  - maximum timing density and movement
echo.
set /p "DIFF=Difficulty 1-10: "
if "%DIFF%"=="" set "DIFF=5"
for %%F in ("%SONG%") do set "NAME=%%~nF"
set "OUT=%ROOT%\%NAME%"
set /a N=2
:uniquify
if not exist "%OUT%" goto outready
set "OUT=%ROOT%\%NAME%_%N%"
set /a N+=1
goto uniquify
:outready
mkdir "%OUT%"
if not exist "%OUT%" goto folderfail
set "LOG=%OUT%\run.log"
echo.
echo Output folder: "%OUT%"
echo Generating, please wait. The folder will open when done.
".venv\Scripts\python.exe" -c "import sys,platform,struct,importlib.metadata as m; print('Python:',sys.version); print('Executable:',sys.executable); print('Platform:',platform.platform()); print('Bits:',struct.calcsize('P')*8); print({p:m.version(p) for p in ['numpy','librosa','numba','llvmlite','soundfile','soxr']})" > "%LOG%" 2>&1
".venv\Scripts\python.exe" -X faulthandler -u rhythia_automap.py "%SONG%" --difficulty "%DIFF%" --out "%OUT%" --preview >> "%LOG%" 2>&1
set "RC=%ERRORLEVEL%"
echo. >> "%LOG%"
echo Process exit code: %RC% >> "%LOG%"
if not "%RC%"=="0" goto failrun
if not exist "%OUT%\map.rhm" goto failrun
if not exist "%OUT%\map.sspm" goto failrun
type "%LOG%"
echo.
echo Ready. Import "%OUT%\map.rhm" into Rhythia.
start "" explorer.exe "%OUT%"
pause
exit /b 0
:failrun
echo.
echo GENERATION FAILED. Details:
type "%LOG%"
echo.
echo Log saved to "%LOG%"
start "" explorer.exe "%OUT%"
pause
exit /b 1
:failsetup
echo Python setup failed. Install Python 3.10-3.13 and unpack the entire ZIP first.
pause
exit /b 1
:folderfail
echo Cannot create the output directory. Check write permissions and disk space.
echo Target: "%ROOT%"
pause
exit /b 1
