@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHON=.venv\Scripts\python.exe"
set "PYTHONUTF8=1"
set "ROOT=%~dp0maps"
if exist "%PYTHON%" (
    "%PYTHON%" -c "import sys; raise SystemExit(sys.version_info < (3, 10))" >nul 2>&1
    if not errorlevel 1 goto checkdeps
)
where py >nul 2>nul
if errorlevel 1 goto usepython
py -3 -m venv .venv
if not errorlevel 1 goto install
:usepython
python -m venv .venv
if errorlevel 1 goto failsetup
goto install
:checkdeps
"%PYTHON%" -c "import imageio_ffmpeg, librosa, numpy, scipy, soundfile, numba, soxr" >nul 2>&1
if not errorlevel 1 goto ready
:install
"%PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto failsetup
:ready
set "SONG="
set /p "SONG=Audio file path (you can drag a file here): "
if not defined SONG goto badsong
set "SONG=%SONG:"=%"
if not defined SONG goto badsong
if not exist "%SONG%" goto badsong
if exist "%SONG%\" goto badsong
echo.
echo   Rhythia AutoMap 1.5 - Auto style
echo   Each run creates a fresh map. The seed is saved in report.json.
echo   Difficulty table (generator scale, separate from official stars)
echo     1 Beginner - very sparse notes, tiny steps
echo     2 Easy     - beats only, short sweeps
echo     3 Easy Plus - first off-beats, small steps
echo     4 Normal   - steady beat map, wider movement
echo     5 Normal Plus - recommended, wide moves and short runs up to 14 NPS
echo     6 Hard     - more subdivisions, faster moves, up to 14 NPS
echo     7 Hard Plus - faster streams, sharper turns
echo     8 Very Hard - dense streams, occasional bursts
echo     9 Expert   - very dense straight and triplet streams
echo    10 Extreme  - maximum timing density and movement
echo.
set "DIFF="
set /p "DIFF=Difficulty 1-10 [5]: "
if defined DIFF set "DIFF=%DIFF:"=%"
if not defined DIFF set "DIFF=5"
echo.
echo   Vocal analysis (the full song plays in both modes)
echo     1 On  - follow vocal accents and pitch changes
echo     2 Off - skip vocal analysis
set "VOCAL_FLAG="
:vocals
set "VOCAL_MODE=1"
set /p "VOCAL_MODE=Select 1 or 2 [1]: "
if "%VOCAL_MODE:"=%"=="1" goto modechosen
if "%VOCAL_MODE:"=%"=="2" (
    set "VOCAL_FLAG=--no-vocals"
    goto modechosen
)
echo Please enter 1 or 2.
goto vocals
:modechosen
if not exist "%ROOT%" mkdir "%ROOT%"
if not exist "%ROOT%" goto folderfail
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
"%PYTHON%" -c "import sys,platform,struct,importlib.metadata as m; print('Python:',sys.version); print('Executable:',sys.executable); print('Platform:',platform.platform()); print('Bits:',struct.calcsize('P')*8); print({p:m.version(p) for p in ['numpy','librosa','numba','llvmlite','soundfile','soxr','imageio-ffmpeg']})" > "%LOG%" 2>&1
"%PYTHON%" -X faulthandler -u rhythia_automap.py "%SONG%" --difficulty "%DIFF%" --out "%OUT%" --preview %VOCAL_FLAG% >> "%LOG%" 2>&1
set "RC=%ERRORLEVEL%"
echo. >> "%LOG%"
echo Process exit code: %RC% >> "%LOG%"
if not "%RC%"=="0" goto failrun
if not exist "%OUT%\map.rhm" goto failrun
if not exist "%OUT%\map.sspm" goto failrun
type "%LOG%"
echo.
echo Ready. Import "%OUT%\map.rhm" into Rhythia.
echo Listen to preview.ogg and check timing and movement in report.json.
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
echo Python setup failed. Check the error above and make sure Python 3.10 or later is installed.
pause
exit /b 1
:badsong
echo Audio file not found. Run the launcher again and enter the path to an audio file.
pause
exit /b 1
:folderfail
echo Cannot create the output directory. Check write permissions and disk space.
echo Target: "%ROOT%"
pause
exit /b 1
