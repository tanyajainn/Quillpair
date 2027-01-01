@echo off
setlocal
cd /d "%~dp0"
set "PY=%USERPROFILE%\.venvs\quillpair\Scripts\python.exe"
set "CKPT=%USERPROFILE%\QuillPairData\v2\checkpoints\20261230_232937\best_model.pt"
if not exist "%PY%" goto failed
if not exist "%CKPT%" goto failed
echo Checking spatial features and temporary encrypted storage...
"%PY%" -B -m quillpair.studio.check
if errorlevel 1 goto failed
set "OPTION="
if /i "%~1"=="online" set "OPTION=--online"
if /i "%~1"=="gemini" set "OPTION=--online --gemini"
"%PY%" -B -m quillpair.studio.server --checkpoint "%CKPT%" %OPTION%
if errorlevel 1 goto failed
exit /b 0
:failed
echo Could not start Studio. Check README.md, your virtual environment and the V2 checkpoint at "%CKPT%".
pause
exit /b 1
