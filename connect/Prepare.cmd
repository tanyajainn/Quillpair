@echo off
setlocal
cd /d "%~dp0"
set "PY=%USERPROFILE%\.venvs\quillpair\Scripts\python.exe"
"%PY%" -B prepare.py
if errorlevel 1 goto error
start "" "%~dp0demo\index.html"
exit /b 0
:error
echo Check the Studio environment and V2 checkpoint.
pause
exit /b 1
