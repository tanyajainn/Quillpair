@echo off
setlocal
cd /d "%~dp0"
set "PY=%USERPROFILE%\.venvs\quillpair\Scripts\python.exe"
"%PY%" -B -m quillpair.lens
if errorlevel 1 pause
