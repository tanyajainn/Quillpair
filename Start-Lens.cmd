@echo off
setlocal
cd /d "%~dp0"
set "PY=%USERPROFILE%\.venvs\quillpair\Scripts\python.exe"
if /I "%~1"=="--automated" goto automated
start "" "%~dp0quillpair\lens.html"
exit /b
:automated
"%PY%" -B -m quillpair.lens --automated
if errorlevel 1 pause
