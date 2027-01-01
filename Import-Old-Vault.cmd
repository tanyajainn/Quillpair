@echo off
setlocal
cd /d "%~dp0"
"%USERPROFILE%\.venvs\quillpair\Scripts\python.exe" -B -m quillpair.studio.upgrade
pause
