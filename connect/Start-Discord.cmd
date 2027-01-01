@echo off
setlocal
cd /d "%~dp0"
set "BOT=%USERPROFILE%\.venvs\quillpair-discord\Scripts\python.exe"
if not exist "%BOT%" (
 "%USERPROFILE%\.venvs\quillpair\Scripts\python.exe" -m venv "%USERPROFILE%\.venvs\quillpair-discord"
 if errorlevel 1 goto failed
)
"%BOT%" -c "import discord; assert discord.__version__=='2.7.1'" 2>nul
if errorlevel 1 (
 "%BOT%" -m pip install -r requirements.txt
 if errorlevel 1 goto failed
)
"%BOT%" -B bot.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Discord did not start. See README.md
pause
exit /b 1
