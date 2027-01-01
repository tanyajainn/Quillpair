@echo off
setlocal
cd /d "%~dp0"
set "PY=%USERPROFILE%\.venvs\quillpair\Scripts\python.exe"
"%PY%" -m pip install "transformers==4.57.6" "sentencepiece>=0.2,<1" "protobuf>=4,<8"
if errorlevel 1 exit /b 1
"%PY%" -B -m quillpair.studio.lettering
if errorlevel 1 exit /b 1
