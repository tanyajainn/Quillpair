@echo off
setlocal
cd /d "%~dp0"
set "PY=%USERPROFILE%\.venvs\quillpair\Scripts\python.exe"
set "CKPT=%USERPROFILE%\QuillPairData\checkpoints\20261230_035558\best_model.pt"
if not exist "%PY%" (
 echo QuillPair virtual environment missing. See START-HERE.md.
 pause
 exit /b 1
)
"%PY%" -B -c "import flask, requests, cryptography, waitress, numpy, cv2, PIL" 2>nul
if errorlevel 1 (
 echo Installing studio dependencies into the QuillPair virtual environment.
 "%PY%" -m pip install -r requirements.txt -r requirements-studio.txt
 if errorlevel 1 goto failed
)
if exist "%CKPT%" (
 echo Loading the local QuillPair checkpoint.
 "%PY%" -B -m quillpair.studio.server --checkpoint "%CKPT%"
) else (
 echo QuillPair checkpoint missing. Starting separate shape-only sandbox.
 "%PY%" -B -m quillpair.studio.server
)
if errorlevel 1 goto failed
exit /b 0
:failed
echo QuillPair stopped. See the error above and START-HERE.md.
pause
exit /b 1
