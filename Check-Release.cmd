@echo off
setlocal
cd /d "%~dp0"
set "PY=%USERPROFILE%\.venvs\quillpair\Scripts\python.exe"
if not exist "%PY%" exit /b 1
set "OMP_NUM_THREADS=2"
set "OPENBLAS_NUM_THREADS=1"
"%PY%" -B -c "import torch; print('PyTorch',torch.__version__)"
if errorlevel 1 (
    echo Release unchecked. Install CPU PyTorch using the README instructions.
    exit /b 1
)
"%PY%" -B -m quillpair.evaluation.verify_release
if errorlevel 1 exit /b 1
"%PY%" -B -m quillpair.evaluation.demo_benchmark
if errorlevel 1 exit /b 1
set "PT=%USERPROFILE%\QuillPairData\v2\checkpoints\20261230_232937\best_model.pt"
if exist "%PT%" (
    "%PY%" -B -m quillpair.studio.check
    if errorlevel 1 exit /b 1
) else (
    echo Private model unavailable. Only public demo and tests ran.
)
exit /b 0
