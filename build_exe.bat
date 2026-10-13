@echo off
REM ============================================================
REM  build_exe.bat  (small-size build)
REM  CPU-only, PP-OCRv6 "small" tier. Produces a standalone
REM  Windows app folder that needs no Python, pip, or internet
REM  to run.
REM
REM  Run this from an activated venv used ONLY for this build
REM  (not your general dev venv — anything installed in it that
REM  main_app.py doesn't import still gets bundled and bloats
REM  the output). See the README notes below the build steps.
REM ============================================================

setlocal
set APP_NAME=ChineseOCR

echo.
echo === 1/4: Forcing CPU-only PyTorch (much smaller than the CUDA build) ===
python -c "import sys; import torch; sys.exit(0 if torch.version.cuda is None else 1)" 2>nul
if errorlevel 1 (
    echo   Reinstalling torch/torchvision as CPU-only wheels...
    python -m pip uninstall -y torch torchvision
    python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    if errorlevel 1 goto :error
) else (
    echo   Already CPU-only - skipping.
)

echo.
echo === 2/4: Installing PyInstaller ===
python -m pip install --upgrade pyinstaller
if errorlevel 1 goto :error

echo.
echo === 3/4: Downloading model weights (needs internet, only runs once) ===
if exist "models\.paddlex" (
    echo   models\ already exists - skipping download.
    echo   Delete the "models" folder first if you changed model tiers and need to re-download.
) else (
    python warmup_models.py
    if errorlevel 1 goto :error
)

echo.
echo === 4/4: Building %APP_NAME%.exe (several minutes - be patient) ===

REM PaddleX checks optional dependencies (shapely, pyclipper, etc.) by
REM reading their package METADATA, not by importing them - and
REM --collect-all doesn't bundle metadata by default. Without this, the
REM built exe fails at runtime with "DependencyError: ... requires
REM additional dependencies" even though everything is actually installed.
echo   Detecting packages paddlex needs metadata for...
set META_FLAGS=
for /f "delims=" %%i in ('python get_metadata_flags.py') do set META_FLAGS=%%i
if "%META_FLAGS%"=="" (
    echo   WARNING: could not detect any --copy-metadata flags. If the
    echo   built exe fails at runtime with a paddlex DependencyError,
    echo   check that get_metadata_flags.py ran without errors above.
) else (
    echo   %META_FLAGS%
)

REM If you downloaded UPX (https://github.com/upx/upx/releases) and extracted
REM it to a folder named "upx" next to this script, PyInstaller will use it
REM automatically to compress the bundled DLLs/EXEs (usually 30-50%% smaller
REM binaries, no functional difference). Safe to leave the folder absent.
set UPX_FLAG=
if exist "upx\upx.exe" set UPX_FLAG=--upx-dir upx

python -m PyInstaller ^
    --name %APP_NAME% ^
    --windowed ^
    --noconfirm ^
    --clean ^
    %UPX_FLAG% ^
    --add-data "models;models" ^
    --collect-all paddle ^
    --collect-all paddlex ^
    --collect-all paddleocr ^
    --collect-all torch ^
    --collect-all torchvision ^
    --collect-all cv2 ^
    --collect-all pypinyin ^
    %META_FLAGS% ^
    main_app.py
if errorlevel 1 goto :error

echo.
echo ============================================================
echo  Done.
echo  Your app:  dist\%APP_NAME%\%APP_NAME%.exe
echo.
echo  Ship the WHOLE "dist\%APP_NAME%" folder - the exe needs the
echo  DLLs and "models" folder sitting right next to it.
echo ============================================================
goto :eof

:error
echo.
echo Build failed - see the error above.
exit /b 1
