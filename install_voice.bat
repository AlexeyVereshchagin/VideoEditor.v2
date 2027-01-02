@echo off
setlocal
cd /d "%~dp0voice"

rem Text-to-speech has its own environment: its pinned libraries differ from the editor's.
rem Everything (Python, venv, packages, cache, model) stays inside the voice folder.
set "UV_PYTHON_INSTALL_DIR=%CD%\python"
set "UV_CACHE_DIR=%CD%\.uv-cache"
set "UV_PYTHON_INSTALL_BIN=0"
set "UV_PYTHON_INSTALL_REGISTRY=0"
set "HF_HOME=%CD%\models\hf_cache"
set "UV=%CD%\tools\uv.exe"

if not exist "%UV%" (
    echo [1/5] Downloading uv...
    if not exist tools mkdir tools
    curl.exe -L --fail -o tools\uv.zip https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip || goto :fail
    tar.exe -xf tools\uv.zip -C tools || goto :fail
    del tools\uv.zip
)

echo [2/5] Creating a clean virtual environment with Python 3.11...
"%UV%" python install 3.11 || goto :fail
"%UV%" venv --clear .venv --python 3.11 --managed-python || goto :fail

echo [3/5] Installing PyTorch (CPU)...
"%UV%" pip install --python .venv\Scripts\python.exe torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu || goto :fail

echo [4/5] Installing libraries...
"%UV%" pip install --python .venv\Scripts\python.exe torch==2.6.0 torchaudio==2.6.0 "numpy<2" librosa==0.11.0 s3tokenizer transformers==5.2.0 diffusers==0.29.0 resemble-perth==1.0.1 conformer==0.3.2 safetensors==0.5.3 pyloudnorm omegaconf einops scipy "setuptools<81" huggingface_hub soundfile==0.14.0 silero-stress==1.5 || goto :fail
rem Chatterbox is pinned to one commit: the project is no longer maintained.
"%UV%" pip install --python .venv\Scripts\python.exe --no-deps https://github.com/resemble-ai/chatterbox/archive/cc812d31d4a9b05452a1b906b086f5417a4cbd4a.zip || goto :fail

echo [5/5] Downloading the voice model (several GB)...
".venv\Scripts\python.exe" voice_tts.py --download-models || goto :fail

echo.
echo Text-to-speech installed. Start the editor with run.bat
pause
exit /b 0

:fail
echo.
echo INSTALLATION FAILED. See the messages above, then run install_voice.bat again.
pause
exit /b 1
