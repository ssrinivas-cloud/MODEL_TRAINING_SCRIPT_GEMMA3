#!/bin/bash
set -e

PYTHON_VER="3.13.0"
PYTORCH="2.11.0"
CUDA="13.0"
FLASH_ATTN="2.8.3"
FA_RELEASE="v0.9.4"

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --pytorch) PYTORCH="$2"; shift 2 ;;
        --cuda) CUDA="$2"; shift 2 ;;
        --flash_attn) FLASH_ATTN="$2"; shift 2 ;;
        --fa_release) FA_RELEASE="$2"; shift 2 ;;
        --python) PYTHON_VER="$2"; shift 2 ;;
        *) echo "[ERROR] Unknown parameter: $1"; exit 1 ;;
    esac
done

echo "[*] Configuration -> Python: $PYTHON_VER | PyTorch: $PYTORCH | CUDA: $CUDA | Flash Attention: $FLASH_ATTN"

echo -e "\n[*] Installing dependencies required to build Python..."
export DEBIAN_FRONTEND=noninteractive
sudo apt-get update -y
sudo apt-get install -y make build-essential libssl-dev zlib1g-dev \
libbz2-dev libreadline-dev libsqlite3-dev wget curl llvm \
libncursesw5-dev xz-utils tk-dev libffi-dev liblzma-dev git

if [ ! -d "$HOME/.pyenv" ]; then
    echo -e "\n[*] Installing pyenv..."
    curl https://pyenv.run | bash
else
    echo -e "\n[*] pyenv already installed. Updating..."
    cd "$HOME/.pyenv" && git pull && cd - > /dev/null
fi

export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init -)"

if ! grep -q 'pyenv init' ~/.bashrc; then
    echo -e "\n[*] Adding pyenv to ~/.bashrc..."
    echo 'export PYENV_ROOT="$HOME/.pyenv"' >> ~/.bashrc
    echo 'export PATH="$PYENV_ROOT/bin:$PATH"' >> ~/.bashrc
    echo 'eval "$(pyenv init -)"' >> ~/.bashrc
fi

echo -e "\n[*] Installing Python $PYTHON_VER via pyenv (This may take a few minutes to compile)..."
pyenv install -s "$PYTHON_VER"

echo "[*] Setting Python $PYTHON_VER as global default..."
pyenv global "$PYTHON_VER"
pyenv rehash

PYTHON_CMD="python"
CURRENT_PY=$($PYTHON_CMD --version)
echo "[+] Active Python version: $CURRENT_PY"

$PYTHON_CMD -m pip install --upgrade pip

CUDA_CLEAN="${CUDA//./}"
TORCH_MM=$(echo "$PYTORCH" | cut -d. -f1,2)
PY_SUFFIX=$($PYTHON_CMD -c 'import sys; print(f"{sys.version_info.major}{sys.version_info.minor}")')

WHEEL_FILENAME="flash_attn-${FLASH_ATTN}+cu${CUDA_CLEAN}torch${TORCH_MM}-cp${PY_SUFFIX}-cp${PY_SUFFIX}-linux_x86_64.whl"
FA_URL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/${FA_RELEASE}/${WHEEL_FILENAME}"
TORCH_INDEX="https://download.pytorch.org/whl/cu${CUDA_CLEAN}"

echo -e "\n[*] Constructed Flash Attention URL: $FA_URL"

echo -e "\n[*] Installing PyTorch $PYTORCH (CUDA $CUDA)..."
$PYTHON_CMD -m pip install -U --no-cache-dir "torch==$PYTORCH" --index-url "$TORCH_INDEX"

echo "[*] Running CUDA Sanity Check..."
if ! $PYTHON_CMD -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "[ERROR] CUDA Sanity Check Failed! Missing GPU support."
    exit 1
fi
echo "[+] CUDA is available."

echo -e "\n[*] Installing ML Dependencies..."
ML_DEPS="tensorboard transformers datasets accelerate evaluate bitsandbytes trl peft protobuf sentencepiece pillow einops ninja"
$PYTHON_CMD -m pip install -U --no-cache-dir $ML_DEPS --extra-index-url "$TORCH_INDEX"

echo -e "\n[*] Downloading Flash Attention wheel..."
if ! wget --show-progress "$FA_URL" -O "$WHEEL_FILENAME"; then
    echo "[ERROR] Failed to download Flash Attention wheel."
    exit 1
fi

echo "[*] Installing Flash Attention $FLASH_ATTN..."
$PYTHON_CMD -m pip install -U --force-reinstall --no-deps --no-cache-dir "$WHEEL_FILENAME"

if [[ -f "$WHEEL_FILENAME" ]]; then
    rm "$WHEEL_FILENAME"
fi

echo "[+] Flash Attention installed successfully."

if [[ -n "$HF_TOKEN" ]]; then
    echo -e "\n[*] Logging into Hugging Face Hub..."
    if ! $PYTHON_CMD -m huggingface_hub.cli login --token "$HF_TOKEN"; then
        echo "[WARNING] Hugging Face login failed."
    else
        echo "[+] Logged in successfully."
    fi
fi
exec bash
