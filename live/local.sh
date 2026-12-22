#!/usr/bin/env bash
# Launch FlashCUA completely locally on macOS (or Linux) against any
# OpenAI-compatible VLM server (oMLX, LM Studio, Ollama, llama.cpp, mlx-vlm).
# Zero Modal, vLLM, PyTorch, or CUDA dependencies.
#
# Usage:
#   live/local.sh                          # auto-detect VLM on http://127.0.0.1:8000/v1 (oMLX)
#   live/local.sh --open                   # also launch Live.app on macOS
#   live/local.sh --model Qwen4-35B-A3B-oQ4e-mtp --open
#   live/local.sh --base-url http://127.0.0.1:1234/v1 --model <id>
#   live/local.sh --build                  # force rebuild of live/net and Live.app
#
# Based on FlashCUA by Pranjal Aggarwal & Sean Welleck (CMU):
# https://github.com/Pranjal2041/flashcua
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OS="$(uname -s)"
FORCE_BUILD=0
OPEN_APP=0
SERVER_ARGS=()

for arg in "$@"; do
    case "$arg" in
        --build) FORCE_BUILD=1 ;;
        --open) OPEN_APP=1 ;;
        *) SERVER_ARGS+=("$arg") ;;
    esac
done

# Use full Xcode toolchain on macOS when xcode-select points at CommandLineTools
# (SwiftUI macros in Live.app require Xcode.app).
if [[ "$OS" == "Darwin" && -d "/Applications/Xcode.app/Contents/Developer" ]]; then
    if [[ "${DEVELOPER_DIR:-}" == "" ]]; then
        CUR_DEV="$(xcode-select -p 2>/dev/null || true)"
        if [[ "$CUR_DEV" == *"CommandLineTools"* || -z "$CUR_DEV" ]]; then
            export DEVELOPER_DIR="/Applications/Xcode.app/Contents/Developer"
        fi
    fi
fi

# 1. Build Rust QUIC transport (live/net)
EXT="so"
[[ "$OS" == "Darwin" ]] && EXT="dylib"
LIVENET_LIB="$ROOT/live/net/target/release/liblivenet.$EXT"
LIVENET_STATIC="$ROOT/live/net/target/release/liblivenet.a"

if [[ "$FORCE_BUILD" -eq 1 || ! -f "$LIVENET_LIB" || ! -f "$LIVENET_STATIC" ]]; then
    echo "[local] Building Rust transport (live/net)..."
    (cd "$ROOT/live/net" && CARGO_TARGET_DIR=target cargo build --release --locked)
fi

# 2. Build & bundle native macOS panel (live/mac/Live.app)
APP_BUNDLE="$ROOT/live/mac/Live.app"
if [[ "$OS" == "Darwin" && ( "$FORCE_BUILD" -eq 1 || ! -d "$APP_BUNDLE" ) ]]; then
    echo "[local] Building macOS Live.app..."
    (
        cd "$ROOT/live/mac"
        swift build -c release
        LIVE_SIGN_IDENTITY="${LIVE_SIGN_IDENTITY:--}" bash bundle.sh
    )
fi

# 3. Set up lightweight Python environment (.venv-local)
VENV="$ROOT/.venv-local"
if [[ ! -x "$VENV/bin/python" ]]; then
    echo "[local] Creating lightweight Python venv at $VENV..."
    if command -v uv >/dev/null 2>&1; then
        uv venv "$VENV" --python 3.12
        uv pip install --python "$VENV/bin/python" -r "$ROOT/live/requirements-local.txt"
    else
        python3 -m venv "$VENV"
        "$VENV/bin/python" -m pip install --upgrade pip
        "$VENV/bin/python" -m pip install -r "$ROOT/live/requirements-local.txt"
    fi
fi

# 4. Optionally open Live.app after server writes ~/live/endpoint.json
if [[ "$OS" == "Darwin" && "$OPEN_APP" -eq 1 ]]; then
    (
        sleep 1.0
        echo "[local] Launching $APP_BUNDLE..."
        open "$APP_BUNDLE"
    ) &
fi

export LIVENET="$LIVENET_LIB"
exec "$VENV/bin/python" "$ROOT/live/local_server.py" ${SERVER_ARGS[@]+"${SERVER_ARGS[@]}"}
