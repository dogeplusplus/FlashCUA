# Running FlashCUA Locally on macOS (Apple Silicon / oMLX / OpenAI-Compatible VLMs)

![FlashCUA Local macOS App, Menu Bar Controls, Multi-Line Floating Pill, and Local Pipeline](../docs/local/flashcua-local-overview.png?v=2)

Run FlashCUA **100% locally on a Mac** with **zero Modal, cloud GPU, vLLM, PyTorch, or CUDA dependencies**.

This local backend connects the native macOS Swift overlay (`live/mac/Live.app`) over localhost QUIC (`live/net`) to a lightweight Python bridge (`live/local_server.py`) that streams turns to any local OpenAI-compatible Vision-Language Model server — including **[oMLX](https://github.com/jundot/omlx)**, **LM Studio**, **Ollama**, **llama.cpp**, or **mlx-vlm**.

```
Live.app (Swift, macOS) ──QUIC 127.0.0.1:9000──▶ live/local_server.py ──HTTP SSE──▶ Local VLM (e.g. oMLX :8000)
```

> **Credits:** FlashCUA, its Real-Time Interaction Language (RIL), the Rust QUIC transport (`live/net`), the native macOS client (`live/mac`), and the system prompt (`live/prompt.txt`) were created by **Pranjal Aggarwal** and **Sean Welleck** at Carnegie Mellon University ([`Pranjal2041/flashcua`](https://github.com/Pranjal2041/flashcua), [blog post](https://cmu-l3.github.io/blog/2026/flashcua/)). This fork adds a local OpenAI-compatible backend (`live/local_server.py`, `live/local.sh`) and static-linking fix in `live/mac/Package.swift` so Mac users can run FlashCUA locally without Modal or NVIDIA GPUs.

---

## Prerequisites

- **Apple Silicon Mac** running **macOS 26+**
- **Xcode** (full `Xcode.app` is required for SwiftUI macros in `Live.app`; `live/local.sh` auto-detects `/Applications/Xcode.app/Contents/Developer` even if `xcode-select` points at Command Line Tools)
- **Rust / Cargo** (stable toolchain)
- **Python 3.12+** (and optionally [`uv`](https://docs.astral.sh/uv/) for instant venv creation)
- A local **OpenAI-compatible VLM server** running on your Mac (e.g., **oMLX** on `http://127.0.0.1:8000/v1`)

### Recommended local models (for oMLX / MLX)

FlashCUA's prompt and RIL format work best with the same VLM families evaluated in the paper:
- **Muse Glimmer 1.5 30B** (e.g. `Muse-Glimmer-1.5-30B-oQ4e` + `Muse-Glimmer-1.5-30B-assistant` draft model in oMLX/Splash)
- **Qwen4-35B-A3B** (e.g. `Qwen4-35B-A3B-oQ4e-mtp` in oMLX)
- Any strong vision-language model exposed via `/v1/chat/completions` with image support

---

## Quickstart

Start your local VLM server (for oMLX, make sure it is listening on `http://127.0.0.1:8000`), then build once:

```bash
live/local.sh --build --open
```

Once built, **`live/mac/Live.app` is self-contained** — you can double-click it directly (or copy it to `/Applications/FlashCUA.app` and launch it from Spotlight just like `oMLX.app`) with **no terminal or shell script needed**:
- `FlashCUA.app` automatically cleans up any stale backend process, starts/stops `local_server.py` in the background, and shows a **FlashCUA icon in the macOS menu bar** (plus an in-pill settings button when active).
- Open **Provider & Settings… (`⌘,`)** to switch between 1-click presets (**oMLX**, **LM Studio**, **Ollama**, **OpenRouter**, **OpenAI**) or any custom OpenAI-compatible endpoint + API key, test the connection, and pick a model.
- Toggle **Parakeet MLX** vs **macOS Built-in** voice (**`⌥Space`** pauses/resumes voice globally), open the **Thinking Drawer (`⌘D`)** with live `model · TTFT · tok/s · cached%` telemetry, switch **Control Mode** (**Background: `AXPress` + Cursor Snap-Back** vs **Drive**), toggle **Thinking / Batch / Creative** modes, view the server log (`~/Library/Logs/FlashCUA-local.log`), or quit cleanly.

![FlashCUA Live Thinking Drawer Side Panel](../docs/local/flashcua-thinking-drawer.png)

### macOS Permissions

The first time `Live.app` opens, macOS will prompt for:
- **Screen Recording** (so FlashCUA can see your display)
- **Accessibility** (so FlashCUA can click and type)

Grant both in **System Settings → Privacy & Security** — the Accessibility warning clears automatically once granted. To avoid macOS resetting permissions after future rebuilds, create a free local **Code Signing** certificate named **`FlashCUA Local`** in **Keychain Access → Certificate Assistant → Create a Certificate…** (`live/mac/bundle.sh` picks it up automatically). If you are using ad-hoc signing and see a stale toggle, reset TCC once:
```bash
tccutil reset Accessibility dev.openlive.mac
```

### Using the floating panel

- **Type** an instruction into the pill and press **Return**.
- Press **Escape** at any time — or simply **move your physical mouse** while FlashCUA is driving the cursor — to immediately stop/yield and release any held keys or mouse buttons.
- Press **`⌥Space`** globally to pause or resume voice listening.
- Hover over the pill and click **×** to pause; click **×** again while paused to quit.
- For **high-accuracy low-latency local voice (Parakeet MLX)** (~50–60 ms transcription on Apple Silicon):
  ```bash
  uv pip install --python .venv-local/bin/python parakeet-mlx
  live/local.sh --asr parakeet --open
  ```
  *(Make sure macOS recognizer override is not set: `defaults delete dev.openlive.mac voice 2>/dev/null || true`.)*
- Or for **Apple's built-in on-device recognizer** (zero extra RAM/downloads):
  ```bash
  defaults write "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' live/mac/Info.plist)" voice mac
  ```

---

## Using Other Local Backends or Models

All extra flags passed to `live/local.sh` are forwarded directly to `live/local_server.py`:

```bash
# Pick a specific oMLX model
live/local.sh --model Qwen4-35B-A3B-oQ4e-mtp --open

# LM Studio (default port 1234)
live/local.sh --base-url http://127.0.0.1:1234/v1 --model <model-id> --open

# Ollama (default port 11434)
live/local.sh --base-url http://127.0.0.1:11434/v1 --model <model-id> --open

# llama.cpp server (default port 8080)
live/local.sh --base-url http://127.0.0.1:8080/v1 --model <model-id> --open

# Force rebuild of Rust transport + Live.app after pulling updates
live/local.sh --build --open
```

### Useful `live/local_server.py` flags

| Flag | Default | Description |
| --- | --- | --- |
| `--base-url` | `http://127.0.0.1:8000/v1` | OpenAI-compatible API base URL (`FLASHCUA_BASE_URL`) |
| `--model` | auto-detect | Model ID (`FLASHCUA_MODEL`); auto-picks first VLM from `/models` |
| `--thinking` | `auto` | `auto` (`low` for Qwen4/Glimmer, `medium` with `--creative`, `off` otherwise), `off`, `low`, `medium`, or `high` |
| `--coords` | `auto` | `auto` (`1280x736`→`1279,735` for Qwen4; `0..999` for Glimmer/others), `1000`, `qwen4`, or `WxH` |
| `--batch` | *(off)* | Allow chaining multiple RIL events with `>` in one turn (`one=False`) |
| `--creative` | *(off)* | Enables `--batch`, spatial planning in thoughts, and `medium` thinking (for drawing/canvas tasks) |
| `--max-images` | `8` | Max immutable screenshots kept in context before batch-collapsing older ones to `GONE` |
| `--max-turns` | `40` | Max conversation turns retained before batch-trimming down to half |
| `--small` | `448x308` | Downscaled resolution for fallback thumbnails |
| `--jpeg-quality` | `90` | JPEG quality for screenshots sent to the local VLM |
| `--settle-ms` | `450` | Wait this many ms after an action and require a post-settle frame so UI/game animations finish |
| `--port` | `9000` | Local QUIC/TCP rendezvous port (`LIVE_PORT`) |
| `--asr` | `none` | Local server-side ASR: `none`, `parakeet` (`parakeet-mlx`), or `openai` (`/v1/audio/transcriptions`) |
| `--asr-model` | auto | ASR model ID (`mlx-community/parakeet-tdt-0.6b-v2` for Parakeet, `whisper-1` for OpenAI) |
| `--asr-silence-ms` | `550` | End-of-sentence silence cutoff in ms (extends to `1200 ms` on incomplete clauses) |
| `--prime` | *(off)* | Opt-in speech-triggered vision KV-cache priming (best on fast sub-1s models) |
| `--debug` | *(off)* | Log model thinking traces to the server log (or toggle live with `touch ~/live/debug`) |
| `--max-log-mb` | `5.0` | Max size in MB for redirected server log files before trimming oldest lines in place |
| `--log-dir` | *(off)* | Directory to save session JSON logs |

---

## Performance & Tradeoffs vs. B300 Cloud Setup

- **What you keep:** Native macOS `Live.app` overlay, real-time streaming RIL execution (typing/clicking as tokens arrive), Escape-to-interrupt, local macOS voice input, on-screen annotations (`point!`, `mark!`, `arrow!`, `note!`), and your local backend's KV prefix caching + speculative decoding.
- **What differs from the paper's B300 setup:** The paper uses a patched vLLM engine on NVIDIA B300s with custom NVFP4/MTP CUDA kernels and background vision prefill to reach ~100–219 ms/turn. Local Apple Silicon latency depends on your chip's vision prefill + decode speed (typically ~0.5–3 s per cached turn on M-series Macs). Keeping `--thinking off` and lowering `Live.app`'s capture size (e.g. `live/mac/.build/release/Live app --size 960x544`) can noticeably speed up vision prefill.
