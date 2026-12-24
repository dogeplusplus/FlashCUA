> **Local macOS / Apple Silicon fork:** This fork of [Pranjal2041/flashcua](https://github.com/Pranjal2041/flashcua) adds a **100% local macOS app & OpenAI-compatible VLM backend** with **zero Modal, vLLM, PyTorch, or CUDA dependencies** — tested on Apple Silicon with **oMLX** (`Qwen4-35B-A3B`, `Muse-Glimmer-1.5-30B`) and **Parakeet MLX** local voice recognition (~60 ms). See the **[Local macOS Guide](live/LOCAL.md)** to get started. All credit for FlashCUA, RIL, the Rust QUIC transport, and the macOS client goes to the original authors below.

![FlashCUA Local macOS App, Menu Bar Controls, Multi-Line Floating Pill, and Local Pipeline](docs/local/flashcua-local-overview.png?v=2)

### What's added in this local macOS fork

- **Standalone `FlashCUA.app` ([LocalBridge.swift](live/mac/Sources/Live/LocalBridge.swift), [SettingsWindow.swift](live/mac/Sources/Live/SettingsWindow.swift), [bundle.sh](live/mac/bundle.sh)):** Launches, auto-cleans orphans, and stops the local backend automatically — copy it to `/Applications` and boot it like `oMLX.app`, with FlashCUA's icon, local `FlashCUA Local` code-signing support (so Accessibility persists across rebuilds), an in-pill & menu bar settings menu, and a **Provider & Settings (`⌘,`)** window with 1-click presets (**oMLX**, **LM Studio**, **Ollama**, **OpenRouter**, **OpenAI**), optional API key, and live model discovery.
- **Live Thinking Drawer (`⌘D`, [DebugDrawer.swift](live/mac/Sources/Live/DebugDrawer.swift)):** Non-activating floating side panel that streams `reasoning_content` / `<think>` deltas word-by-word alongside a live telemetry bar (`model · TTFT · tok/s · cached%`) and immediate `reading screen…` status — automatically excluded from `ScreenCaptureKit` (the VLM never sees it) and click-through while the agent works.
- **OpenAI-compatible VLM backend ([live/local_server.py](live/local_server.py)):** Works with **oMLX**, **LM Studio**, **Ollama**, **llama.cpp**, and cloud OpenAI-compatible endpoints; calibrated auto-coords (`1280×736 → (1279, 735)` for Qwen4 at ~1.1 px error, `0..999` for Glimmer/others at ~0.8 px error); immutable KV-cache prefix with batch image/turn compaction; 3-turn stuck-loop auto-detector; post-action settle window (`450 ms`); prompt-injection guard; opt-in `--prime`; per-task metrics; and auto-capped 5 MB server logs.
- **Low-latency local voice ([live/local_asr.py](live/local_asr.py)):** Optional **Parakeet MLX** (`~60 ms` transcription, works with *any* VLM provider on Apple Silicon) with smart punctuation/conjunction-aware endpointing and global **`⌥Space`** pause/resume, or generic `/v1/audio/transcriptions`, or Apple's built-in on-device speech recognizer.
- **Smart desktop control & UI ([App.swift](live/mac/Sources/Live/App.swift), [Hands.swift](live/mac/Sources/Live/Hands.swift)):** Live **Background (`AXPress` + Cursor Snap-Back)** vs **Drive** mode toggle, **instant physical-mouse takeover yield** (wiggle your mouse to pause immediately), native `NSTextView` multi-line floating pill (fixed `430 pt` width, smooth vertical growth), `path!X1,Y1,X2,Y2,...` smooth polyline drags, optional `--batch` chained RIL actions (`>`), and automatic Accessibility permission detection.

![FlashCUA Live Thinking Drawer Side Panel](docs/local/flashcua-thinking-drawer.png)

---

<div align="center">
  <h1>FlashCUA</h1>
  <p><strong>Real-time computer use with open‑source VLMs</strong></p>
  <p>
    <a href="https://x.com/PranjalAggarw16">Pranjal Aggarwal</a> &nbsp;·&nbsp;
    <a href="https://wellecks.com">Sean Welleck</a><br>
    Carnegie Mellon University
  </p>
  <p>
    <a href="https://cmu-l3.github.io/blog/2026/flashcua/"><img src="https://img.shields.io/badge/Blog-C84124?style=for-the-badge" alt="Blog"></a>
    <a href="#demos"><img src="https://img.shields.io/badge/Demos-2563EB?style=for-the-badge" alt="Demos"></a>
    <a href="#quickstart"><img src="https://img.shields.io/badge/Quickstart-0F766E?style=for-the-badge" alt="Quickstart"></a>
    <a href="live/README.md"><img src="https://img.shields.io/badge/Docs-414856?style=for-the-badge" alt="Live guide"></a>
  </p>
</div>

Give FlashCUA a typed or spoken instruction. A vision-language model reads your screen and streams clicks and keystrokes back to your desktop.

On Click Grid, the [time from screen capture to click](https://cmu-l3.github.io/blog/2026/flashcua/#results-models) was **~100&nbsp;ms** with **Qwen4-35B-A3B** on one B300 and **~114&nbsp;ms** with **DeepSeek-V4.1-Flash-1214** on four B300s. We used both models without additional training.

## Demos

Watch FlashCUA and Skydive side by side.

<table>
  <tr>
    <td align="center" width="33%"><a href="https://cmu-l3.github.io/blog/2026/flashcua/#qual-flights"><img src="docs/demos/flights.jpg" width="300" alt="Find a flight from Pittsburgh to New York"><br><strong>▶ Google Flights</strong></a><br><sub>Qwen4</sub></td>
    <td align="center" width="33%"><a href="https://cmu-l3.github.io/blog/2026/flashcua/#qual-robot"><img src="docs/demos/robot.jpg" width="300" alt="Use a pair of robot arms to pick up a cup"><br><strong>▶ Real Robot</strong></a><br><sub>DeepSeek</sub></td>
    <td align="center" width="33%"><a href="https://cmu-l3.github.io/blog/2026/flashcua/#qual-mona-lisa"><img src="docs/demos/mona-lisa.jpg" width="300" alt="Paint the Mona Lisa from a reference"><br><strong>▶ Paint Mona Lisa</strong></a><br><sub>DeepSeek</sub></td>
  </tr>
  <tr>
    <td align="center" width="33%"><a href="https://cmu-l3.github.io/blog/2026/flashcua/#qual-doom"><img src="docs/demos/doom.jpg" width="300" alt="Play DOOM in real time"><br><strong>▶ Play DOOM</strong></a><br><sub>DeepSeek</sub></td>
    <td align="center" width="33%"><a href="https://cmu-l3.github.io/blog/2026/flashcua/#qual-aim"><img src="docs/demos/aim.jpg" width="300" alt="Click 30 targets in Human Benchmark Aim Trainer"><br><strong>▶ Aim Trainer</strong></a><br><sub>Qwen4</sub></td>
    <td align="center" width="33%"><a href="https://cmu-l3.github.io/blog/2026/flashcua/#qual-story"><img src="docs/demos/story.jpg" width="300" alt="Write a 2,000-word story in Google Docs"><br><strong>▶ Write a Story</strong></a><br><sub>Qwen4</sub></td>
  </tr>
</table>

## Quickstart

### Build and check the source

Try a click on a private virtual desktop. This uses the real client, transport and session loop with scripted model replies. You can run it without a GPU, weights or cloud credentials.

Use Linux x86-64 with Python 3.12, Git, Bash, a C compiler, current stable Rust with Cargo, `Xvfb`, `xvfb-run` and `xauth`.

```bash
git clone https://github.com/Pranjal2041/FlashCUA.git
cd FlashCUA
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.0
python -m pip install -r tools/requirements-test.txt

live/net/build.sh
python tools/check_desktop.py --out .build/demo
```

All profiles should click the green stripe at **`(511, 413)`**. Open `.build/demo/qwen4/index.html` in a browser to inspect the frames and actions. Use a new output directory for each run, or omit `--out` to discard the reports.

### Run Qwen4 on a live desktop

[Set up Modal and the model volume](live/README.md#set-up-the-server) first. You need B300 access and the Qwen4 NVFP4 weights, tokenizer and compatible processor in the `rt-vllm-models` volume. You supply these files separately.

**This launches a paid GPU.** Live can operate your desktop and saves screenshots and prompts by default. Use an isolated desktop on a trusted network and read the [privacy and deployment notes](live/README.md#privacy-and-deployment) before connecting.

```bash
# Start one B300 with typed input and a 20-minute idle timeout.
N=1 HOURS=1 IDLE=20 GPU=B300 LIVE_ASR=0 LIVE_MODEL=qwen4 live/serve.sh
```

Keep that terminal open. Once the server is ready, run a request from another terminal in the same checkout. This example gives the model its own virtual X11 display.

```bash
source .venv/bin/activate
python live/cli.py run "Click the center of the screen, then finish." \
  --xvfb 1280x736 --timeout 30
```

For the floating **Live** panel, follow the [macOS build and connection instructions](live/README.md#macos). Type a request and press Return. Press Escape to interrupt an action. The [Live guide](live/README.md) also covers voice input, screen size and session playback.

When finished, run `live/serve.sh stop`. The server runs detached and can keep billing after you close the terminal.

### Run Qwen4 on your own GPU

[live/local.sh](live/local.sh) runs the live server on a Linux machine with its own GPU, without Modal or vLLM. The model runs in a [ninfer](https://github.com/Neroued/ninfer) server, which must be built from a fork for now. It has been tested on one RTX 5090. [Setup and differences](live/README.md#run-locally-with-ninfer).

## How it works

A click is just `«click!511,413»` in FlashCUA’s real-time interaction language (RIL). For longer actions such as `«type!"Hello">key!return»`, the client can start typing **Hello** while the model is still generating the rest of the command.

| Stage | What happens |
| --- | --- |
| [Capture and upload](live/net/) | The client keeps a QUIC connection open. [Linux](live/cli.py) sends changed tiles and [macOS](live/mac/Sources/Live/Video.swift) can stream HEVC video. |
| [Read the screen](live/session.py) | A [patched vLLM engine](live/vllm.patch) can process a frame before the instruction arrives. Live uses gaps between turns to [compact older screenshots](live/README.md#context-and-timing). |
| [Decode](q4/kern/) | Qwen4 proposes up to five tokens with multi-token prediction. A custom CUDA kernel checks the draft alongside the current token in one pass. |
| Execute | The [Python](live/ril.py) and [Swift](live/mac/Sources/Live/Ril.swift) parsers emit text as it arrives and dispatch each complete action. |

Read the [engineering walkthrough](https://cmu-l3.github.io/blog/2026/flashcua/#efficient-kernels) or follow the [developer guide](docs/development.md) to rebuild the vLLM patches, compile the CUDA kernels and run the tests.

## Models and results

[![FlashCUA and Skydive playing Human Benchmark Aim Trainer side by side at normal speed](docs/aim-trainer.gif)](https://cmu-l3.github.io/blog/2026/flashcua/#qual-aim)

**Aim Trainer at 1× speed.** Across 30 targets, FlashCUA averaged **219 ms per target** with Qwen4, compared with **504 ms** for Skydive. The next target appears only after a hit, so the [game clock](https://cmu-l3.github.io/blog/2026/flashcua/#results-reaction) also includes the wait for the browser to draw it and the client to capture it.

Each [Aim Trainer time](https://cmu-l3.github.io/blog/2026/flashcua/#results-reaction) is an average over 30 targets. Use `LIVE_MODEL` to select a [serving profile](live/README.md#profiles).

| Model | Time per target | `LIVE_MODEL` | GPUs per worker |
| --- | ---: | --- | --- |
| [Qwen4-35B-A3B](q4/) | **219&nbsp;ms** | `qwen4` | 1 × B300 or B200 |
| [DeepSeek-V4.1-Flash-1214](deepseek/) | 225&nbsp;ms | `deepseek` | 4 × B300 by default |
| [Inkling 2 Small](inkling/) | 235&nbsp;ms | `inkling` | 2 × B300 |
| [Muse Glimmer 1.5 30B](glimmer/) | 383&nbsp;ms | `glimmer` | 1 × B300 |

Inkling can place clicks [about 40 pixels above or below the target](https://cmu-l3.github.io/blog/2026/flashcua/#limitations). The quickstart tests coordinate mapping with fixed replies. It cannot measure how accurately a model picks a target.

## Citation

If you use FlashCUA in your research, please cite the [blog post](https://cmu-l3.github.io/blog/2026/flashcua/).

```bibtex
@misc{aggarwal2026flashcua,
  title  = {{FlashCUA}: Turning Open-Source {VLMs} into Real-Time Computer-Use},
  author = {Aggarwal, Pranjal and Welleck, Sean},
  year   = {2026},
  url    = {https://cmu-l3.github.io/blog/2026/flashcua/}
}
```

## License

FlashCUA is licensed under the [Apache License, Version 2.0](LICENSE). Third-party code and separately distributed model weights retain their own licenses. See [NOTICE](NOTICE) for third-party credits and license files.
