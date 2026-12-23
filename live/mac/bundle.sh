#!/usr/bin/env bash
# Build Live.app from the release binary. Set LIVE_SIGN_IDENTITY=- for an ad hoc build.
set -euo pipefail
cd "$(dirname "$0")"
root="$(cd ../.. && pwd)"
test -x .build/release/Live || { echo 'First run swift build -c release' >&2; exit 1; }
identity="${LIVE_SIGN_IDENTITY:-}"
if [[ -z "$identity" ]]; then
    identity="$(security find-identity -v -p codesigning | awk '/Apple Development|Developer ID Application|FlashCUA Local/ && !id {id=$2} END {print id}')"
fi
stage="$(mktemp -d .bundle.XXXXXXXX)"
trap 'rm -rf "$stage"' EXIT
app="$stage/Live.app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp Info.plist "$app/Contents/"
cp .build/release/Live "$app/Contents/MacOS/Live"

# Generate AppIcon.icns from FlashCUA's official two-circle brand mark
# (coral #ff5a36 + dark #141418 from https://cmu-l3.github.io/blog/2026/flashcua/).
py="$root/.venv-local/bin/python"
if [[ -x "$py" ]] && command -v iconutil >/dev/null 2>&1; then
    iconset="$stage/AppIcon.iconset"
    mkdir -p "$iconset"
    "$py" - "$iconset" <<'PY'
import sys
from pathlib import Path
from PIL import Image, ImageDraw

out = Path(sys.argv[1])

def render(size: int) -> Image.Image:
    # Render at 4x for crisp antialiasing
    s = size * 4
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pad = int(s * 0.08)
    radius = int(s * 0.22)
    # Soft off-white macOS squircle background
    d.rounded_rectangle([pad, pad, s - pad, s - pad], radius=radius, fill=(248, 248, 250, 255), outline=(220, 220, 226, 255), width=max(2, s // 128))
    # Official FlashCUA two-circle mark scaled from 32x32 viewBox:
    # circle 1: cx=12, cy=16, r=6, fill=#ff5a36
    # circle 2: cx=22, cy=16, r=4.5, fill=#141418
    def circle(cx, cy, r, color):
        x, y, rad = cx / 32.0 * s, cy / 32.0 * s, r / 32.0 * s
        d.ellipse([x - rad, y - rad, x + rad, y + rad], fill=color)
    circle(12.2, 16.0, 5.8, (255, 90, 54, 255))
    circle(21.8, 16.0, 4.4, (20, 20, 24, 255))
    return img.resize((size, size), Image.Resampling.LANCZOS)

for sz in (16, 32, 128, 256, 512):
    render(sz).save(out / f"icon_{sz}x{sz}.png")
    render(sz * 2).save(out / f"icon_{sz}x{sz}@2x.png")
PY
    iconutil -c icns "$iconset" -o "$app/Contents/Resources/AppIcon.icns"
fi

# Bundle local_config.json so Live.app can auto-launch local_server.py
# without needing a shell script or terminal (even if copied to /Applications).
if [[ -x "$py" && -f "$root/live/net/target/release/liblivenet.dylib" ]]; then
    default_asr="mac"
    if "$py" -c "import parakeet_mlx" >/dev/null 2>&1; then
        default_asr="parakeet"
    fi
    "$py" - "$app/Contents/Resources/local_config.json" "$root" "$py" "$root/live/net/target/release/liblivenet.dylib" "${FLASHCUA_BASE_URL:-http://127.0.0.1:8000/v1}" "${FLASHCUA_MODEL:-}" "$default_asr" <<'PY'
import json, sys
out, repo, py, livenet, base_url, model, asr = sys.argv[1:8]
cfg = {
    "repo": repo,
    "python": py,
    "livenet": livenet,
    "base_url": base_url,
    "default_model": model or None,
    "default_asr": asr,
}
with open(out, "w") as f:
    json.dump(cfg, f, indent=2)
PY
fi

plutil -lint "$app/Contents/Info.plist"
codesign --force --sign "${identity:--}" "$app"
codesign --verify --strict "$app"
rm -rf Live.app
mv "$app" Live.app
