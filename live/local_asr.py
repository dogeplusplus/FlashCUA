"""Local streaming/VAD speech recognition for FlashCUA (Parakeet MLX or OpenAI-compatible ASR).

Consumes raw 16 kHz mono Int16 PCM packets from Live.app (wire.AUDIO), detects
utterances with a low-latency adaptive energy VAD + pre-roll buffer, streams
partial word deltas (wire.LOG {"words": ...}), and emits finalized sentences
(wire.LOG {"heard": ...}) directly into LocalSession.
"""
from __future__ import annotations

import collections
import concurrent.futures
import io
import queue
import struct
import threading
import time
import wave
from typing import Callable

import httpx
import numpy as np

SAMPLE_RATE = 16000


def parse_audio_packet(b: bytes) -> tuple[int, float, np.ndarray]:
    """Parse wire.AUDIO packet: u32 seq, f64 timestamp_ms, int16 little-endian PCM."""
    if len(b) < 12:
        return 0, 0.0, np.empty(0, dtype=np.float32)
    seq, t_ms = struct.unpack_from("<Id", b, 0)
    pcm = np.frombuffer(b, dtype=np.int16, offset=12).astype(np.float32) / 32768.0
    return seq, t_ms, pcm


def pcm_to_wav_bytes(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode float32 [-1, 1] mono audio as in-memory 16-bit WAV."""
    clipped = np.clip(audio, -1.0, 1.0)
    int16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16.tobytes())
    return buf.getvalue()


class ParakeetBackend:
    """Fast local Apple Silicon ASR powered by parakeet-mlx (pinned to one MLX thread)."""

    def __init__(self, model_id: str = "mlx-community/parakeet-tdt-0.6b-v2"):
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="parakeet-mlx")
        self._pool.submit(self._load, model_id).result()

    def _load(self, model_id: str) -> None:
        import mlx.core as mx
        import parakeet_mlx
        from parakeet_mlx.audio import get_logmel

        self.mx = mx
        self.get_logmel = get_logmel
        t0 = time.perf_counter()
        print(f"[asr] loading Parakeet MLX model {model_id}...", flush=True)
        self.model = parakeet_mlx.from_pretrained(model_id)
        warm = mx.array(np.zeros(SAMPLE_RATE, dtype=np.float32))
        _ = self.model.generate(self.get_logmel(warm, self.model.preprocessor_config))
        print(f"[asr] Parakeet MLX ready in {(time.perf_counter() - t0) * 1e3:.0f} ms", flush=True)

    def _transcribe_on_thread(self, audio: np.ndarray) -> str:
        mel = self.get_logmel(self.mx.array(audio, dtype=self.mx.float32), self.model.preprocessor_config)
        res = self.model.generate(mel)
        return (res[0].text if res else "").strip()

    def transcribe(self, audio: np.ndarray) -> str:
        if len(audio) < int(SAMPLE_RATE * 0.12):
            return ""
        return self._pool.submit(self._transcribe_on_thread, audio).result()


class OpenAIASRBackend:
    """Generic local OpenAI-compatible /v1/audio/transcriptions backend (oMLX, whisper.cpp, etc.)."""

    def __init__(self, url: str, model: str = "whisper-1", api_key: str = "local"):
        self.url = url
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = httpx.Client(timeout=30.0)
        print(f"[asr] OpenAI-compatible ASR ready -> {url} (model={model})", flush=True)

    def transcribe(self, audio: np.ndarray) -> str:
        if len(audio) < int(SAMPLE_RATE * 0.15):
            return ""
        wav = pcm_to_wav_bytes(audio)
        r = self.client.post(
            self.url,
            headers=self.headers,
            data={"model": self.model},
            files={"file": ("speech.wav", wav, "audio/wav")},
        )
        r.raise_for_status()
        data = r.json()
        return (data.get("text") or "").strip()


class LocalASRWorker:
    """Threaded adaptive-VAD + ASR worker that feeds partial words and final sentences."""

    def __init__(
        self,
        backend: ParakeetBackend | OpenAIASRBackend,
        on_words: Callable[[str], None],
        on_sentence: Callable[[str, float, float], None],
        on_speech_start: Callable[[], None] | None = None,
        silence_ms: float = 550.0,
        incomplete_silence_ms: float = 1200.0,
        partial_interval_ms: float = 320.0,
        max_utterance_s: float = 20.0,
    ):
        self.backend = backend
        self.on_words = on_words
        self.on_sentence = on_sentence
        self.on_speech_start = on_speech_start
        self.silence_ms = silence_ms
        self.incomplete_silence_ms = max(silence_ms, incomplete_silence_ms)
        self.partial_interval_ms = partial_interval_ms
        self.max_samples = int(max_utterance_s * SAMPLE_RATE)

        self._q: queue.Queue[tuple[float, np.ndarray] | None] = queue.Queue()
        self._stop = threading.Event()
        self._reset_flag = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def reset(self) -> None:
        """Discard any in-progress utterance buffer (e.g. when the user hits Stop/Esc)."""
        self._reset_flag.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def push(self, raw_packet: bytes) -> None:
        _, t_ms, pcm = parse_audio_packet(raw_packet)
        if len(pcm):
            self._q.put((t_ms, pcm))

    def close(self) -> None:
        self._stop.set()
        self._q.put(None)

    def _run(self) -> None:
        # Adaptive noise floor in dBFS + 300ms pre-roll ring buffer so initial syllables aren't clipped
        preroll: collections.deque[np.ndarray] = collections.deque()
        preroll_samples = 0
        preroll_max = int(0.30 * SAMPLE_RATE)

        floor_db = -60.0
        talking = False
        loud_ms = 0.0
        silent_ms = 0.0
        last_sound_t = 0.0
        last_partial_at = 0.0
        sent_prefix = ""
        last_partial = ""
        utt: list[np.ndarray] = []
        utt_samples = 0

        # Trailing words that strongly indicate the speaker paused mid-thought.
        _INCOMPLETE_TAIL = {
            "and", "or", "but", "then", "so", "to", "for", "with", "in", "on",
            "at", "of", "the", "a", "an", "that", "which", "if", "when", "into",
        }

        def looks_incomplete(text: str) -> bool:
            s = text.strip()
            if not s:
                return False
            if s.endswith((",", "-", "—", ":")):
                return True
            last_word = s.rstrip(".?!").split()[-1].lower() if s.rstrip(".?!").split() else ""
            if last_word in _INCOMPLETE_TAIL:
                return True
            # Parakeet TDT emits terminal punctuation when a sentence is complete.
            return not s.endswith((".", "?", "!"))

        def finalize(t_end: float) -> None:
            nonlocal talking, loud_ms, silent_ms, sent_prefix, last_partial, utt, utt_samples
            if not utt:
                talking = False
                return
            audio = np.concatenate(utt)
            utt, utt_samples = [], 0
            talking = False
            loud_ms = 0.0
            silent_ms = 0.0
            sent_prefix = ""
            last_partial = ""
            if len(audio) < int(0.20 * SAMPLE_RATE):
                return
            t0 = time.perf_counter()
            try:
                text = self.backend.transcribe(audio)
            except Exception as e:
                print(f"[asr] transcribe error: {e}", flush=True)
                return
            took = (time.perf_counter() - t0) * 1e3
            if text:
                print(f"[asr] ({took:.0f}ms, {len(audio)/SAMPLE_RATE:.1f}s) {text!r}", flush=True)
                self.on_sentence(text, last_sound_t or t_end, t_end)

        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.1)
            except queue.Empty:
                # If mic paused mid-utterance, flush after silence_ms
                if talking and silent_ms >= self.silence_ms:
                    finalize(last_sound_t)
                continue
            if item is None:
                break
            if self._reset_flag.is_set():
                self._reset_flag.clear()
                talking = False
                loud_ms = 0.0
                silent_ms = 0.0
                sent_prefix = ""
                last_partial = ""
                utt, utt_samples = [], 0
                preroll.clear()
                preroll_samples = 0
                continue

            t_ms, pcm = item
            dur_ms = (len(pcm) / SAMPLE_RATE) * 1e3
            rms = float(np.sqrt(np.mean(pcm * pcm) + 1e-12))
            db = 20.0 * np.log10(rms + 1e-12)
            # Match Ears.swift's asymmetric room-noise tracker: drop fast on quiet,
            # creep up very slowly so soft speech never raises the noise floor.
            if db < floor_db:
                floor_db = max(-70.0, 0.3 * db + 0.7 * floor_db)
            else:
                floor_db = min(floor_db + 0.02, -32.0)
            thresh = max(floor_db + 11.0, -52.0)
            is_speech = db > thresh

            if not talking:
                preroll.append(pcm)
                preroll_samples += len(pcm)
                while preroll_samples > preroll_max and len(preroll) > 1:
                    preroll_samples -= len(preroll.popleft())

                if is_speech:
                    loud_ms += dur_ms
                    last_sound_t = t_ms
                    if loud_ms >= 40.0:
                        talking = True
                        silent_ms = 0.0
                        sent_prefix = ""
                        last_partial = ""
                        last_partial_at = time.perf_counter()
                        utt = list(preroll)
                        utt_samples = preroll_samples
                        preroll.clear()
                        preroll_samples = 0
                        if self.on_speech_start is not None:
                            try:
                                self.on_speech_start()
                            except Exception:
                                pass
                else:
                    loud_ms = max(0.0, loud_ms - dur_ms * 0.5)
            else:
                utt.append(pcm)
                utt_samples += len(pcm)
                if is_speech:
                    silent_ms = 0.0
                    last_sound_t = t_ms
                else:
                    silent_ms += dur_ms

                # Stream partial word deltas to Live.app pill while speaking (Parakeet is fast enough)
                now_s = time.perf_counter()
                if (
                    isinstance(self.backend, ParakeetBackend)
                    and (now_s - last_partial_at) * 1e3 >= self.partial_interval_ms
                    and utt_samples >= int(0.35 * SAMPLE_RATE)
                    and silent_ms < self.incomplete_silence_ms
                ):
                    last_partial_at = now_s
                    try:
                        partial = self.backend.transcribe(np.concatenate(utt))
                        if partial:
                            last_partial = partial
                        if partial and partial.startswith(sent_prefix) and len(partial) > len(sent_prefix):
                            delta = partial[len(sent_prefix):]
                            sent_prefix = partial
                            self.on_words(delta)
                    except Exception:
                        pass

                # Smart endpointing: wait longer when the utterance looks unfinished
                # (e.g. ends with "and" or has no terminal punctuation yet).
                needed_silence = (
                    self.incomplete_silence_ms
                    if isinstance(self.backend, ParakeetBackend) and looks_incomplete(last_partial)
                    else self.silence_ms
                )
                if silent_ms >= needed_silence or utt_samples >= self.max_samples:
                    finalize(t_ms)


def build_asr_backend(kind: str, model: str, url: str, api_key: str) -> ParakeetBackend | OpenAIASRBackend | None:
    k = (kind or "none").strip().lower()
    if k in ("none", "off", "mac"):
        return None
    if k == "parakeet":
        return ParakeetBackend(model or "mlx-community/parakeet-tdt-0.6b-v2")
    if k == "openai":
        return OpenAIASRBackend(url, model or "whisper-1", api_key)
    raise ValueError(f"Unknown --asr backend: {kind!r} (use none, parakeet, or openai)")
