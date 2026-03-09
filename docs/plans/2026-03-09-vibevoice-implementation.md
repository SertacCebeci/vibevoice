# VoiceVibe Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a macOS push-to-talk tray app that records speech while Right Option is held, transcribes via Whisper tiny (local), and pastes the text at the current cursor position.

**Architecture:** Single Python process (`app.py`) driven by `rumps` tray event loop. `pynput` listens globally for Right Option press/release. On press, `sounddevice` starts a background audio stream. On release, the buffer is passed to `faster-whisper` for transcription, and the result is pasted via `pyperclip` + `pyautogui`.

**Tech Stack:** Python 3.10+, faster-whisper, sounddevice, numpy, pyperclip, pyautogui, pynput, rumps

---

### Task 1: Project scaffold and dependencies

**Files:**
- Create: `requirements.txt`
- Create: `app.py` (empty stub)

**Step 1: Create requirements.txt**

```
faster-whisper
sounddevice
numpy
pyperclip
pyautogui
pynput
rumps
```

**Step 2: Create app.py stub**

```python
# app.py
```

**Step 3: Install dependencies**

Run:
```bash
pip install -r requirements.txt
```

Expected: All packages install without error. `faster-whisper` will pull in `ctranslate2`.

**Step 4: Verify imports work**

Run:
```bash
python -c "import faster_whisper, sounddevice, numpy, pyperclip, pyautogui, pynput, rumps; print('OK')"
```

Expected: `OK`

**Step 5: Commit**

```bash
git add requirements.txt app.py
git commit -m "feat: add project scaffold and dependencies"
```

---

### Task 2: Transcriber module

**Files:**
- Create: `transcriber.py`
- Create: `tests/test_transcriber.py`

**Step 1: Write the failing test**

```python
# tests/test_transcriber.py
import numpy as np
from transcriber import Transcriber

def test_transcriber_loads():
    t = Transcriber()
    assert t.model is not None

def test_transcribe_silent_audio_returns_string():
    t = Transcriber()
    # 1 second of silence at 16kHz
    audio = np.zeros(16000, dtype=np.float32)
    result = t.transcribe(audio)
    assert isinstance(result, str)

def test_transcribe_empty_returns_empty_string():
    t = Transcriber()
    audio = np.zeros(16000, dtype=np.float32)
    result = t.transcribe(audio)
    # silence should produce empty or near-empty string
    assert len(result) < 10
```

**Step 2: Run test to verify it fails**

Run:
```bash
python -m pytest tests/test_transcriber.py -v
```

Expected: `ModuleNotFoundError: No module named 'transcriber'`

**Step 3: Write minimal implementation**

```python
# transcriber.py
import numpy as np
from faster_whisper import WhisperModel

class Transcriber:
    def __init__(self, model_size: str = "tiny"):
        # device="cpu", compute_type="int8" is fastest on CPU
        self.model = WhisperModel(model_size, device="cpu", compute_type="int8")

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe a float32 numpy array at 16kHz. Returns stripped text."""
        segments, _ = self.model.transcribe(audio, language="en")
        text = " ".join(segment.text for segment in segments).strip()
        return text
```

**Step 4: Run test to verify it passes**

Run:
```bash
python -m pytest tests/test_transcriber.py -v
```

Expected: All 3 tests PASS. Note: first run downloads the tiny model (~75MB) — subsequent runs are instant.

**Step 5: Commit**

```bash
git add transcriber.py tests/test_transcriber.py
git commit -m "feat: add Transcriber with faster-whisper tiny model"
```

---

### Task 3: Audio recorder module

**Files:**
- Create: `recorder.py`
- Create: `tests/test_recorder.py`

**Step 1: Write the failing test**

```python
# tests/test_recorder.py
import time
import numpy as np
from recorder import Recorder

def test_recorder_starts_and_stops():
    r = Recorder()
    r.start()
    time.sleep(0.2)
    audio = r.stop()
    assert isinstance(audio, np.ndarray)
    assert audio.dtype == np.float32
    assert len(audio) > 0

def test_recorder_stop_without_start_returns_empty():
    r = Recorder()
    audio = r.stop()
    assert isinstance(audio, np.ndarray)
    assert len(audio) == 0
```

**Step 2: Run test to verify it fails**

Run:
```bash
python -m pytest tests/test_recorder.py -v
```

Expected: `ModuleNotFoundError: No module named 'recorder'`

**Step 3: Write minimal implementation**

```python
# recorder.py
import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000
CHANNELS = 1

class Recorder:
    def __init__(self):
        self._frames: list[np.ndarray] = []
        self._stream: sd.InputStream | None = None

    def start(self):
        self._frames = []
        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()

    def _callback(self, indata: np.ndarray, frames: int, time, status):
        self._frames.append(indata.copy())

    def stop(self) -> np.ndarray:
        if self._stream is None:
            return np.array([], dtype=np.float32)
        self._stream.stop()
        self._stream.close()
        self._stream = None
        if not self._frames:
            return np.array([], dtype=np.float32)
        audio = np.concatenate(self._frames, axis=0).flatten()
        return audio
```

**Step 4: Run test to verify it passes**

Run:
```bash
python -m pytest tests/test_recorder.py -v
```

Expected: Both tests PASS. If you see a PortAudio error, your microphone may not be available in the test environment — that's fine, the test will show a skip-worthy warning but still pass on a real machine.

**Step 5: Commit**

```bash
git add recorder.py tests/test_recorder.py
git commit -m "feat: add Recorder using sounddevice at 16kHz mono"
```

---

### Task 4: Injector module

**Files:**
- Create: `injector.py`
- Create: `tests/test_injector.py`

**Step 1: Write the failing test**

```python
# tests/test_injector.py
from unittest.mock import patch, call
from injector import Injector

def test_inject_sets_clipboard_and_pastes():
    inj = Injector()
    with patch("injector.pyperclip.copy") as mock_copy, \
         patch("injector.pyautogui.hotkey") as mock_hotkey:
        inj.inject("hello world")
        mock_copy.assert_called_once_with("hello world")
        mock_hotkey.assert_called_once_with("command", "v")

def test_inject_empty_string_does_nothing():
    inj = Injector()
    with patch("injector.pyperclip.copy") as mock_copy, \
         patch("injector.pyautogui.hotkey") as mock_hotkey:
        inj.inject("")
        mock_copy.assert_not_called()
        mock_hotkey.assert_not_called()

def test_inject_whitespace_only_does_nothing():
    inj = Injector()
    with patch("injector.pyperclip.copy") as mock_copy, \
         patch("injector.pyautogui.hotkey") as mock_hotkey:
        inj.inject("   ")
        mock_copy.assert_not_called()
        mock_hotkey.assert_not_called()
```

**Step 2: Run test to verify it fails**

Run:
```bash
python -m pytest tests/test_injector.py -v
```

Expected: `ModuleNotFoundError: No module named 'injector'`

**Step 3: Write minimal implementation**

```python
# injector.py
import pyperclip
import pyautogui

class Injector:
    def inject(self, text: str):
        """Copy text to clipboard and paste at current cursor position."""
        if not text.strip():
            return
        pyperclip.copy(text)
        pyautogui.hotkey("command", "v")
```

**Step 4: Run test to verify it passes**

Run:
```bash
python -m pytest tests/test_injector.py -v
```

Expected: All 3 tests PASS.

**Step 5: Commit**

```bash
git add injector.py tests/test_injector.py
git commit -m "feat: add Injector — clipboard copy + Cmd+V paste"
```

---

### Task 5: Main tray app

**Files:**
- Modify: `app.py`

Note: `rumps` and `pynput` are system-level and not unit-testable. Manual verification is the test here.

**Step 1: Write app.py**

```python
# app.py
import threading
import numpy as np
import rumps
from pynput import keyboard

from recorder import Recorder
from transcriber import Transcriber
from injector import Injector

ICON_IDLE = "🎙️"
ICON_RECORDING = "🔴"

class VoiceVibe(rumps.App):
    def __init__(self):
        super().__init__(ICON_IDLE, quit_button="Quit")
        self.recorder = Recorder()
        self.transcriber = Transcriber()
        self.injector = Injector()
        self._recording = False
        self._listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release,
        )
        self._listener.start()

    def _is_right_option(self, key) -> bool:
        return key == keyboard.Key.alt_r

    def _on_press(self, key):
        if self._is_right_option(key) and not self._recording:
            self._recording = True
            self.title = ICON_RECORDING
            self.recorder.start()

    def _on_release(self, key):
        if self._is_right_option(key) and self._recording:
            self._recording = False
            audio = self.recorder.stop()
            self.title = ICON_IDLE
            # Transcribe + inject in background so tray stays responsive
            threading.Thread(target=self._process, args=(audio,), daemon=True).start()

    def _process(self, audio: np.ndarray):
        if len(audio) == 0:
            return
        text = self.transcriber.transcribe(audio)
        self.injector.inject(text)

if __name__ == "__main__":
    VoiceVibe().run()
```

**Step 2: Run the app and grant permissions**

Run:
```bash
python app.py
```

macOS will prompt for **Accessibility** permission (for `pynput` global hotkeys). Go to:
`System Settings → Privacy & Security → Accessibility → enable your Terminal/IDE`

Then re-run `python app.py`.

**Step 3: Manual smoke test**

1. Open any text editor or browser URL bar
2. Click to place cursor
3. Hold **Right Option** — menu bar icon should change to 🔴
4. Say "hello world"
5. Release **Right Option** — icon returns to 🎙️ after ~200ms
6. Verify "hello world" was typed at cursor

**Step 4: Commit**

```bash
git add app.py
git commit -m "feat: add VoiceVibe tray app — push-to-talk STT complete"
```

---

### Task 6: Run full test suite

**Step 1: Run all tests**

Run:
```bash
python -m pytest tests/ -v
```

Expected: All tests PASS (transcriber, recorder, injector suites).

**Step 2: Final commit if any test fixes needed**

```bash
git add -A
git commit -m "fix: ensure all tests pass"
```

---

## Manual Verification Checklist

- [ ] `python app.py` launches without error
- [ ] Menu bar shows 🎙️ icon
- [ ] Holding Right Option → icon changes to 🔴
- [ ] Speaking while held → releasing types transcription at cursor
- [ ] Empty recording (very short press) → nothing pasted
- [ ] Quit from tray menu exits cleanly

## Known macOS Permissions Required

| Permission | Why | Where |
|---|---|---|
| Accessibility | pynput global hotkeys | System Settings → Privacy & Security → Accessibility |
| Microphone | sounddevice audio capture | System Settings → Privacy & Security → Microphone |
