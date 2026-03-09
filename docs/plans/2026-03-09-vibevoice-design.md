# VoiceVibe Design — 2026-03-09

## Overview

A macOS push-to-talk speech-to-text tray app. Hold Right Option to record, release to transcribe via Whisper (tiny model, local), paste result at current cursor position.

## Architecture

Single Python process (`app.py`) with 5 responsibilities:

1. **Global hotkey listener** (`pynput`) — detects Right Option press/release system-wide
2. **Audio recorder** (`sounddevice` + `numpy`) — records 16kHz mono float32 PCM while key is held
3. **Transcriber** (`faster-whisper`, tiny model, CPU) — transcribes audio buffer on key release
4. **Injector** (`pyperclip` + `pyautogui`) — copies text to clipboard, fires Cmd+V
5. **Tray** (`rumps`) — menu bar mic icon (🎙️/🔴), quit option

## Data Flow

```
Right Option HELD
  → sounddevice starts recording (16kHz mono, float32)
  → tray icon → 🔴

Right Option RELEASED
  → recording stops, numpy array captured
  → faster-whisper.transcribe(audio_array, language="en")
  → pyperclip.copy(text)
  → pyautogui.hotkey('cmd', 'v')
  → tray icon → 🎙️
```

## Dependencies

```
faster-whisper   # Whisper inference (CTranslate2 backend)
sounddevice      # Audio capture
numpy            # Audio buffer
pyperclip        # Clipboard write
pyautogui        # Paste keystroke simulation
pynput           # Global hotkey listener
rumps            # macOS menu bar tray
```

## Error Handling

- Microphone not found → show "No mic" in tray title, skip recording
- Transcription returns empty string → skip paste silently
- macOS Accessibility permission missing → pynput fails with OS prompt on first run

## Usage

```bash
pip install faster-whisper sounddevice numpy pyperclip pyautogui pynput rumps
python app.py
```

Grant Accessibility permission when prompted, then hold Right Option anywhere to speak.
