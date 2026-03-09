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
        self._process_lock = threading.Lock()
        self._listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release,
        )
        self._listener.start()
        rumps.events.before_quit(self._on_quit)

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
        with self._process_lock:
            text = self.transcriber.transcribe(audio)
            self.injector.inject(text)

    def _on_quit(self):
        self._listener.stop()

if __name__ == "__main__":
    VoiceVibe().run()
