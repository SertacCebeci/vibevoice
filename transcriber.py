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
