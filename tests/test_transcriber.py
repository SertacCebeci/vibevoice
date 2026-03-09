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
