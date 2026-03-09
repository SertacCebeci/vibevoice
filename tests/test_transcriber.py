# tests/test_transcriber.py
import pytest
import numpy as np
from transcriber import Transcriber

@pytest.fixture(scope="module")
def transcriber():
    return Transcriber()

def test_transcriber_loads(transcriber):
    assert transcriber.model is not None

def test_transcribe_silent_audio_returns_string(transcriber):
    audio = np.zeros(16000, dtype=np.float32)
    result = transcriber.transcribe(audio)
    assert isinstance(result, str)

def test_transcribe_silent_audio_produces_short_result(transcriber):
    audio = np.zeros(16000, dtype=np.float32)
    result = transcriber.transcribe(audio)
    assert len(result) < 10
