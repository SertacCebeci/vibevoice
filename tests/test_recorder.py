import time
import numpy as np
import pytest
from recorder import Recorder

def test_recorder_starts_and_stops():
    import sounddevice as sd
    r = Recorder()
    try:
        r.start()
    except sd.PortAudioError:
        pytest.skip("No audio device available")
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
