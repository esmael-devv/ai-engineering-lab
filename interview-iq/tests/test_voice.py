import io
import wave
from unittest.mock import Mock

import numpy as np
import pytest

from core.llm_client import LLMClient
from core.voice import VoiceError, encode_recording, transcribe_clip


def audio():
    return 16000, np.full(16000, 1200, dtype=np.int16)


@pytest.mark.parametrize("stereo", [False, True])
def test_mono_wav(stereo):
    rate, samples = audio()
    if stereo:
        samples = np.column_stack((samples, samples))
    with wave.open(io.BytesIO(encode_recording((rate, samples)))) as stream:
        assert stream.getnchannels() == 1
        assert stream.getframerate() == rate
        assert stream.getnframes() == rate
        assert stream.getsampwidth() == 2


@pytest.mark.parametrize(
    "clip",
    [
        None,
        (8000, np.zeros(8000, dtype=np.int16)),
        (16000, np.ones(100, dtype=np.int16)),
        (8000, np.ones(8000 * 90 + 1, dtype=np.int16)),
        (16000, np.ones((16000, 3), dtype=np.int16)),
    ],
)
def test_invalid_audio_stays_local(clip):
    client = Mock()
    with pytest.raises(VoiceError):
        transcribe_clip(client, clip)
    client.transcribe.assert_not_called()


@pytest.mark.parametrize("response", ["  ", "a" * 4001])
def test_invalid_transcript(response):
    client = Mock()
    client.transcribe.return_value = response
    with pytest.raises(VoiceError):
        transcribe_clip(client, audio())


def test_whisper_request():
    client = LLMClient.__new__(LLMClient)
    client._client = Mock()
    send = client._client.audio.transcriptions.create
    send.return_value.text = "  My answer. "
    assert transcribe_clip(client, audio()) == "My answer."
    send.assert_called_once()
    args = send.call_args.kwargs
    assert args["file"][1].startswith(b"RIFF")
    assert args["model"] == "whisper-large-v3-turbo"
