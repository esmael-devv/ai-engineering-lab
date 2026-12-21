"""Convert Gradio microphone samples to a bounded, metadata-free mono WAV."""

import io
import wave

import numpy as np

MAX_SECONDS = 90
MAX_CHARS = 4000


class VoiceError(ValueError):
    """Safe validation message for the voice controls."""


def encode_recording(recording):
    if recording is None:
        raise VoiceError("Record an answer first.")
    rate, samples = recording
    if not 8000 <= rate <= 48000 or samples.dtype != np.int16:
        raise VoiceError("Use a microphone recording at 8–48 kHz.")
    if samples.ndim not in (1, 2) or (
        samples.ndim == 2 and samples.shape[1] not in (1, 2)
    ):
        raise VoiceError("Record in mono or stereo.")
    if samples.shape[0] > rate * MAX_SECONDS:
        raise VoiceError("Record a shorter clip (90 seconds maximum).")
    if samples.shape[0] < rate // 2:
        raise VoiceError("Please speak for at least half a second.")
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if not np.any(samples):
        raise VoiceError("No audio detected. Check your microphone.")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(samples.astype("<i2", copy=False).tobytes())
    return buffer.getvalue()


def transcribe_clip(client, recording):
    audio = encode_recording(recording)
    text = (client.transcribe(audio) or "").strip()
    if not text:
        raise VoiceError("No speech recognized. Try recording again.")
    if len(text) > MAX_CHARS:
        raise VoiceError("Transcript exceeds 4,000 characters. Shorten the recording.")
    return text


# Run playback in the browser. No extra speech API credentials required.
READ_QUESTION = r"""
(markdown) => {
    if (!window.speechSynthesis || !window.SpeechSynthesisUtterance)
        return "Speech playback is unavailable in this browser.";
    const synth = window.speechSynthesis;
    synth.cancel();
    const question = markdown.split("\n### ").pop().trim();
    if (!markdown.includes("\n### ")) return "Interview complete.";
    const speech = new SpeechSynthesisUtterance(
        question.replace(/C#/g, "C sharp").replace(/\.NET/g, "dot net")
    );
    speech.lang = "en-US";
    synth.speak(speech);
    return "";
}
"""

STOP_PLAYBACK = "() => { window.speechSynthesis?.cancel(); }"
