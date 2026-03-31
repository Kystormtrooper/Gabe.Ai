import os

# Optional deps
try:
    import sounddevice as sd
    import numpy as np
    import vosk
    _vosk_available = True
except Exception:
    _vosk_available = False

try:
    import whisper
    _whisper_available = True
except Exception:
    _whisper_available = False


# 🎧 Base class
class VoiceInput:
    def listen(self) -> str:
        raise NotImplementedError


# 🗣️ Vosk (fast, offline)
class VoskInput(VoiceInput):
    def __init__(self, model_dir: str, seconds: float = 5):
        if not _vosk_available:
            raise RuntimeError("Vosk not installed")

        if not os.path.isdir(model_dir):
            raise RuntimeError(f"Vosk model not found: {model_dir}")

        self.model = vosk.Model(model_dir)
        self.seconds = seconds
        self.sample_rate = 16000

    def listen(self) -> str:
        print("(listening...)")

        frames = int(self.seconds * self.sample_rate)
        audio = sd.rec(frames, samplerate=self.sample_rate, channels=1, dtype="int16")
        sd.wait()

        rec = vosk.KaldiRecognizer(self.model, self.sample_rate)
        rec.AcceptWaveform(audio.tobytes())

        result = rec.FinalResult()
        import json
        return json.loads(result).get("text", "").strip()


# 🧠 Whisper (more accurate, slower)
class WhisperInput(VoiceInput):
    def __init__(self, model_name="base", seconds=5):
        if not _whisper_available:
            raise RuntimeError("Whisper not installed")

        self.model = whisper.load_model(model_name)
        self.seconds = seconds
        self.sample_rate = 16000

    def listen(self) -> str:
        print("(listening...)")

        frames = int(self.seconds * self.sample_rate)
        audio = sd.rec(frames, samplerate=self.sample_rate, channels=1, dtype="float32")
        sd.wait()

        audio = audio.flatten()

        result = self.model.transcribe(audio, fp16=False)
        return result.get("text", "").strip()


# 🎛️ Factory
def create_voice_input(backend="vosk", **kwargs) -> VoiceInput:
    backend = backend.lower()

    if backend == "vosk":
        return VoskInput(
            model_dir=kwargs.get("model_dir", "./vosk-model"),
            seconds=kwargs.get("seconds", 5)
        )

    elif backend == "whisper":
        return WhisperInput(
            model_name=kwargs.get("model", "base"),
            seconds=kwargs.get("seconds", 5)
        )

    else:
        raise ValueError(f"Unknown input backend: {backend}")