import subprocess
import tempfile
import os
import threading
import queue
import re

# Optional imports (fail gracefully)
try:
    import pyttsx3
    _pyttsx3_available = True
except Exception:
    _pyttsx3_available = False


# 🔊 Base class (all voice systems follow this)
class VoiceOutput:
    def speak(self, text: str):
        raise NotImplementedError


# 🗣️ pyttsx3 (local system voice)
class Pyttsx3Voice(VoiceOutput):
    def __init__(
        self,
        voice_name: str = "",
        rate: int = 0,
        async_mode: bool = True,
        max_chars: int = 0,
        lang: str = "",
    ):
        if not _pyttsx3_available:
            raise RuntimeError("pyttsx3 not installed")

        self.engine = pyttsx3.init()
        self.lock = threading.Lock()
        self.async_mode = bool(async_mode)
        self.max_chars = int(max_chars) if max_chars else 0
        self._queue: queue.Queue[str] | None = None

        def _norm(s: str) -> str:
            return re.sub(r"\s+", " ", (s or "").strip().lower())

        def _norm_lang(s: str) -> str:
            return _norm((s or "").replace("_", "-"))

        def _voice_langs(v) -> list[str]:
            langs = getattr(v, "languages", None)
            if not langs:
                return []
            out: list[str] = []
            for item in langs:
                if isinstance(item, bytes):
                    out.append(item.decode("utf-8", errors="ignore"))
                else:
                    out.append(str(item))
            return out

        def _voice_matches_lang(v, wanted: str) -> bool:
            w = _norm_lang(wanted)
            if not w:
                return False
            name = _norm(getattr(v, "name", ""))
            vid = _norm(getattr(v, "id", ""))
            if w in name or w in vid:
                return True
            for l in _voice_langs(v):
                if w in _norm_lang(l):
                    return True
            return False

        voices = list(self.engine.getProperty("voices") or [])

        # Optional voice selection (prefer lang, then name/id match).
        chosen = None
        if lang:
            for v in voices:
                if _voice_matches_lang(v, lang):
                    chosen = v
                    break
        if chosen is None and voice_name:
            needle = _norm(voice_name)
            for v in voices:
                name = _norm(getattr(v, "name", ""))
                vid = _norm(getattr(v, "id", ""))
                if needle and (needle in name or needle in vid):
                    chosen = v
                    break
        if chosen is not None:
            try:
                self.engine.setProperty("voice", chosen.id)
            except Exception:
                pass

        if rate:
            self.engine.setProperty("rate", rate)

        if self.async_mode:
            self._queue = queue.Queue()

            def run() -> None:
                while True:
                    text = self._queue.get()
                    if text == "__QUIT__":
                        return
                    try:
                        self.engine.say(text)
                        self.engine.runAndWait()
                    except Exception:
                        continue

            t = threading.Thread(target=run, daemon=True)
            t.start()

    def speak(self, text: str):
        if not text:
            return

        speak_text = str(text).strip()
        if self.max_chars > 0 and len(speak_text) > self.max_chars:
            speak_text = speak_text[: self.max_chars].rstrip() + "..."

        if self.async_mode and self._queue is not None:
            # Drop any backlog; keep only the latest utterance.
            try:
                while True:
                    self._queue.get_nowait()
            except queue.Empty:
                pass
            self._queue.put_nowait(speak_text)
            return

        with self.lock:
            self.engine.say(speak_text)
            self.engine.runAndWait()


# 🔊 Piper (high-quality neural voice)
class PiperVoice(VoiceOutput):
    def __init__(self, model_path: str, exe_path: str = "piper"):
        if not os.path.exists(model_path):
            raise RuntimeError(f"Piper model not found: {model_path}")

        self.model_path = model_path
        self.exe_path = exe_path

    def speak(self, text: str):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            out_path = tmp.name

        try:
            subprocess.run(
                [
                    self.exe_path,
                    "--model", self.model_path,
                    "--output_file", out_path
                ],
                input=text,
                text=True,
                check=True
            )

            # Play audio (simple fallback)
            if os.name == "nt":
                import winsound
                winsound.PlaySound(out_path, winsound.SND_FILENAME)

        finally:
            try:
                os.remove(out_path)
            except Exception:
                pass


# 🎛️ Factory (this is the magic switch)
def create_voice_output(backend="pyttsx3", **kwargs) -> VoiceOutput:
    backend = backend.lower()

    if backend == "pyttsx3":
        return Pyttsx3Voice(
            voice_name=kwargs.get("voice", ""),
            rate=int(kwargs.get("rate", 0) or 0),
            async_mode=bool(kwargs.get("async_mode", True)),
            max_chars=int(kwargs.get("max_chars", 0) or 0),
            lang=str(kwargs.get("lang", "") or ""),
        )

    elif backend == "piper":
        return PiperVoice(
            model_path=kwargs.get("model"),
            exe_path=kwargs.get("exe", "piper")
        )

    else:
        raise ValueError(f"Unknown voice backend: {backend}")


def list_tts_voices(*, backend: str = "pyttsx3") -> list[str]:
    backend = (backend or "").lower().strip()
    if backend != "pyttsx3":
        return []
    if not _pyttsx3_available:
        return []

    engine = pyttsx3.init()
    voices = list(engine.getProperty("voices") or [])
    out: list[str] = []
    for v in voices:
        name = str(getattr(v, "name", "") or "").strip()
        vid = str(getattr(v, "id", "") or "").strip()
        langs = getattr(v, "languages", None) or []
        langs_str = []
        for item in langs:
            if isinstance(item, bytes):
                langs_str.append(item.decode("utf-8", errors="ignore"))
            else:
                langs_str.append(str(item))
        lang_blob = ", ".join([s for s in langs_str if s.strip()])
        if lang_blob:
            out.append(f"{name} | {lang_blob} | {vid}")
        else:
            out.append(f"{name} | {vid}")
    return out
