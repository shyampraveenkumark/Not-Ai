"""
voice/speech_to_text.py

Local speech-to-text with faster-whisper. The model is downloaded once on first use (size set by WHISPER_MODEL
in .env: tiny, base, small ...). Returns (text, message). If voice is disabled or unavailable the app
simply falls back to typed input.
"""
import os

_model = None


def voice_enabled() -> bool:
    return os.getenv("ENABLE_VOICE", "true").strip().lower() in ("1", "true", "yes", "on")


def _load_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel   # imported here so the app starts even if it is not installed

        _model = WhisperModel(os.getenv("WHISPER_MODEL", "base"), device="cpu", compute_type="int8")
    return _model


def transcribe_audio(audio_path: str):
    """Return (text, message). `text` is '' when nothing could be transcribed."""
    if not voice_enabled():
        return "", "Voice is disabled (ENABLE_VOICE=false). Please type your pitch."
    if not audio_path:
        return "", "No audio recorded."
    try:
        segments, _info = _load_model().transcribe(audio_path, beam_size=1)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        return text, ("Transcribed locally with faster-whisper." if text else "No speech detected.")
    except ImportError:
        return "", "faster-whisper is not installed. Run: pip install faster-whisper (or type your pitch)."
    except Exception as error:
        return "", f"Speech-to-text failed ({type(error).__name__}: {error}). Please type your pitch."
