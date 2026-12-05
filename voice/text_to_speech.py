"""
voice/text_to_speech.py

Spoken replies with edge-tts (Microsoft Edge online voices; needs an internet connection and is an
unofficial client, see README for limitations). Returns (path_to_mp3, message); path is None on failure.
"""
import asyncio
import os
import re
import tempfile

from voice.speech_to_text import voice_enabled

DEFAULT_VOICE = "en-US-AriaNeural"


def clean_for_speech(text: str, limit: int = 900) -> str:
    """Remove Markdown symbols and keep the spoken part short."""
    text = re.sub(r"[*_`#|>]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


async def _synthesise(text: str, voice: str, path: str):
    import edge_tts

    await edge_tts.Communicate(text, voice).save(path)


def speak(text: str):
    """Return (mp3_path, message)."""
    if not voice_enabled():
        return None, "Voice is disabled (ENABLE_VOICE=false)."
    spoken = clean_for_speech(text)
    if not spoken:
        return None, "Nothing to speak."
    path = os.path.join(tempfile.mkdtemp(), "reply.mp3")
    try:
        asyncio.run(_synthesise(spoken, os.getenv("TTS_VOICE", DEFAULT_VOICE), path))
        return path, "Spoken reply generated with edge-tts."
    except ImportError:
        return None, "edge-tts is not installed. Run: pip install edge-tts"
    except Exception as error:   # no internet, service change ...
        return None, f"Text-to-speech failed ({type(error).__name__}). The written answer is still shown."
