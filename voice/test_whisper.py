
import os
from faster_whisper import WhisperModel
from langsmith import traceable
from dotenv import load_dotenv

load_dotenv()

print("Loading Whisper model...")

model = WhisperModel("tiny", device="cpu", compute_type="int8")

print("Whisper model loaded successfully!")

@traceable(name="Whisper Speech-to-Text")
def transcribe_audio(audio_path: str):
    segments, info = model.transcribe(
        audio_path,
        beam_size=5
    )

    transcript = " ".join(
        segment.text.strip() for segment in segments
    )

    return {
        "language": info.language,
        "transcript": transcript
    }


if __name__ == "__main__":
    audio_path = input("Enter audio file path: ")

    result = transcribe_audio(audio_path)

    print("\nDetected language:", result["language"])
    print("Transcription:", result["transcript"])
