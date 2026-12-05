
import gradio as gr
from faster_whisper import WhisperModel
from langsmith import traceable
from dotenv import load_dotenv

load_dotenv()

print("Loading Whisper...")
model = WhisperModel(
    "tiny",
    device="cpu",
    compute_type="int8"
)
print("Whisper ready!")


@traceable(
    name="Live Whisper Transcription",
    metadata={"ls_modality": "audio"}
)
def transcribe_audio(audio_path):

    if not audio_path:
        return "Please record some audio."

    segments, info = model.transcribe(
        audio_path,
        beam_size=5
    )

    transcript = " ".join(
        segment.text.strip()
        for segment in segments
    )

    return f"Language: {info.language}\n\nTranscript: {transcript}"


demo = gr.Interface(
    fn=transcribe_audio,
    inputs=gr.Audio(
        sources=["microphone"],
        type="filepath",
        label="Speak to GreenVenture"
    ),
    outputs=gr.Textbox(
        label="Whisper Transcription",
        lines=5
    ),
    title="GreenVenture - Live Speech-to-Text",
    description="Record your business idea and see Whisper convert your speech into text."
)

demo.launch()
