"""
ui/app.py  --  GreenVenture Gradio Interface (voice or text input, spoken & structured reply).

Run from the project root:   python ui/app.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gradio as gr
from dotenv import load_dotenv

load_dotenv()

from agents.agent import make_initial_state, run_pipeline_without_langgraph, source_link
from voice.speech_to_text import transcribe_audio
from voice.text_to_speech import speak

try:
    from graph.workflow import graph
except Exception as error:
    print(f"[ui] LangGraph workflow could not be loaded ({error}); using the plain-Python runner instead.")
    graph = None

EMPTY_SESSION = {"inputs": {}, "results": {}, "clarify_rounds": 0}

SAMPLE_PITCHES = [
    "A mobile car-wash service in Dubai using closed-loop water recycling and biodegradable soaps, starting with AED 120,000 capital.",
    "A commercial solar-powered cold-storage micro-hub in Al Quoz serving organic farms, charging AED 1,800/month per pallet.",
    "A B2B coffee-grounds upcycling startup collecting waste from 40 Dubai cafes to produce eco-briquettes and skincare exfoliants.",
]


def run_graph(state: dict) -> dict:
    if graph is not None:
        return graph.invoke(state)
    return run_pipeline_without_langgraph(state)


def evidence_markdown(items: list) -> str:
    if not items:
        return (
            "<div class='empty-state'>"
            "No verified benchmarks retrieved yet. Run an evaluation to inspect source-backed data."
            "</div>"
        )

    rows = [
        "| Metric / Factor | Verified Value | Region & Year | Source | Limitations & Notes |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for f in items:
        sources = source_link(f.get("sources", [])) or "—"
        if f.get("verified"):
            value = f"**{f['value']} {f['unit']}**"
        else:
            value = "`No verified value`"
        geo_year = f"{f.get('geography', 'Global')} ({f.get('year') or 'undated'})"
        limits = "; ".join(f.get("limitations", [])) or "None noted"
        rows.append(f"| **{f['name']}** | {value} | {geo_year} | {sources} | _{limits}_ |")

    return "\n".join(rows)


def format_list_card(items: list, empty_msg: str, icon: str) -> str:
    if not items:
        return f"<div class='empty-state'>{empty_msg}</div>"
    return "\n".join(f"- {icon} {item}" for item in items)


def assess(session: dict, typed_text: str, audio_path: str):
    """One turn: voice or text in -> assessment, assumptions, missing inputs, evidence, spoken reply out."""
    status = ""
    pitch = (typed_text or "").strip()

    if not pitch and audio_path:
        pitch, status = transcribe_audio(audio_path)

    if not pitch:
        warning = "Input needed: Please record your pitch via microphone or type your business idea on the left."
        return (
            session,
            "",
            warning,
            format_list_card([], "Shown once the assessment runs.", "•"),
            format_list_card([], "Shown once the assessment runs.", "•"),
            evidence_markdown([]),
            None,
            status or "Waiting for voice or text input.",
            "",
        )

    state = make_initial_state(pitch, session["inputs"], session["results"], session["clarify_rounds"])
    result = run_graph(state)

    session = {
        "inputs": result.get("inputs", session["inputs"]),
        "results": result.get("results", session["results"]),
        "clarify_rounds": result.get("clarify_rounds", session["clarify_rounds"]),
    }

    audio_file, tts_message = speak(result.get("spoken_summary", ""))

    assumptions = format_list_card(
        result.get("assumptions", []),
        "No unverified assumptions were required.",
        "",
    )
    missing = format_list_card(
        result.get("missing_inputs", []),
        "All essential financial and operational inputs were provided.",
        "",
    )
    trace = "\n".join(result.get("log", [])) or "No execution trace recorded."
    combined_status = f"{status} {tts_message}".strip() or "Ready"

    return (
        session,
        pitch,
        result.get("final_response", "_No assessment generated._"),
        assumptions,
        missing,
        evidence_markdown(result.get("evidence_list", [])),
        audio_file,
        combined_status,
        trace,
    )


def reset():
    return (
        dict(EMPTY_SESSION),
        "",
        "<div class='empty-state'>Enter or speak a business pitch on the left to generate a financial & sustainability assessment.</div>",
        format_list_card([], "Shown once the assessment runs.", "•"),
        format_list_card([], "Shown once the assessment runs.", "•"),
        evidence_markdown([]),
        None,
        "Session cleared.",
        "",
        None,
    )


CUSTOM_CSS = """
.gradio-container {
    max-width: 1320px !important;
    margin: 0 auto !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
.hero-banner {
    background: linear-gradient(135deg, #064e3b 0%, #047857 55%, #0d9488 100%);
    color: #ffffff;
    padding: 26px 32px;
    border-radius: 16px;
    margin-bottom: 18px;
    box-shadow: 0 10px 25px -5px rgba(6, 78, 59, 0.25);
}
.hero-badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.28);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 10px;
}
.hero-banner h1 {
    margin: 0 0 8px 0 !important;
    font-size: 1.95rem !important;
    font-weight: 700 !important;
    color: #ffffff !important;
}
.hero-banner p {
    margin: 0 !important;
    font-size: 1.02rem;
    color: #ecfdf5 !important;
    line-height: 1.55;
    max-width: 880px;
}
.panel-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 18px !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
.dark .panel-card {
    background: #0f172a;
    border-color: #1e293b;
}
.section-title {
    font-size: 0.92rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #047857;
    margin-bottom: 8px;
}
.dark .section-title {
    color: #34d399;
}
.assessment-body {
    min-height: 360px;
    padding: 8px 4px;
    line-height: 1.65;
}
.empty-state {
    padding: 28px 20px;
    text-align: center;
    color: #64748b;
    background: #f8fafc;
    border: 1px dashed #cbd5e1;
    border-radius: 10px;
    font-size: 0.95rem;
}
.dark .empty-state {
    background: #1e293b;
    border-color: #334155;
    color: #94a3b8;
}
footer {
    display: none !important;
}
"""

theme = gr.themes.Soft(
    primary_hue="emerald",
    secondary_hue="teal",
    neutral_hue="slate",
    radius_size="lg",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
)

with gr.Blocks(title="GreenVenture — AI Business & Sustainability Advisor", theme=theme, css=CUSTOM_CSS) as demo:
    session = gr.State(dict(EMPTY_SESSION))

    # Top Hero Header
    gr.HTML(
        """
        <div class="hero-banner">
            <div class="hero-badge"> Voice-First Financial & Environmental Intelligence</div>
            <h1>GreenVenture Advisor</h1>
            <p>
                Pitch your business idea by voice or text.
            </p>
        </div>
        """
    )

    with gr.Row(equal_height=False):
        with gr.Column(scale=5, elem_classes=["panel-card"]):
            gr.HTML("<div class='section-title'>1. Pitch Your Venture</div>")

            mic = gr.Audio(
                sources=["microphone"],
                type="filepath",
                label=" Record Voice Pitch",
            )
            text = gr.Textbox(
                label=" Or Type / Refine Your Pitch",
                lines=4,
                placeholder="e.g., A mobile car-wash service in Dubai using water-recycling equipment and eco-friendly cleaning products...",
            )

            with gr.Row():
                go = gr.Button(" Evaluate Venture", variant="primary", scale=2)
                new = gr.Button("↺ Reset Session", variant="secondary", scale=1)

            gr.Examples(
                examples=[[p] for p in SAMPLE_PITCHES],
                inputs=[text],
                label=" Try a Sample Pitch",
            )

            gr.HTML("<div class='section-title' style='margin-top: 14px;'>2. Voice Output & Transcript</div>")
            voice_reply = gr.Audio(
                label=" Spoken Executive Summary",
                type="filepath",
                autoplay=True,
            )
            transcript = gr.Textbox(
                label=" Understood Pitch (Transcript)",
                lines=2,
                interactive=False,
                placeholder="Your transcribed voice or text input will appear here...",
            )
            voice_status = gr.Textbox(
                label="System & Audio Status",
                interactive=False,
                value="Ready",
            )

        # RIGHT COLUMN: Tabbed Analysis Dashboard
        with gr.Column(scale=7, elem_classes=["panel-card"]):
            gr.HTML("<div class='section-title'>3. Viability & Impact Report</div>")

            with gr.Tabs():
                with gr.Tab(" Full Assessment"):
                    answer = gr.Markdown(
                        value="<div class='empty-state'>Enter or speak a business pitch on the left to generate a financial & sustainability assessment.</div>",
                        elem_classes=["assessment-body"],
                    )

                with gr.Tab(" Assumptions & Missing Data"):
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("####  Modeling Assumptions")
                            assumptions_box = gr.Markdown(
                                value=format_list_card([], "Shown once the assessment runs.", "•")
                            )
                        with gr.Column():
                            gr.Markdown("####  Missing Inputs Needed")
                            missing_box = gr.Markdown(
                                value=format_list_card([], "Shown once the assessment runs.", "•")
                            )

                with gr.Tab(" Verified Evidence"):
                    gr.Markdown("Benchmarks, tariffs, and emission factors cited in this evaluation:")
                    evidence_box = gr.Markdown(value=evidence_markdown([]))

                with gr.Tab(" Agent Workflow Trace"):
                    trace_box = gr.Textbox(
                        lines=14,
                        interactive=False,
                        show_label=False,
                        placeholder="Agent execution logs will appear here after running an evaluation...",
                    )

    outputs = [
        session,
        transcript,
        answer,
        assumptions_box,
        missing_box,
        evidence_box,
        voice_reply,
        voice_status,
        trace_box,
    ]

    go.click(assess, inputs=[session, text, mic], outputs=outputs).then(
        lambda: (None, ""), outputs=[mic, text]
    )
    text.submit(assess, inputs=[session, text, mic], outputs=outputs).then(
        lambda: (None, ""), outputs=[mic, text]
    )
    new.click(
        reset,
        outputs=[
            session,
            transcript,
            answer,
            assumptions_box,
            missing_box,
            evidence_box,
            voice_reply,
            voice_status,
            trace_box,
            mic,
        ],
    )

if __name__ == "__main__":
    demo.launch()