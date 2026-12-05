"""
ui/streamlit_app.py  --  Streamlit test bench for GreenVenture (voice, pipeline, and tools).

Run from the project root:
    streamlit run ui/streamlit_app.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

# Make "agents", "tools", "graph", "voice" importable when started as `streamlit run ui/streamlit_app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from agents import agent as llm_module
from agents.agent import make_initial_state, run_pipeline_without_langgraph, source_link
from tools.tools import calculate_financials, calculate_scenarios
from tools.tools import get_grid_emission_factor, search_facts
from tools.tools import search_web
from voice import speech_to_text
from voice.text_to_speech import DEFAULT_VOICE, speak

try:
    from graph.workflow import graph as langgraph_workflow
except Exception as error:
    langgraph_workflow = None
    LANGGRAPH_LOAD_ERROR = str(error)
else:
    LANGGRAPH_LOAD_ERROR = None

API_KEY_NAMES = ("GROQ_API_KEY", "GOOGLE_API_KEY", "TAVILY_API_KEY", "BRAVE_API_KEY")

SAMPLE_VAGUE_PITCH = (
    "A mobile car-wash service in Dubai that wants to use water-recycling equipment "
    "and eco-friendly cleaning products."
)
SAMPLE_DETAILED_PITCH = (
    "A mobile car-wash service in Dubai that wants to use water-recycling equipment "
    "and eco-friendly cleaning products. My budget is AED 60,000. I expect 400 washes a month, "
    "charging AED 60 per wash. Variable cost is AED 12 per wash, fixed costs AED 9,000 a month, "
    "initial investment AED 45,000. Target customers are office workers and apartment residents. "
    "We use about 1,200 kWh a month."
)


def _init_session_state() -> None:
    if "orig_env" not in st.session_state:
        st.session_state.orig_env = {k: os.getenv(k, "") for k in API_KEY_NAMES}
    if "gv_session" not in st.session_state:
        st.session_state.gv_session = {"inputs": {}, "results": {}, "clarify_rounds": 0}
    if "history" not in st.session_state:
        st.session_state.history = []
    if "last_output" not in st.session_state:
        st.session_state.last_output = None
    if "live_api_runs" not in st.session_state:
        st.session_state.live_api_runs = 0
    if "pitch_draft" not in st.session_state:
        st.session_state.pitch_draft = ""


def _apply_credit_mode(offline_mode: bool, whisper_model: str, tts_voice: str) -> None:
    """Toggle API keys in-process so offline testing uses 0 LLM/search credits."""
    changed = False
    for key in API_KEY_NAMES:
        target = "" if offline_mode else st.session_state.orig_env.get(key, "")
        if os.environ.get(key, "") != target:
            if target:
                os.environ[key] = target
            else:
                os.environ.pop(key, None)
            changed = True
    if changed:
        llm_module._providers.cache_clear()

    if os.environ.get("WHISPER_MODEL") != whisper_model:
        os.environ["WHISPER_MODEL"] = whisper_model
        speech_to_text._model = None  # reload only when user changes model size

    os.environ["TTS_VOICE"] = tts_voice


def _save_audio_to_temp(uploaded_audio) -> str:
    """Persist UploadedFile (from st.audio_input or st.file_uploader) to a temp file."""
    name = getattr(uploaded_audio, "name", "recording.wav") or "recording.wav"
    suffix = Path(name).suffix or ".wav"
    tmp_dir = tempfile.mkdtemp(prefix="gv_audio_")
    path = os.path.join(tmp_dir, f"input{suffix}")
    with open(path, "wb") as f:
        f.write(uploaded_audio.getvalue())
    return path


def _evidence_markdown(items: list[dict]) -> str:
    if not items:
        return "_No evidence yet._"
    lines = []
    for f in items:
        sources = source_link(f.get("sources", []))
        value = f"{f['value']} {f['unit']}" if f.get("verified") else "**no verified value**"
        limitations = "; ".join(f.get("limitations", []))
        lines.append(
            f"- **{f['name']}**: {value} | {f.get('geography', 'n/a')}, {f.get('year') or 'undated'} "
            f"| {sources} | _{limitations}_"
        )
    return "\n".join(lines)


def _run_pipeline(pitch: str, use_langgraph: bool) -> dict:
    sess = st.session_state.gv_session
    state = make_initial_state(
        pitch,
        sess["inputs"],
        sess["results"],
        sess["clarify_rounds"],
    )
    if use_langgraph and langgraph_workflow is not None:
        return langgraph_workflow.invoke(state)
    return run_pipeline_without_langgraph(state)


def _reset_conversation() -> None:
    st.session_state.gv_session = {"inputs": {}, "results": {}, "clarify_rounds": 0}
    st.session_state.history = []
    st.session_state.last_output = None


def main() -> None:
    st.set_page_config(page_title="GreenVenture Test Bench", page_icon="🌱", layout="wide")
    _init_session_state()

    st.title("🌱 GreenVenture — Component & Voice Test Bench")
    st.caption(
        "Test the full LangGraph pipeline, Whisper STT, Edge-TTS, calculator, and fact sheet. "
        "Use **Offline / Rule-Based Mode** to verify everything with **0 API credits** before running live LLM calls."
    )

    # ---- Sidebar: Resource & Credit Controls ----
    with st.sidebar:
        st.header("Resource & Credit Controls")
        offline_mode = st.toggle(
            "Offline / Rule-Based Mode (0 API credits)",
            value=False,
            help="Temporarily disables Groq, Gemini, Tavily, and Brave keys in this session so you can test the full workflow without spending credits.",
        )

        use_langgraph = st.toggle(
            "Use LangGraph workflow",
            value=langgraph_workflow is not None,
            disabled=langgraph_workflow is None,
            help="Uncheck to run the plain-Python sequential runner instead of graph.workflow.",
        )
        if LANGGRAPH_LOAD_ERROR:
            st.warning(f"LangGraph unavailable ({LANGGRAPH_LOAD_ERROR}); using plain-Python runner.")

        st.divider()
        st.subheader("Voice Settings")
        enable_stt = st.toggle("Enable Whisper STT (local)", value=True)
        enable_tts = st.toggle("Enable Edge-TTS spoken reply", value=True)
        whisper_model = st.selectbox(
            "Whisper model (local CPU)",
            options=["tiny", "base", "small"],
            index=["tiny", "base", "small"].index(
                os.getenv("WHISPER_MODEL", "base") if os.getenv("WHISPER_MODEL", "base") in ("tiny", "base", "small") else "base"
            ),
            help="`tiny` is fastest; `base` is default.",
        )
        tts_voice = st.text_input("Edge-TTS voice", value=os.getenv("TTS_VOICE", DEFAULT_VOICE))

        _apply_credit_mode(offline_mode, whisper_model, tts_voice)

        st.divider()
        st.subheader("Active Providers")
        active_llm = llm_module.llm_available()
        st.write(f"- **LLM**: {'Online (Groq/Gemini)' if active_llm else 'Offline (Rule-based fallback)'}")
        st.write(f"- **Tavily / Brave**: {'Configured' if (os.getenv('TAVILY_API_KEY') or os.getenv('BRAVE_API_KEY')) else 'Off / No key'}")
        st.write(f"- **LangSmith**: {'On' if os.getenv('LANGSMITH_API_KEY') else 'Off'}")
        st.metric("Live API runs (this session)", st.session_state.live_api_runs)

        if st.button("New Conversation / Reset State", use_container_width=True):
            _reset_conversation()
            st.rerun()

    tab_pipeline, tab_voice, tab_tools = st.tabs(
        ["1. Full Pipeline (Voice + Text)", "2. Voice Lab (0 LLM Credits)", "3. Tools Sandbox (0 LLM Credits)"]
    )

    # ==================================================================================
    # TAB 1: FULL PIPELINE
    # ==================================================================================
    with tab_pipeline:
        if offline_mode:
            st.info("Offline / Rule-Based Mode is ON — 0 LLM or web-search credits will be used.")
        elif active_llm:
            st.warning("Live LLM Mode is ON — clicking **Evaluate** will call your configured LLM/Search APIs.")
        else:
            st.info("No LLM API keys detected in `.env` — running in rule-based fallback mode (0 credits).")

        col_in, col_out = st.columns([1, 1.5], gap="large")

        with col_in:
            st.subheader("Input (Voice or Text)")
            sample_c1, sample_c2 = st.columns(2)
            with sample_c1:
                if st.button("Load vague pitch", use_container_width=True):
                    st.session_state.pitch_draft = SAMPLE_VAGUE_PITCH
                    st.rerun()
            with sample_c2:
                if st.button("Load detailed pitch", use_container_width=True):
                    st.session_state.pitch_draft = SAMPLE_DETAILED_PITCH
                    st.rerun()

            mic_audio = st.audio_input("🎤 Record your pitch (microphone)")
            uploaded_audio = st.file_uploader(
                "Or upload an audio file",
                type=["wav", "mp3", "m4a", "ogg", "webm"],
                key="pipeline_audio_upload",
            )
            typed_pitch = st.text_area(
                "Or type / edit your pitch or follow-up answer",
                key="pitch_draft",
                height=130,
                placeholder=SAMPLE_VAGUE_PITCH,
            )

            run_clicked = st.button("Evaluate", type="primary", use_container_width=True)

            if run_clicked:
                pitch = (typed_pitch or "").strip()
                stt_status = ""
                audio_source = mic_audio or uploaded_audio

                if not pitch and audio_source is not None:
                    if not enable_stt:
                        st.error("Whisper STT is disabled in the sidebar. Enable it or type your pitch.")
                        pitch = ""
                    else:
                        with st.spinner("Transcribing audio locally with faster-whisper..."):
                            tmp_path = _save_audio_to_temp(audio_source)
                            pitch, stt_status = speech_to_text.transcribe_audio(tmp_path)

                if not pitch:
                    st.warning(stt_status or "Please record audio or type your business idea.")
                else:
                    with st.spinner("Running GreenVenture pipeline..."):
                        t0 = time.perf_counter()
                        result = _run_pipeline(pitch, use_langgraph)
                        elapsed = time.perf_counter() - t0

                    if active_llm or os.getenv("TAVILY_API_KEY") or os.getenv("BRAVE_API_KEY"):
                        st.session_state.live_api_runs += 1

                    st.session_state.gv_session = {
                        "inputs": result.get("inputs", st.session_state.gv_session["inputs"]),
                        "results": result.get("results", st.session_state.gv_session["results"]),
                        "clarify_rounds": result.get("clarify_rounds", st.session_state.gv_session["clarify_rounds"]),
                    }

                    audio_bytes = None
                    tts_status = "TTS skipped (disabled in sidebar)."
                    if enable_tts:
                        with st.spinner("Generating spoken summary with edge-tts..."):
                            mp3_path, tts_status = speak(result.get("spoken_summary", ""))
                        if mp3_path and os.path.exists(mp3_path):
                            audio_bytes = Path(mp3_path).read_bytes()

                    output_record = {
                        "pitch": pitch,
                        "elapsed": elapsed,
                        "stt_status": stt_status,
                        "tts_status": tts_status,
                        "audio_bytes": audio_bytes,
                        "result": result,
                    }
                    st.session_state.last_output = output_record
                    st.session_state.history.append({"pitch": pitch, "needs_clarification": result.get("needs_clarification")})

        with col_out:
            st.subheader("Assessment & Spoken Reply")
            last = st.session_state.last_output
            if last is None:
                st.info("Submit a voice recording or text pitch on the left to see the assessment.")
            else:
                res = last["result"]
                st.caption(
                    f"Completed in {last['elapsed']:.2f}s | "
                    f"Clarify rounds: {st.session_state.gv_session['clarify_rounds']} | "
                    f"Voice: {' | '.join(x for x in (last['stt_status'], last['tts_status']) if x)}"
                )
                st.text_input("Understood pitch / transcript", value=last["pitch"], disabled=True)

                if last["audio_bytes"]:
                    st.audio(last["audio_bytes"], format="audio/mp3")

                st.markdown(res.get("final_response", ""))

        if st.session_state.last_output is not None:
            res = st.session_state.last_output["result"]
            st.divider()
            c_assump, c_missing = st.columns(2)
            with c_assump:
                st.markdown("### Assumptions")
                assumptions = res.get("assumptions", [])
                st.markdown("\n".join(f"- {a}" for a in assumptions) if assumptions else "_Shown once the assessment runs._")
            with c_missing:
                st.markdown("### Missing Inputs")
                missing = res.get("missing_inputs", [])
                st.markdown("\n".join(f"- {m}" for m in missing) if missing else "_Nothing essential missing._")

            st.markdown("### Evidence & Sources")
            st.markdown(_evidence_markdown(res.get("evidence_list", [])))

            with st.expander("Workflow Trace & Session State Inspector", expanded=False):
                st.markdown("**Execution Log**")
                st.code("\n".join(res.get("log", [])) or "(empty)")
                st.markdown("**Changed Fields & Recalculation Plan**")
                st.json({
                    "changed_fields": res.get("changed_fields", []),
                    "recalc": res.get("recalc", {}),
                    "clarify_rounds": st.session_state.gv_session["clarify_rounds"],
                })
                st.markdown("**Accumulated Known Inputs**")
                st.json(st.session_state.gv_session["inputs"])

    # ==================================================================================
    # TAB 2: VOICE LAB (0 LLM CREDITS)
    # ==================================================================================
    with tab_voice:
        st.subheader("Voice Components Test (No LLM or Search Credits Used)")
        v_col1, v_col2 = st.columns(2, gap="large")

        with v_col1:
            st.markdown("#### 1. Speech-to-Text (`faster-whisper` local)")
            lab_mic = st.audio_input("Record test audio", key="lab_mic")
            lab_file = st.file_uploader(
                "Or upload audio file",
                type=["wav", "mp3", "m4a", "ogg", "webm"],
                key="lab_file",
            )
            sample_audio_path = ROOT_DIR / "voice" / "test_audio.wav.m4a"
            use_sample = False
            if sample_audio_path.exists():
                use_sample = st.checkbox(f"Use bundled sample ({sample_audio_path.name})")

            if st.button("Transcribe Audio", key="btn_stt", use_container_width=True):
                target_path = None
                if use_sample:
                    target_path = str(sample_audio_path)
                elif lab_mic is not None:
                    target_path = _save_audio_to_temp(lab_mic)
                elif lab_file is not None:
                    target_path = _save_audio_to_temp(lab_file)

                if not target_path:
                    st.warning("Record audio, upload a file, or select the bundled sample first.")
                else:
                    with st.spinner(f"Transcribing with Whisper ({whisper_model})..."):
                        t0 = time.perf_counter()
                        text, msg = speech_to_text.transcribe_audio(target_path)
                        dt = time.perf_counter() - t0
                    st.success(f"{msg} ({dt:.2f}s)")
                    st.text_area("Transcript", value=text, height=120)

        with v_col2:
            st.markdown("#### 2. Text-to-Speech (`edge-tts`)")
            tts_text = st.text_area(
                "Text to speak",
                value="Here is your GreenVenture summary. Estimated monthly profit is 10,200 dirhams.",
                height=120,
            )
            if st.button("Generate Speech", key="btn_tts", use_container_width=True):
                with st.spinner("Synthesizing MP3 with edge-tts..."):
                    t0 = time.perf_counter()
                    mp3_path, tts_msg = speak(tts_text)
                    dt = time.perf_counter() - t0
                if mp3_path and os.path.exists(mp3_path):
                    st.success(f"{tts_msg} ({dt:.2f}s)")
                    st.audio(Path(mp3_path).read_bytes(), format="audio/mp3")
                else:
                    st.error(tts_msg)

    # ==================================================================================
    # TAB 3: TOOLS SANDBOX (0 LLM CREDITS)
    # ==================================================================================
    with tab_tools:
        st.subheader("Deterministic Tools & Evidence Sandbox")
        t_col1, t_col2 = st.columns(2, gap="large")

        with t_col1:
            st.markdown("#### Financial Calculator (`tools/tools.py`)")
            price = st.number_input("Price per unit (AED)", min_value=0.0, value=60.0, step=5.0)
            qty = st.number_input("Quantity per month", min_value=0.0, value=400.0, step=10.0)
            var_cost = st.number_input("Variable cost per unit (AED)", min_value=0.0, value=12.0, step=1.0)
            fixed_cost = st.number_input("Fixed costs monthly (AED)", min_value=0.0, value=9000.0, step=500.0)
            invest = st.number_input("Initial investment (AED)", min_value=0.0, value=45000.0, step=1000.0)

            calc_inputs = {
                "price_per_unit": price,
                "quantity_per_month": qty,
                "variable_cost_per_unit": var_cost,
                "fixed_costs_monthly": fixed_cost,
                "initial_investment": invest,
            }
            fin = calculate_financials(calc_inputs)
            scen = calculate_scenarios(calc_inputs)
            st.json({"financials": fin, "scenarios": scen})

        with t_col2:
            st.markdown("#### Fact Sheet Lookup (`tools/tools.py`)")
            loc = st.text_input("Location for grid emission factor", value="Dubai")
            st.json(get_grid_emission_factor(loc))

            fact_query = st.text_input("Search fact sheet", value="electricity water waste")
            if fact_query.strip():
                st.json(search_facts(fact_query, limit=5))

            st.markdown("#### Web Search (`tools/tools.py`)")
            ws_query = st.text_input("Search query (uses 1 Tavily/Brave credit when clicked)", value="Dubai DEWA grid emission factor")
            if st.button("Run Web Search", key="btn_web_search"):
                if offline_mode:
                    st.warning("Offline Mode is ON. Turn it off in the sidebar to test live web search.")
                else:
                    res = search_web(ws_query)
                    if res.get("status") == "ok":
                        st.session_state.live_api_runs += 1
                    st.json(res)


if __name__ == "__main__":
    main()
