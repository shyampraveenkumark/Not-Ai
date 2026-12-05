# 🌱 GreenVenture: voice-first sustainable business advisor

AI Tech Fest 2026, Challenge 3. Describe a business idea by voice or text. GreenVenture checks whether it can be profitable **and** what its environmental impact is, suggests greener alternatives, and is strict about honesty: unknown figures stay unknown, every number is either calculated by Python from *your* inputs or comes from a sourced fact sheet, and it never makes carbon-neutral claims.

## What is in the box

| Folder / file | Purpose |
|---|---|
| `agents/agent.py` | Model setup, orchestrator and the specialist agents |
| `graph/workflow.py` | Shared LangGraph state and the workflow (3 agents run in parallel) |
| `tools/tools.py` | All financial arithmetic, fact-sheet lookup, PDF export, optional web search |
| `data/` | Fact sheet, sources, readable PDF, and `original/` for source documents |
| `voice/` | faster-whisper (speech-to-text) and edge-tts (text-to-speech) |
| `ui/app.py`, `ui/streamlit_app.py` | Gradio interface, and a Streamlit interface/test bench |
| `tests/` | Unit and scenario tests (run with no API keys) |
| `langgraph.json` | LangGraph Studio configuration |

## Setup on Windows (PowerShell)

Install Python 3.12 from python.org (tick "Add python.exe to PATH"). Open PowerShell in the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

If PowerShell refuses to run the activation script, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

The ZIP contains a `.env` with **blank** keys. Paste your own keys into it. Never share the filled-in file.

### Add API keys (all optional)

Open `.env` in Notepad or VS Code and paste your keys after the `=` signs. See `API_GUIDE.md` for where to get them.

| Key | Needed? | What happens without it |
|---|---|---|
| `GROQ_API_KEY` | **Recommended** | Offline mode: inputs are read with simple rules and qualitative text uses a built-in library. Numbers and checks are unaffected. |
| `GOOGLE_API_KEY` | Optional | No backup model |
| `TAVILY_API_KEY` / `BRAVE_API_KEY` | Optional | Only the fact sheet and your inputs are used |
| `LANGSMITH_API_KEY` | Optional | Tracing is switched off automatically |
| `CLIMATIQ_API_KEY` | Not used yet | Reserved |

### Run the app

```powershell
python ui/app.py
# or the Streamlit interface:
streamlit run ui/streamlit_app.py
```
Open the local address that Gradio prints (usually http://127.0.0.1:7860). The first time you use the microphone, faster-whisper downloads the model named in `WHISPER_MODEL` (default `base`); set `ENABLE_VOICE=false` to switch voice off.

### Run the tests

```powershell
pytest -q
```

### LangGraph Studio (optional)

```powershell
langgraph dev
```
This reads `langgraph.json` and opens Studio in your browser. The graph is called `greenventure`. Use the input keys `user_text` (and optionally `previous_inputs`, `previous_results`, `clarify_rounds`). If `langgraph dev` complains about packaging the project, tell it to install from `requirements.txt` or add a minimal `pyproject.toml`; this was not testable in the build environment.

## Try it

**Pitch 1 (vague, triggers clarification questions):**
> A mobile car-wash service in Dubai that wants to use water-recycling equipment and eco-friendly cleaning products.

GreenVenture asks 2 to 3 questions (budget, scale, target customers). Answer them, or say "just estimate".

**Pitch 2 (complete, shows the full assessment):**
> A mobile car-wash service in Dubai that wants to use water-recycling equipment and eco-friendly cleaning products. My budget is AED 60,000. I expect 400 washes a month, charging AED 60 per wash. Variable cost is AED 12 per wash, fixed costs AED 9,000 a month, initial investment AED 45,000. Target customers are office workers and apartment residents. We use about 1,200 kWh a month.

Then change something and watch only the affected parts recalculate:
- "My budget is now AED 40,000." (business agent only)
- "Actually I will operate in Sharjah." (environment: the Dubai emission factor no longer applies)
- "The recycling system has an extra investment of AED 15,000 and saves AED 500 a month." (quantified green comparison, from YOUR figures)

## How it works

```
START -> plan --(missing info)--> clarify -> END
           \--(ready)--> business ----\
                         environmental --> combine -> innovation -> validation -> finalize -> END
                         evidence ------/     (the three on the left run in parallel)
```
1. **plan** (orchestrator) reads the message, merges it with earlier inputs, finds missing information and *changed* inputs, and decides who recalculates.
2. **business / environmental / evidence** run in parallel. Business uses `tools/tools.py`; environmental only quantifies what has user activity data AND a verified factor; evidence searches the fact sheet first, then (if keys exist) the web.
3. **combine** gathers their results; **innovation** suggests greener alternatives (qualitative unless you supply figures); **validation** removes unsupported numbers/claims from language-model text and checks provenance, geography and units; **finalize** writes the report from the checked results.

## Honest limitations

* **Test coverage:** the automated tests run the agents through a plain-Python runner with no API keys. Run the LangGraph workflow, a live model call, the UI and voice on your own machine before presenting.
* **Sources:** the DEWA 2025 grid factor (0.3833) was read in DEWA's report. Many other values come from the team reference sheet or official-page excerpts; the evidence table says which. Save the originals in `data/original/` and confirm them.
* **No verified factor yet** for water supply, waste disposal emissions, or operating-cost benchmarks, so these are not estimated.
* The car-wash water table uses typical ranges, not your equipment data. The diesel van factor is assumed unless you state the vehicle type.
* The "low/likely/high" scenarios vary only the quantity sold (±30% unless you give your own range).
* Tax checkpoints compare 12 x the monthly estimate with thresholds; they are not tax advice.
* Dubai (DEWA) tariffs and factors are not UAE-wide.
* **Free tiers and licences:** read each provider's current terms before commercial use. edge-tts is an unofficial client for Microsoft's online voices.
* Results are decision support, not financial, legal or environmental-compliance advice.
