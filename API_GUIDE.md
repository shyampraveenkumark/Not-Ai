# API guide

GreenVenture starts with **every key blank**. Keys only add features. Put keys in `.env` (never in code, never in Git).

> Free-tier limits and licence terms change often and I could not check them from the build environment. **Read each provider's current terms before relying on a free tier, and especially before commercial use.** Do not assume a free tier allows commercial use.

## Which keys to get first

| Priority | Key | Why | Cost |
|---|---|---|---|
| 1 (recommended) | `GROQ_API_KEY` | Main language model: reads your pitch and writes qualitative text | Free tier available (limits change) |
| 2 (nice to have) | `TAVILY_API_KEY` | Web research for facts not in the fact sheet | Free tier available |
| 3 (optional) | `LANGSMITH_API_KEY` | See every step of the workflow in a trace viewer (great for the demo and design document) | Free developer tier available |
| 4 (optional) | `GOOGLE_API_KEY` | Backup model if Groq fails or is rate-limited | Free tier available in Google AI Studio |
| 5 (optional) | `BRAVE_API_KEY` | Search fallback if Tavily fails | Check current plans |
| not used yet | `CLIMATIQ_API_KEY` | Emission-factor database (reserved for future work) | Check current plans |

## Registration links

| Service | Where | Notes |
|---|---|---|
| Groq | https://console.groq.com/ → API Keys | Model name is set by `GROQ_MODEL` in `.env` (default `openai/gpt-oss-120b`); if Groq retires it, pick a current model from their model list |
| Google Gemini | https://aistudio.google.com/apikey | Model set by `GEMINI_MODEL` (default `gemini-3.6-flash`; check current names). Free-tier data-use terms differ from paid: read them |
| Tavily | https://tavily.com/ | Used for web search leads |
| Brave Search API | https://brave.com/search/api/ | Fallback search |
| LangSmith | https://smith.langchain.com/ → Settings → API Keys | Set `LANGSMITH_API_KEY`; project name `GreenVenture` |
| Climatiq | https://www.climatiq.io/ | Not wired into the code yet |

## Data sources that need no key (for the team to read, not wired in)

| Source | Use | Notes |
|---|---|---|
| NASA POWER https://power.larc.nasa.gov/ | Solar and weather data (e.g. for solar-panel ideas) | Check its data-use terms |
| Open-Meteo https://open-meteo.com/ | Weather | Its free API is for non-commercial use; commercial use needs a paid plan |
| World Bank https://data.worldbank.org/ | National indicators | Check dataset licence |
| OpenAlex https://openalex.org/ | Academic papers to cite | Free API |
| DEWA, Dubai Municipality, MoCCAE, FCSC, FTA (links in `data/sources.json`) | Official UAE numbers for the fact sheet | Save PDFs into `data/original/` |

## Voice (no keys)

* **faster-whisper**: runs on your computer. First use downloads the model chosen by `WHISPER_MODEL` (`tiny` is fastest, `base` default, `small` is more accurate but slower).
* **edge-tts**: needs internet; uses Microsoft Edge's online voices through an unofficial client. Change the voice with `TTS_VOICE` (e.g. `en-GB-SoniaNeural`).

## Checking that keys work

```powershell
python -c "from agents.agent import llm_available; print('LLM configured:', llm_available())"
```
`False` means the app runs in offline mode (rule-based text; all calculations and checks still work).
