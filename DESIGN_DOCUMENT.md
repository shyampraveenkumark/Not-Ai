# GreenVenture: Design Document

**Team:** <names> · **Challenge 3:** AI-powered sustainable business advisor · **Repository:** <link>

## 1. Problem and principle
Entrepreneurs want to know whether an idea can be profitable *and* low-impact. General chatbots answer fluently but invent figures and make unsupported sustainability claims. GreenVenture follows one principle: **the language model may write words, but it may not calculate, and it may not assert facts that are not in a source.** Unknown figures are reported as unknown.

## 2. Architecture
One orchestrator and five specialist agents on a LangGraph workflow:

`START → plan → [business ‖ environmental ‖ evidence] → combine → innovation → validation → finalize → END`
(`plan → clarify → END` when important information is missing)

| Agent | Responsibility | Data it may use |
|---|---|---|
| Orchestrator (`plan`, `clarify`, `combine`, `finalize`) | reads the pitch, merges inputs across turns, asks 2–3 questions, detects changed inputs and which agents must recalculate, writes the final report | LLM (extraction only) or rules |
| Business Model | customers, value proposition, revenue streams (words); revenue, costs, profit, margin, payback, scenarios (numbers) | user inputs, `tools/tools.py` |
| Environmental Impact | energy, water, waste, carbon, materials, transport, end-of-life | user activity data + verified fact-sheet factors |
| Evidence Research | fact sheet first, optional web search; returns source, URL, year, geography, units, limitations | `data/fact_sheet.json`, Tavily/Brave |
| Green Innovation | greener alternatives and financial trade-offs | results of the above; user's own green figures |
| Validation & Honesty | screens text, checks provenance, geography, units, verified sources, greenwashing | all results |

The three middle agents run **in parallel** and return to the workflow at `combine` before innovation runs. There is no separate report-synthesis agent: `finalize` assembles the report from checked Python results.

## 3. Shared state and routing
`graph/workflow.py` holds one state dictionary (inputs, results of each agent, final response, a `log` trace). `plan` sets `recalc` flags by comparing new inputs with previous ones (e.g. a changed budget recalculates only the business agent; a changed location recalculates environment and evidence); agents reuse previous results otherwise. A conditional edge routes to `clarify` or fans out to the three agents.

## 4. Calculations
`tools/tools.py` implements revenue = price × quantity; variable costs = unit cost × quantity; total costs = fixed + variable; profit = revenue − total costs; margin = profit / revenue × 100; simple payback = investment / monthly profit. Missing values are never treated as zero; negative inputs are rejected; payback is not calculated when profit ≤ 0; every result states that the simple calculation excludes financing, depreciation, tax and working capital. Scenarios (low/likely/high) require all five inputs and vary only the quantity (user's range, else ±30% labelled as an assumption).

## 5. Fact sheet and evidence
`data/fact_sheet.json` and `data/sources.json` are UAE/Dubai-focused. A number is stored only if seen in an official source; otherwise `null` with a status (`unknown_not_sourced`, `needs_verification`). Each item keeps source IDs, year, geography, unit and limitations. The Dubai grid factor used is the DEWA 2025 value (0.3833 kg CO2e/kWh), confirmed in the DEWA Sustainability Report 2025. Web search results are leads, never verified evidence.

## 6. Environmental assessment
A category is quantified only when the user supplies activity data **and** a verified factor applies to the location (the DEWA factor applies to Dubai only). Otherwise the category is reported as "activity data missing", "factor missing" or "qualitative only". The carbon total states exactly which categories it covers.

## 7. Honesty and anti-greenwashing
Validation removes any language-model sentence containing a digit or a phrase such as "carbon neutral", "net zero", "eco-friendly", "100%"; flags such claims in the user's own pitch; blocks the report if a number lacks Python provenance, a Dubai factor is applied elsewhere, or an unverified value is used. Greener alternatives never claim savings; a quantified comparison appears only from figures the user provides.

## 8. Voice and interface
Gradio app: microphone (faster-whisper, local) or typed input; shows the transcript, assessment, assumptions, missing inputs and evidence; reads a short summary aloud (edge-tts). Voice failure falls back to text.

## 9. Robustness
All API keys are optional. Without an LLM the system runs in rule-based offline mode; if Groq fails, Gemini is tried; if web search fails, the fact sheet is used. LangSmith tracing turns off automatically without a key.

## 10. Limitations and next steps
Fact sheet needs original documents archived and more verified factors (water supply, waste, operating costs); single-currency (AED); scenarios vary quantity only; simple payback; Climatiq/NASA POWER/World Bank integrations are not wired in. Decision-support only, not professional advice.
