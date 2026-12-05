# AI use declaration (template)

Fill in the <angle-bracket> parts. Every team member should read and agree with this text before submission. Edit anything that is not true for your team.

**Project:** GreenVenture, AI Tech Fest 2026, Challenge 3
**Team members:** <name 1>, <name 2>, <name 3>, <name 4>
**Date:** <date>

## 1. AI used to build the project
| Tool | Used for | What the team did with the output |
|---|---|---|
| <e.g. Claude (Anthropic)> | Generated the first version of the project code, tests and documentation from the team's specification | <reviewed, ran, edited, tested: describe honestly> |
| <other assistant, if any> | <purpose> | <review done> |

Parts written or substantially changed by humans: <list files or tasks>
Parts that were AI-generated and **not** yet independently verified: <e.g. LangGraph wiring, Gradio UI, voice modules until the team ran them>

## 2. AI used inside the product (at run time)
| Component | Provider / model | Purpose | What it is NOT allowed to do |
|---|---|---|---|
| Language model | Groq (<model name used>); optional Google Gemini backup | reads the user's pitch into structured inputs; writes qualitative text (customers, value proposition, alternatives) | calculate figures, invent data, make sustainability claims |
| Speech-to-text | faster-whisper (<model size>), local | transcribe the user's voice | n/a |
| Text-to-speech | edge-tts (Microsoft Edge online voices) | read a short summary aloud | n/a |
| Web search | Tavily / Brave (optional) | find leads | provide verified evidence (results are marked unverified) |
| Tracing | LangSmith (optional) | developer observability | n/a |

Data sent to third parties when keys are set: the user's pitch text and extracted details (Groq/Gemini), search queries (Tavily/Brave), trace data (LangSmith), text for speech (Microsoft). <State whether you tell users and how.>

## 3. Data and sources
* The fact sheet uses figures from official UAE/Dubai sources listed in `data/sources.json`. <Describe how the team verified each value against the original document, who did it, and when.>
* Values not verified are left empty (`null`) and are not used.
* Items the team added or changed: <list>

## 4. Safeguards
* All financial arithmetic is performed by Python (`tools/tools.py`).
* Language-model text is screened for numbers and unsupported sustainability claims (`agents/agent.py`).
* The system states assumptions first, lists missing inputs, and never presents search snippets as verified evidence.

## 5. Limitations the team acknowledges
<e.g. small fact sheet, simple payback, not professional advice, Dubai-only factors>

## 6. Human responsibility
We, the team, take responsibility for the submitted project, have reviewed the AI-generated material, and can explain how it works.

| Name | Role | Signature / date |
|---|---|---|
| <name 1> | Integration and Orchestrator | |
| <name 2> | Business Model and Calculator | |
| <name 3> | Environment and Green Innovation | |
| <name 4> | Evidence, Voice and UI | |

## 7. Test cases contributed (each member adds at least one)
| Member | Test case added (file / name) | What it checks |
|---|---|---|
| <name 1> | | |
| <name 2> | | |
| <name 3> | | |
| <name 4> | | |
