# Prompt chain

Language-model calls are used only for words. Every prompt below ends the same way: the reply is parsed, validated and screened by Python before it reaches the user. With no API key each step has a rule-based fallback.

## Per-turn chain

| # | Node / agent | Prompt (file) | Input | Output | Fallback without LLM |
|---|---|---|---|---|---|
| 1 | Orchestrator `plan` | `EXTRACT_SYSTEM` (`agents/agent.py`) | latest message + known inputs | JSON of inputs (null when not stated) | regular expressions (`extract_inputs_by_rules`) |
| 2 | Business Model | `BUSINESS_SYSTEM` (`agents/agent.py`) | idea, location, customers | JSON: customers, value proposition, revenue streams (no numbers) | restate user's customers; "offline mode" notice |
| 3 | Environmental Impact | `ENV_SYSTEM` (`agents/agent.py`) | idea | JSON: one qualitative sentence per category | keyword rules (`_fallback_notes`) |
| 4 | Evidence Research | none (fact-sheet keyword search; web search via Tavily/Brave) | topics | facts with sources; web leads (unverified) | fact sheet only |
| 5 | Green Innovation | `INNOVATION_SYSTEM` (`agents/agent.py`) | idea, location, environmental notes | JSON: up to 4 alternatives (no numbers, no savings claims) | rule-based `LIBRARY` |
| 6 | Validation | none (deterministic Python) | all results | cleaned text, issue list | n/a |
| 7 | Orchestrator `finalize` | none (deterministic template) | checked results | Markdown report + spoken summary | n/a |

Arithmetic (steps 2 and 5 numbers, environmental totals, scenarios) is done by `tools/tools.py` and the environmental agent in Python, never by a prompt.

## Prompts (verbatim summaries)

**1. Input extraction.** "You extract business information for GreenVenture from the user's latest message. Reply with JSON using ONLY these keys (null when not stated; NEVER guess): business_idea, location, target_customers, budget_aed, scale_quantity_per_month, quantity_low/high, price_per_unit, variable_cost_per_unit, fixed_costs_monthly, initial_investment, electricity_kwh_month, water_litres_month, waste_kg_month, transport_km_month, green_extra_investment, green_monthly_cost_change, wants_estimate_now. Amounts are in AED; convert USD at 3.6725."

**2. Business model.** "Given a business idea reply with JSON {target_customers, value_proposition, revenue_streams}. Plain words only, NO numbers, prices, costs or savings, NO sustainability claims such as 'carbon neutral'. Reuse the user's own words for customers."

**3. Environmental.** "For each of energy, water, waste, materials, transport, end_of_life give ONE short qualitative sentence on where impact is likely to come from. NO numbers, percentages, savings or reduction claims; NO 'carbon neutral' or 'eco-friendly'. Say 'likely' or 'may' because no measurements exist."

**5. Innovation.** "Suggest up to 4 practical greener alternatives as JSON {alternatives:[{name, what_changes, environmental_benefit, financial_tradeoff}]}. No numbers, percentages or monetary amounts; claim no saving, reduction or payback; use 'may' or 'could'; describe the KIND of cost and say it must be confirmed with supplier quotes."

## Post-processing guarantees (validation agent)
1. Sentences containing digits or banned phrases are removed from all language-model text.
2. Financial and emission figures must carry `calculated_by = "python"`.
3. The Dubai grid factor is applied only to Dubai locations and must show its unit.
4. Only fact-sheet values with a `verified` status can be used as numbers.
5. Unsupported claims in the user's pitch are flagged, not repeated as facts.
6. Missing information is listed in the report.
