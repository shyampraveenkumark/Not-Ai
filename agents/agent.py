from __future__ import annotations

import json
import os
import re
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()
if not os.getenv("LANGSMITH_API_KEY"):
    # tracing is on by default in .env, but without a key it would only print errors
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"


DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_GEMINI_MODEL = "gemini-3.6-flash"
# model names the provider has switched off: an old .env must not silently break the app
RETIRED_MODELS = {"llama-3.3-70b-versatile", "llama-3.1-8b-instant", "gemini-2.0-flash", "gemini-2.0-flash-001",
                  "gemini-2.0-flash-lite"}
_LAST = {"used": None, "error": None}


def model_name(env_key: str, default: str) -> str:
    """Model id from .env. Drops stray text after the id and replaces retired models."""
    parts = (os.getenv(env_key) or "").split()
    name = parts[0] if parts else default
    return default if name in RETIRED_MODELS else name


@lru_cache(maxsize=1)
def _providers() -> list:
    """Chat models for every configured provider, main first."""
    models = []
    if os.getenv("GROQ_API_KEY"):
        try:
            from langchain_groq import ChatGroq

            name = model_name("GROQ_MODEL", DEFAULT_GROQ_MODEL)
            models.append((f"Groq {name}", ChatGroq(model=name, temperature=0, timeout=60, max_retries=1)))
        except Exception as error:
            _LAST["error"] = f"Groq could not be loaded ({type(error).__name__})"
            print(f"[llm] Groq not available: {error}")
    if os.getenv("GOOGLE_API_KEY"):
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            name = model_name("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
            models.append((f"Gemini {name}", ChatGoogleGenerativeAI(model=name, temperature=0, timeout=60, max_retries=1)))
        except Exception as error:
            _LAST["error"] = f"Gemini could not be loaded ({type(error).__name__})"
            print(f"[llm] Gemini not available: {error}")
    return models


def llm_available() -> bool:
    return bool(_providers())


def llm_status() -> str:
    """One honest line about which model wrote the text."""
    if not (os.getenv("GROQ_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        return "AI text: offline mode (no language model key set); built-in rule-based text was used."
    if _LAST["used"]:
        return f"AI text: {_LAST['used']}."
    return f"AI text: the language model could not be reached ({_LAST['error'] or 'no reply'}); built-in rule-based text was used."


def _reply_text(content) -> str:
    """Some providers return a list of content blocks instead of a string."""
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def ask_llm(system: str, user: str) -> str | None:
    """Ask the first working provider. Returns the text, or None if no model is available / all fail."""
    for name, model in _providers():
        try:
            reply = model.invoke([("system", system), ("user", user)])
            text = _reply_text(reply.content)
            if text.strip():
                _LAST.update(used=name, error=None)
                return text
        except Exception as error:
            _LAST.update(used=None, error=f"{name}: {type(error).__name__}")
            print(f"[llm] {name} failed ({type(error).__name__}: {error}); trying next provider")
    return None


def ask_llm_json(system: str, user: str) -> dict | None:
    """Like ask_llm but parses ONE JSON object from the reply. Returns None if it cannot be parsed."""
    text = ask_llm(system + "\nReply with ONE valid JSON object and nothing else.", user)
    if not text:
        return None
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None



from tools import tools as calculator

BUSINESS_SYSTEM = """You are the Business Model Agent of GreenVenture, a calm UAE business advisor.
Given a business idea, reply with JSON: {"target_customers": "...", "value_proposition": "...", "revenue_streams": ["...", "..."]}.
Rules: plain words only, NO numbers, NO prices, NO cost or savings figures, NO sustainability claims such as 'carbon neutral'.
If the user already named their target customers, reuse their words."""


def _qualitative(inputs: dict) -> dict:
    idea = inputs.get("business_idea") or ""
    reply = ask_llm_json(BUSINESS_SYSTEM, f"Business idea: {idea}\nLocation: {inputs.get('location')}\nTarget customers given by user: {inputs.get('target_customers')}")
    if reply and reply.get("value_proposition"):
        streams = reply.get("revenue_streams") or []
        return {
            "target_customers": str(reply.get("target_customers", "")),
            "value_proposition": str(reply.get("value_proposition", "")),
            "revenue_streams": [str(s) for s in streams][:5] if isinstance(streams, list) else [],
            "source": "language model (qualitative text only)",
        }
    # fallback without an LLM: restate what the user said, do not invent
    return {
        "target_customers": inputs.get("target_customers") or "Not specified yet: please tell me who your customers will be.",
        "value_proposition": "Not drafted: no AI model reply was available. Your pitch is shown at the top of this report.",
        "revenue_streams": ["Fees for the service or product you described (price per unit: see the financial inputs)."],
        "source": "rule-based fallback (no AI model reply)",
    }


def _tax_check(financials: dict) -> list[str]:
    """VAT and corporate-tax checkpoints: 12 x the monthly estimate against fact-sheet thresholds."""
    revenue, profit = financials.get("revenue"), financials.get("profit")
    value = lambda fact_id: (calculator.get_fact(fact_id) or {}).get("value")
    out = []
    if revenue is not None:
        annual = revenue * 12
        mandatory, voluntary = value("uae_vat_registration_mandatory"), value("uae_vat_registration_voluntary")
        if annual > mandatory:
            status = f"above the AED {mandatory:,.0f} mandatory registration threshold"
        elif annual > voluntary:
            status = f"above the AED {voluntary:,.0f} voluntary threshold and not above the AED {mandatory:,.0f} mandatory one"
        else:
            status = f"not above the AED {voluntary:,.0f} voluntary registration threshold"
        out.append(f"VAT ({value('uae_vat_standard_rate')}% standard rate): estimated annual revenue AED {annual:,.0f} is {status}.")
    if profit is not None:
        annual, band, rate = profit * 12, value("uae_corporate_tax_zero_band"), value("uae_corporate_tax_rate_above")
        position = "within" if annual <= band else "above"
        out.append(f"Corporate tax: estimated annual profit AED {annual:,.0f} is {position} the 0% band (up to AED {band:,.0f}; "
                   f"{rate}% applies above it). Accounting profit is not the same as taxable income.")
    return out


def business_node(state: dict) -> dict:
    inputs = state.get("inputs", {})
    previous = (state.get("previous_results") or {}).get("business")
    if previous and not state.get("recalc", {}).get("business", True):
        return {"business": previous, "log": ["business: inputs unchanged, previous result reused"]}

    fin_inputs = {
        "price_per_unit": inputs.get("price_per_unit"),
        "quantity_per_month": inputs.get("scale_quantity_per_month"),
        "variable_cost_per_unit": inputs.get("variable_cost_per_unit"),
        "fixed_costs_monthly": inputs.get("fixed_costs_monthly"),
        "initial_investment": inputs.get("initial_investment"),
    }
    financials = calculator.calculate_financials(fin_inputs)
    scenarios = calculator.calculate_scenarios(fin_inputs, inputs.get("quantity_low"), inputs.get("quantity_high"))

    # budget check (python arithmetic)
    budget, investment = inputs.get("budget_aed"), inputs.get("initial_investment")
    budget_check = None
    if isinstance(budget, (int, float)) and isinstance(investment, (int, float)):
        gap = investment - budget
        budget_check = {"within_budget": gap <= 0, "shortfall": max(gap, 0.0), "headroom": max(-gap, 0.0)}

    return {"business": {
        "tax_check": _tax_check(financials),
        "qualitative": _qualitative(inputs),
        "financials": financials,
        "scenarios": scenarios,
        "budget_check": budget_check,
        "financial_inputs_used": fin_inputs,
    }, "log": [f"business: financial status = {financials['status']}"]}



from tools import tools as fact_sheet

CATEGORY_LABELS = {
    "energy": "Energy", "water": "Water", "waste": "Waste", "carbon": "Carbon emissions",
    "materials": "Materials", "transport": "Transport", "end_of_life": "End-of-life",
}

# category -> (input key, unit of the input, fact-sheet id of the emission factor, divisor to match factor unit)
ACTIVITY = {
    "water": ("water_litres_month", "litres/month", "water_supply_emission_factor", 1000.0),   # factor is per m3
    "waste": ("waste_kg_month", "kg/month", "waste_disposal_emission_factor", 1.0),            # factor is per kg
    "transport": ("transport_km_month", "km/month", "transport_emission_factor_van", 1.0),     # factor is per km
}

ENV_SYSTEM = """You are the Environmental Impact Agent of GreenVenture. For the business idea, reply with JSON whose keys are
energy, water, waste, materials, transport, end_of_life. Each value: ONE short sentence (qualitative) on where the
environmental impact is likely to come from. Rules: NO numbers, NO percentages, NO savings or reduction claims,
NO words like 'carbon neutral' or 'eco-friendly'. Say 'likely' or 'may' because no measurements are available."""


def _fallback_notes(idea: str) -> dict:
    text = idea.lower()
    notes = {
        "energy": "Equipment, lighting and cooling or heating are likely electricity users; actual use needs to be measured or estimated.",
        "water": "Water use depends on the process; activity data is needed.",
        "waste": "Packaging, consumables and process waste are likely; quantities are unknown.",
        "materials": "Inputs, consumables and packaging carry embodied impacts that need supplier data.",
        "transport": "Deliveries, commuting or vehicle trips may add emissions; distances are unknown.",
        "end_of_life": "Equipment, packaging and unsold stock need a plan for reuse, recycling or disposal.",
    }
    if "wash" in text:
        notes["water"] = "Vehicle washing is typically water-intensive; actual use depends on the method and equipment."
        notes["waste"] = "Wash water can carry detergents, oils and grit that need proper collection and treatment."
        notes["materials"] = "Cleaning chemicals, cloths and consumables are the main material inputs."
        notes["energy"] = "Pumps, pressure washers, vacuums and any water-treatment equipment use power or fuel."
    if "mobile" in text or "delivery" in text or "van" in text:
        notes["transport"] = "A mobile or delivery service burns vehicle fuel (or battery power) travelling between customers."
    if any(w in text for w in ("cafe", "café", "restaurant", "coffee", "food", "bakery")):
        notes["energy"] = "Refrigeration, cooking and air-conditioning are likely the main electricity users."
        notes["waste"] = "Food waste and single-use packaging are likely the main waste streams."
        notes["materials"] = "Ingredients and packaging dominate the material footprint."
    return notes


def _quantify_energy(inputs: dict) -> dict:
    kwh = inputs.get("electricity_kwh_month")
    if kwh is None:
        return {"status": "activity_data_missing", "needed": "monthly electricity use in kWh"}
    if not isinstance(kwh, (int, float)) or kwh < 0:
        return {"status": "invalid_input", "needed": "a non-negative electricity figure in kWh per month"}
    lookup = fact_sheet.get_grid_emission_factor(inputs.get("location"))
    if not lookup["found"] or not lookup["applicable"]:
        return {"status": "factor_not_applicable", "activity": kwh, "unit": "kWh/month", "reason": lookup["reason"]}
    fact = lookup["fact"]
    return {
        "status": "quantified", "activity": kwh, "unit": "kWh/month",
        "kgco2e_per_month": kwh * fact["value"],
        "formula": f"{kwh:,.0f} kWh x {fact['value']} kg CO2e/kWh",
        "factor_fact_id": fact["id"], "factor_year": fact["year"], "factor_geography": fact["geography"],
        "calculated_by": "python",
        "limitation": "Location-based factor for DEWA-supplied electricity in " + str(fact["year"]) + "; newer factors may differ.",
    }


def _quantify_activity(category: str, inputs: dict) -> dict:
    key, unit, factor_id, divisor = ACTIVITY[category]
    amount = inputs.get(key)
    if amount is None:
        return {"status": "activity_data_missing", "needed": f"{category} activity data ({unit})"}
    if not isinstance(amount, (int, float)) or amount < 0:
        return {"status": "invalid_input", "needed": f"a non-negative {category} figure ({unit})"}
    factor = fact_sheet.get_fact(factor_id)
    if not factor or not factor["verified"]:
        return {"status": "factor_missing", "activity": amount, "unit": unit,
                "reason": "No verified emission factor in the fact sheet, so this activity is recorded but NOT converted to CO2e."}
    return {"status": "quantified", "activity": amount, "unit": unit,
            "kgco2e_per_month": amount / divisor * factor["value"], "factor_fact_id": factor_id,
            "formula": f"{amount:,.0f} {unit} x {factor['value']} {factor['unit']}", "calculated_by": "python"}


def _vehicle_type(inputs: dict) -> str | None:
    stated = (inputs.get("vehicle_type") or "").lower()
    for kind in ("electric", "petrol", "diesel"):
        if kind in stated:
            return kind
    match = re.search(r"\b(electric|petrol|diesel)\s+(?:\w+\s+)?(?:vans?|vehicles?|cars?|trucks?|bikes?)\b",
                      inputs.get("business_idea") or "", re.IGNORECASE)
    return match.group(1).lower() if match else None


def _quantify_transport(inputs: dict) -> dict:
    """Fuel litres are preferred; distance is the fallback. Never both, to avoid double counting."""
    fuels = [(k, i, n) for k, i, n in (("diesel_litres_month", "emission_factor_diesel_litre", "diesel"),
                                       ("petrol_litres_month", "emission_factor_petrol_litre", "petrol"))
             if inputs.get(k) is not None]
    if fuels:
        total, formulas, ids = 0.0, [], []
        for key, factor_id, name in fuels:
            factor = fact_sheet.get_fact(factor_id)
            total += inputs[key] * factor["value"]
            formulas.append(f"{inputs[key]:,.0f} L {name} x {factor['value']} kg CO2e/L")
            ids.append(factor_id)
        return {"status": "quantified", "activity": sum(inputs[k] for k, _, _ in fuels), "unit": "litres/month",
                "kgco2e_per_month": total, "formula": " + ".join(formulas), "factor_fact_id": ids[0], "factor_ids": ids,
                "calculated_by": "python", "assumption": "Transport emissions are calculated from the fuel litres you gave."}
    km = inputs.get("transport_km_month")
    if km is None:
        return {"status": "activity_data_missing", "needed": "transport activity data (km/month, or litres of fuel/month)"}
    kind = _vehicle_type(inputs)
    if kind == "petrol":
        return {"status": "factor_missing", "activity": km, "unit": "km/month",
                "reason": "No per-km factor for petrol vehicles in the fact sheet. Give monthly petrol litres instead."}
    if kind == "electric":
        if "dubai" not in (inputs.get("location") or "").lower():
            return {"status": "factor_not_applicable", "activity": km, "unit": "km/month",
                    "reason": "The electric-van factor is based on the Dubai grid, so it is not applied here."}
        factor_id, label = "emission_factor_electric_van_dubai", "an electric van charged on the Dubai grid"
    else:
        factor_id, label = "transport_emission_factor_van", "a diesel light commercial van"
    factor = fact_sheet.get_fact(factor_id)
    result = _quantify_activity("transport", {"transport_km_month": km})
    result.update(kgco2e_per_month=km * factor["value"], factor_fact_id=factor_id,
                  formula=f"{km:,.0f} km x {factor['value']} kg CO2e/km",
                  assumption=f"Transport emissions assume {label}" + ("" if kind else " (you did not state the vehicle type)") + ".")
    return result


def is_car_wash(idea: str | None) -> bool:
    return bool(re.search(r"car[\s-]*wash|vehicle[\s-]*wash|wash(?:ing)?\s+(?:cars|vehicles)", idea or "", re.IGNORECASE))


def _water_benchmark(inputs: dict) -> dict | None:
    """Car washes only: monthly water range per method = washes per month x litres-per-car range from the fact sheet."""
    washes = inputs.get("scale_quantity_per_month")
    if washes is None or not is_car_wash(inputs.get("business_idea")):
        return None
    rows = []
    for key, label in (("standard", "Standard wash"), ("closed_loop", "Closed-loop water recycling"), ("waterless", "Waterless or steam")):
        low = fact_sheet.get_fact(f"car_wash_water_{key}_low")["value"]
        high = fact_sheet.get_fact(f"car_wash_water_{key}_high")["value"]
        rows.append({"method": label, "litres_per_car": [low, high], "m3_per_month": [washes * low / 1000, washes * high / 1000]})
    return {"washes_per_month": washes, "rows": rows, "calculated_by": "python",
            "basis": "Typical litres-per-car ranges from the team reference sheet (original document not independently checked). "
                     "These are benchmarks, not measurements of your equipment, and are not converted to CO2e."}


def environmental_node(state: dict) -> dict:
    inputs = state.get("inputs", {})
    previous = (state.get("previous_results") or {}).get("environmental")
    if previous and not state.get("recalc", {}).get("environmental", True):
        return {"environmental": previous, "log": ["environmental: inputs unchanged, previous result reused"]}

    categories = {"energy": _quantify_energy(inputs)}
    for name in ("water", "waste"):
        categories[name] = _quantify_activity(name, inputs)
    categories["transport"] = _quantify_transport(inputs)
    categories["materials"] = {"status": "qualitative_only", "reason": "No verified material or packaging factors in the fact sheet; supplier data needed."}
    categories["end_of_life"] = {"status": "qualitative_only", "reason": "End-of-life impact needs material quantities and a disposal route."}

    quantified = {k: v["kgco2e_per_month"] for k, v in categories.items() if v["status"] == "quantified"}
    categories["carbon"] = {
        "status": "quantified" if quantified else "not_calculable",
        "kgco2e_per_month": sum(quantified.values()) if quantified else None,
        "covers": sorted(quantified),
        "reason": ("Total covers ONLY the quantified categories listed; the other categories are not included." if quantified
                   else "No category could be converted to CO2e yet (activity data or verified factors missing)."),
        "calculated_by": "python",
    }
    missing = [f"{CATEGORY_LABELS[k]}: {v['needed']}" for k, v in categories.items() if v["status"] == "activity_data_missing"]

    idea = inputs.get("business_idea") or ""
    notes = ask_llm_json(ENV_SYSTEM, f"Business idea: {idea}") or {}
    notes = {**_fallback_notes(idea), **{k: v for k, v in notes.items() if k in CATEGORY_LABELS and v}}
    return {"environmental": {
        "categories": categories,
        "water_benchmark": _water_benchmark(inputs),
        "missing_activity_data": missing,
        "qualitative_notes": {k: str(v) for k, v in notes.items() if k in CATEGORY_LABELS},
    }, "log": [f"environmental: {len(quantified)} category(ies) quantified, {len(missing)} missing activity data"]}



from tools import tools as fact_sheet
from tools.tools import search_web

def relevant_fact_ids(inputs: dict) -> list[str]:
    """Only the fact-sheet items that matter for THIS business, location and usage."""
    idea = (inputs.get("business_idea") or "").lower()
    in_dubai = "dubai" in (inputs.get("location") or "").lower()
    car_wash = is_car_wash(idea)
    food = bool(re.search(r"cafe|café|restaurant|coffee|food|bakery|catering", idea))
    mobile = bool(re.search(r"mobile|deliver|\bvans?\b|transport", idea)) or inputs.get("transport_km_month") is not None
    ids = []
    if in_dubai:
        kwh = inputs.get("electricity_kwh_month")
        ids += ["dewa_grid_ef_2025", "dewa_tariff_0_2000"]
        for threshold, fact_id in ((2000, "dewa_tariff_2001_4000"), (4000, "dewa_tariff_4001_6000"), (6000, "dewa_tariff_above_6000")):
            if kwh is not None and kwh > threshold:
                ids.append(fact_id)
        ids += ["dewa_fuel_surcharge", "dubai_water_commercial_0_45m3", "dubai_waste_fee_general"]
        if car_wash:
            ids += ["dubai_waste_fee_hazardous_chemical"]
        if food:
            ids += ["dubai_waste_fee_organic"]
    else:
        ids += ["uae_non_dubai_grid_ef"]
    if car_wash:
        ids += ["car_wash_water_standard_low", "car_wash_water_standard_high",
                "car_wash_water_closed_loop_low", "car_wash_water_closed_loop_high"]
    if mobile:
        ids += ["transport_emission_factor_van"]
    if inputs.get("diesel_litres_month") is not None:
        ids += ["emission_factor_diesel_litre"]
    if inputs.get("petrol_litres_month") is not None:
        ids += ["emission_factor_petrol_litre"]
    ids += ["uae_vat_standard_rate", "uae_vat_registration_mandatory", "uae_corporate_tax_zero_band", "uae_corporate_tax_rate_above"]
    if food:
        ids += ["single_use_products_ban", "packaging_material_factors"]
    ids += ["water_supply_emission_factor", "waste_disposal_emission_factor", "operating_cost_benchmarks"]
    return ids


def _summarise(fact: dict) -> dict:
    """The fields the UI and the final report need."""
    return {
        "id": fact["id"], "name": fact["name"], "value": fact["value"], "unit": fact["unit"],
        "geography": fact["geography"], "year": fact["year"], "status": fact["status"], "verified": fact["verified"],
        "candidate_value": fact.get("candidate_value"), "limitations": fact["limitations"], "notes": fact.get("notes", ""),
        "sources": [{"name": s["name"], "url": s["url"], "type": s["type"], "year": s["year"]} for s in fact["sources"]],
    }


def evidence_node(state: dict) -> dict:
    inputs = state.get("inputs", {})
    previous = (state.get("previous_results") or {}).get("evidence")
    if previous and not state.get("recalc", {}).get("evidence", True):
        return {"evidence": previous, "log": ["evidence: inputs unchanged, previous result reused"]}

    # 1) fact sheet first
    facts = [_summarise(f) for f in (fact_sheet.get_fact(i) for i in relevant_fact_ids(inputs)) if f]
    unknown = [f for f in facts if not f["verified"]]

    # 2) web search only when something is unknown AND a key exists
    web = {"status": "not_needed", "provider": None, "results": [], "message": "Fact sheet had no gaps for this query."}
    if unknown:
        web_queries = []
        if inputs.get("business_idea"):
            web_queries.append(f"UAE {inputs['business_idea'][:80]} water energy use per unit environmental impact")
        collected, statuses = [], []
        for query in web_queries[:2]:
            result = search_web(query)
            statuses.append(result["status"])
            collected += [dict(r, query=query) for r in result["results"]]
            if result["status"] == "no_api_key":
                web = result
                break
        else:
            web = {"status": "ok" if collected else (statuses[0] if statuses else "not_needed"), "provider": None,
                   "results": collected, "message": f"{len(collected)} web lead(s); none is verified evidence."}

    return {"evidence": {
        "facts": facts,
        "verified_count": len(facts) - len(unknown),
        "unknown_items": [f["name"] for f in unknown],
        "web": web,
    }, "log": [f"evidence: {len(facts)} fact-sheet item(s), {len(unknown)} without a verified value; web status = {web['status']}"]}



from tools import tools as calculator

INNOVATION_SYSTEM = """You are the Green Innovation Agent of GreenVenture, a calm and honest sustainability advisor.
Suggest up to 4 practical greener alternatives for this business. Reply with JSON:
{"alternatives": [{"name": "...", "what_changes": "...", "environmental_benefit": "...", "financial_tradeoff": "..."}]}
STRICT RULES: no numbers, percentages or monetary amounts; do not claim any saving, reduction or payback;
no phrases like 'carbon neutral', 'net zero', 'eco-friendly' or 'zero emissions'. Describe benefits as 'may' or 'could'.
For financial_tradeoff describe the KIND of cost (e.g. higher upfront equipment cost, lower water bill) and say it must be confirmed with supplier quotes."""

# simple rule-based library, used when no language model is configured
LIBRARY = {
    "wash": [
        ("Water-recycling equipment", "Collect, filter and reuse wash water on site.", "May reduce fresh-water use and wastewater volume.", "Higher upfront equipment cost; may lower the water bill. Needs supplier quotes and maintenance costs."),
        ("Biodegradable, low-phosphate cleaning products", "Switch to certified cleaning products.", "May reduce chemical load in wash water.", "Product price may be higher per unit; confirm certification and supplier pricing."),
        ("Low-water or waterless cleaning method", "Use waterless or steam-based cleaning for suitable jobs.", "Could cut water use for light cleaning jobs.", "Different equipment and training cost; may suit only some customers."),
        ("Electric or more efficient service vehicles", "Use a more efficient or electric vehicle for the mobile service.", "May reduce fuel use and local emissions.", "Higher purchase or lease cost; fuel and maintenance costs may differ. Needs quotes."),
    ],
    "food": [
        ("Energy-efficient refrigeration and cooking equipment", "Choose efficient appliances.", "May reduce electricity use.", "Higher purchase price; may lower electricity bills. Confirm with equipment datasheets."),
        ("Food-waste reduction and composting or collection", "Plan purchasing and arrange separate organic-waste collection.", "May divert organic waste from landfill.", "Collection service fee; may reduce ingredient waste. Confirm local provider options."),
        ("Reusable or recyclable packaging", "Replace single-use items where practical.", "May reduce packaging waste.", "Packaging cost may change; customer take-up is uncertain."),
    ],
    "default": [
        ("Energy-efficient equipment and lighting", "Choose efficient equipment when buying.", "May reduce electricity use.", "Higher upfront cost; may lower running costs. Needs quotes."),
        ("Waste reduction and recycling routine", "Separate and reduce waste at source.", "May reduce waste sent to landfill.", "Small setup effort and possible collection fees; confirm local services."),
        ("Local or lower-impact suppliers", "Prefer nearby suppliers and durable materials.", "May reduce transport and material impacts.", "Supplier prices may differ; check quality and availability."),
    ],
}


def _fallback(idea: str) -> list[dict]:
    text = idea.lower()
    key = "wash" if "wash" in text else "food" if any(w in text for w in ("cafe", "café", "restaurant", "coffee", "food", "bakery")) else "default"
    return [{"name": n, "what_changes": w, "environmental_benefit": b, "financial_tradeoff": f} for n, w, b, f in LIBRARY[key]]


def _quantified_comparison(inputs: dict, business: dict) -> dict | None:
    """Only when the user gave BOTH green numbers and the baseline financials are complete."""
    extra, change = inputs.get("green_extra_investment"), inputs.get("green_monthly_cost_change")
    base_inputs = business.get("financial_inputs_used", {})
    if extra is None or change is None or business.get("financials", {}).get("status") != "complete":
        return None
    green_inputs = dict(base_inputs)
    green_inputs["initial_investment"] = base_inputs["initial_investment"] + extra
    green_inputs["fixed_costs_monthly"] = max(base_inputs["fixed_costs_monthly"] + change, 0.0)
    base, green = business["financials"], calculator.calculate_financials(green_inputs)
    return {
        "basis": "YOUR figures for the greener option (extra investment and monthly cost change); not independently verified.",
        "baseline": base, "greener": green,
        "profit_change_per_month": green["profit"] - base["profit"],
        "extra_investment": extra,
        "payback_baseline": base["payback_months"], "payback_greener": green["payback_months"],
        "calculated_by": "python",
    }


def innovation_node(state: dict) -> dict:
    inputs, business = state.get("inputs", {}), state.get("business", {})
    idea = inputs.get("business_idea") or ""
    reply = ask_llm_json(INNOVATION_SYSTEM, f"Business idea: {idea}\nLocation: {inputs.get('location')}\n"
                                 f"Environmental notes: {state.get('environmental', {}).get('qualitative_notes')}")
    alternatives = reply.get("alternatives") if isinstance(reply, dict) else None
    source = "language model (qualitative only)"
    if not isinstance(alternatives, list) or not alternatives:
        alternatives, source = _fallback(idea), "rule-based library (no language model configured)"
    alternatives = [{k: str(v) for k, v in a.items() if k in ("name", "what_changes", "environmental_benefit", "financial_tradeoff")}
                    for a in alternatives[:4] if isinstance(a, dict)]
    comparison = _quantified_comparison(inputs, business)
    notes = ["No savings are claimed: quantified comparison is shown only when you supply the green option's extra investment and monthly cost change."]
    if not comparison:
        notes.append("To quantify a greener option, tell me its extra upfront cost and the change in monthly costs (from a supplier quote).")
    return {"innovation": {"alternatives": alternatives, "source": source, "quantified_comparison": comparison, "notes": notes},
            "log": [f"innovation: {len(alternatives)} alternative(s); quantified comparison = {'yes' if comparison else 'no'}"]}


import re

BANNED = re.compile(
    r"carbon[- ]neutral|net[- ]zero|zero[- ](?:emission|emissions|carbon|waste|impact)|carbon[- ]negative|climate[- ]positive|"
    r"planet[- ]positive|eco[- ]friendly|100\s?%|guarantee[sd]?|fully sustainable|no environmental impact|environmentally friendly",
    re.IGNORECASE,
)
DIGITS = re.compile(r"\d")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def clean_text(text: str, where: str, issues: list) -> str:
    """Drop sentences with digits or greenwashing phrases; record each removal as an issue."""
    kept = []
    for sentence in SENTENCE_SPLIT.split(str(text).strip()):
        if not sentence:
            continue
        if DIGITS.search(sentence):
            issues.append({"severity": "removed", "message": f"Removed a sentence with an unsupported number in {where}."})
        elif BANNED.search(sentence):
            issues.append({"severity": "removed", "message": f"Removed an unsupported sustainability claim in {where}."})
        else:
            kept.append(sentence)
    return " ".join(kept)


def validation_node(state: dict) -> dict:
    inputs = state.get("inputs", {})
    business, environmental = state.get("business", {}), state.get("environmental", {})
    evidence, innovation = state.get("evidence", {}), state.get("innovation", {})
    issues: list[dict] = []

    # ---- 1. clean every piece of language-model text ----
    q = business.get("qualitative", {})
    clean = {
        "target_customers": inputs.get("target_customers") or clean_text(q.get("target_customers", ""), "target customers", issues),
        "value_proposition": clean_text(q.get("value_proposition", ""), "value proposition", issues),
        "revenue_streams": [t for t in (clean_text(s, "revenue streams", issues) for s in q.get("revenue_streams", [])) if t],
        "env_notes": {k: clean_text(v, f"environmental note ({k})", issues) for k, v in environmental.get("qualitative_notes", {}).items()},
        "alternatives": [],
    }
    for alt in innovation.get("alternatives", []):
        cleaned = {k: clean_text(v, f"alternative '{alt.get('name', '?')}'", issues) for k, v in alt.items()}
        if cleaned.get("name"):
            clean["alternatives"].append(cleaned)
    if not clean["target_customers"]:
        clean["target_customers"] = "Not specified yet: please tell me who your customers will be."
    if not clean["value_proposition"]:
        clean["value_proposition"] = "Not specified yet."

    # ---- 2. calculations must come from Python ----
    if business.get("financials") and business["financials"].get("calculated_by") != "python":
        issues.append({"severity": "blocking", "message": "Financial figures were not calculated by Python."})
    for name, category in environmental.get("categories", {}).items():
        if category.get("status") == "quantified" and category.get("calculated_by") != "python":
            issues.append({"severity": "blocking", "message": f"Emission figure for {name} was not calculated by Python."})

    # ---- 3. geography and units ----
    location = (inputs.get("location") or "").lower()
    energy = environmental.get("categories", {}).get("energy", {})
    if energy.get("status") == "quantified":
        if "dubai" in str(energy.get("factor_geography", "")).lower() and "dubai" not in location:
            issues.append({"severity": "blocking", "message": "A Dubai emission factor was applied to a non-Dubai location."})
        if not energy.get("formula") or "kg CO2e/kWh" not in energy["formula"]:
            issues.append({"severity": "blocking", "message": "Electricity emission figure has no stated unit."})
        issues.append({"severity": "note", "message": f"Electricity emissions use the {energy.get('factor_year')} Dubai (DEWA) factor; it is a location-based figure and newer figures may differ."})

    # ---- 4. only verified values as numbers ----
    for fact in evidence.get("facts", []):
        if fact["value"] is not None and not fact["verified"]:
            issues.append({"severity": "blocking", "message": f"Unverified value used: {fact['name']}."})

    # ---- 5. user's own sustainability claims ----
    for match in sorted({m.group(0).lower() for m in BANNED.finditer(inputs.get("business_idea") or "")}):
        issues.append({"severity": "warning", "message": f"Your pitch uses the claim '{match}'. I cannot confirm it without product and activity data, so I do not repeat it as a fact."})

    # ---- 6. honest list of what is missing ----
    fin = business.get("financials", {})
    if fin.get("status") != "complete":
        issues.append({"severity": "warning", "message": "Financial results are incomplete or missing: " + (", ".join(fin.get("missing", [])) or "inputs invalid") + "."})
    if environmental.get("missing_activity_data"):
        issues.append({"severity": "warning", "message": "Environmental activity data missing: " + "; ".join(environmental["missing_activity_data"]) + "."})
    if evidence.get("unknown_items"):
        issues.append({"severity": "note", "message": f"{len(evidence['unknown_items'])} fact-sheet item(s) have no verified value, so they were not used as numbers."})
    web = evidence.get("web", {})
    if web.get("results"):
        issues.append({"severity": "note", "message": "Web search results are leads only; none was treated as verified evidence."})

    # the same message can be recorded several times: keep each one once, with a count
    counted: dict[tuple, int] = {}
    for item in issues:
        key = (item["severity"], item["message"])
        counted[key] = counted.get(key, 0) + 1
    issues = [{"severity": sev, "message": msg + (f" (x{n})" if n > 1 else "")} for (sev, msg), n in counted.items()]

    blocking = [i for i in issues if i["severity"] == "blocking"]
    return {"validation": {"passed": not blocking, "issues": issues, "clean": clean},
            "log": [f"validation: {'passed' if not blocking else 'BLOCKING ISSUES'}, {len(issues)} item(s) recorded"]}


import re


from tools.tools import SIMPLE_CALCULATION_NOTE

MAX_CLARIFY_ROUNDS = 2          # we never ask forever
CLARIFY_ORDER = ["location", "budget_aed", "scale_quantity_per_month", "target_customers"]
QUESTIONS = {
    "location": "Where will the business operate (city or emirate)?",
    "budget_aed": "What startup budget do you have available (in AED)?",
    "scale_quantity_per_month": "What scale do you expect, for example how many customers, jobs or sales per month?",
    "target_customers": "Who are your target customers?",
}
NUMERIC_KEYS = [
    "budget_aed", "scale_quantity_per_month", "quantity_low", "quantity_high", "price_per_unit",
    "variable_cost_per_unit", "fixed_costs_monthly", "initial_investment", "electricity_kwh_month",
    "water_litres_month", "waste_kg_month", "transport_km_month", "green_extra_investment", "green_monthly_cost_change",
    "diesel_litres_month", "petrol_litres_month",
]
TEXT_KEYS = ["business_idea", "location", "target_customers", "vehicle_type"]
ALL_KEYS = TEXT_KEYS + NUMERIC_KEYS

# which input changes force which agent to recalculate
_ENV_FIELDS = {"business_idea", "location", "electricity_kwh_month", "water_litres_month", "waste_kg_month",
               "transport_km_month", "diesel_litres_month", "petrol_litres_month", "vehicle_type"}
AGENT_DEPENDS_ON = {
    "business": {"business_idea", "location", "target_customers", "budget_aed", "scale_quantity_per_month", "quantity_low",
                 "quantity_high", "price_per_unit", "variable_cost_per_unit", "fixed_costs_monthly", "initial_investment"},
    # the car-wash water benchmark depends on the number of washes
    "environmental": _ENV_FIELDS | {"scale_quantity_per_month"},
    "evidence": _ENV_FIELDS,
}

EXTRACT_SYSTEM = f"""You extract business information for GreenVenture from the user's latest message.
Reply with JSON using ONLY these keys (use null when the user did not state it; NEVER guess):
business_idea (string), location (string, UAE city or emirate), target_customers (string), budget_aed (number),
scale_quantity_per_month (number: units/customers/jobs sold per month), quantity_low, quantity_high (numbers per month),
price_per_unit, variable_cost_per_unit (numbers), fixed_costs_monthly (number per month), initial_investment (number),
electricity_kwh_month, water_litres_month, waste_kg_month, transport_km_month (numbers per month),
diesel_litres_month, petrol_litres_month (fuel litres per month), vehicle_type (diesel, petrol or electric),
green_extra_investment (number: extra upfront cost of a greener option), green_monthly_cost_change (number: change in monthly cost, negative = saving),
wants_estimate_now (true only if the user says to stop asking questions and just estimate).
Amounts are in AED. If the user gives USD, convert at 3.6725 AED per USD. Convert 'per day' to per month only if the user states the number of operating days; otherwise leave null."""


# --------------------------------------------------------------------------------------
# Reading the user's message
# --------------------------------------------------------------------------------------
def _to_float(text: str | None, k: str | None = None):
    if not text:
        return None
    try:
        value = float(text.replace(",", ""))
    except ValueError:
        return None
    return value * 1000 if k else value


MONEY = r"(?:AED|Dhs?|dirhams?)?\s*([\d][\d,]*(?:\.\d+)?)\s*(k)?\b"
CURRENCY = r"(?:AED|Dhs?|dirhams?)"
NUM = r"([\d][\d,]*(?:\.\d+)?)"
UNIT_WORDS = (r"(?:washes|wash|customers|units|orders|sales|jobs|services|sessions|items|meals|cars|vehicles|bookings|clients|"
              r"deliveries|coffees|cups|visits|plates|bags|bottles|boxes|kits|subscriptions|rides)")
PER_MONTH = r"(?:a|per|each|every|/)\s*month"
CITIES = ["Dubai", "Abu Dhabi", "Sharjah", "Ajman", "Ras Al Khaimah", "Fujairah", "Umm Al Quwain", "Al Ain"]


def _grab(pattern: str, text: str):
    match = re.search(pattern, text, re.IGNORECASE)
    return _to_float(match.group(1), match.group(2) if match.lastindex and match.lastindex >= 2 else None) if match else None


def _first(text: str, *patterns: str):
    for pattern in patterns:
        value = _grab(pattern, text)
        if value is not None:
            return value
    return None


def extract_inputs_by_rules(text: str) -> dict:
    """Simple regular-expression reader used when no language model is available."""
    found = {k: None for k in ALL_KEYS}
    found["wants_estimate_now"] = bool(re.search(r"just estimate|stop asking|no more questions|estimate now", text, re.I))
    for city in CITIES:
        if city.lower() in text.lower():
            found["location"] = city
            break
    found["budget_aed"] = _first(text, rf"budget[^\d\n]{{0,25}}{MONEY}",
                                 rf"{CURRENCY}\s*{NUM}\s*(k)?\s+(?:startup\s+)?budget",
                                 rf"\b{NUM}\s*(k)?\s*{CURRENCY}\s+(?:startup\s+)?budget")
    # "sell 3,000 coffees at 18 dirhams": the number after "sell" is a quantity, not a price
    found["price_per_unit"] = _first(text, rf"(?:charg\w*|price[sd]?|fee|sell(?:ing)?\s+(?:price|at|for))\b[^\d\n]{{0,25}}{MONEY}",
                                     rf"\bat\s+{CURRENCY}\s*{NUM}\s*(k)?\s*(?:each|per\s+(?!month))",
                                     rf"\bat\s+{NUM}\s*(k)?\s*{CURRENCY}\s*(?:each|per\s+(?!month))")
    found["variable_cost_per_unit"] = _grab(rf"variable\s+costs?[^\d\n]{{0,25}}{MONEY}", text)
    found["fixed_costs_monthly"] = _grab(rf"fixed\s+(?:monthly\s+)?costs?[^\d\n]{{0,25}}{MONEY}", text)
    found["initial_investment"] = _grab(rf"(?:initial|startup|start-up|setup|set-up|upfront)\s+(?:investment|costs?|capital)[^\d\n]{{0,25}}{MONEY}", text)
    found["scale_quantity_per_month"] = _first(
        text, rf"{NUM}\s*{UNIT_WORDS}\s*{PER_MONTH}",
        rf"(?:expect\w*|sell\w*|serve\w*)\s+(?:about\s+|around\s+)?{NUM}\s+(?:\w+\s+)?{PER_MONTH}")
    found["electricity_kwh_month"] = _grab(rf"{NUM}\s*kwh", text)
    found["water_litres_month"] = _grab(rf"{NUM}\s*(?:litres|liters)(?!\s+(?:of\s+)?(?:diesel|petrol|fuel|gasoline))", text)
    found["diesel_litres_month"] = _grab(rf"{NUM}\s*(?:litres|liters)\s+(?:of\s+)?diesel", text)
    found["petrol_litres_month"] = _grab(rf"{NUM}\s*(?:litres|liters)\s+(?:of\s+)?(?:petrol|gasoline)", text)
    vehicle = re.search(r"\b(electric|petrol|diesel)\s+(?:\w+\s+)?(?:vans?|vehicles?|cars?|trucks?|bikes?)\b", text, re.I)
    found["vehicle_type"] = vehicle.group(1).lower() if vehicle else None
    found["waste_kg_month"] = _first(text, rf"{NUM}\s*kg\s+(?:of\s+)?waste", rf"waste[^\d\n]{{0,20}}{NUM}\s*kg")
    found["transport_km_month"] = _grab(rf"{NUM}\s*km\b", text)
    found["green_extra_investment"] = _grab(rf"(?:extra|additional)\s+(?:investment|cost|upfront)[^\d\n]{{0,25}}{MONEY}", text)
    saving = _grab(rf"(?:save|saves|saving)[^\d\n]{{0,25}}{MONEY}", text)
    found["green_monthly_cost_change"] = -saving if saving is not None else None
    target = re.search(r"(?:target(?:ing)?(?:\s+customers)?|customers\s+(?:are|will be)|aimed at)\s*(?:are\s+|is\s+|:)?\s*([a-z][^.;\n]{3,80})", text, re.I)
    found["target_customers"] = target.group(1).strip() if target else None
    return found


def extract_inputs(text: str, previous: dict) -> dict:
    """Language model first (if configured), simple rules otherwise."""
    reply = ask_llm_json(EXTRACT_SYSTEM, f"Already known: {({k: v for k, v in previous.items() if v is not None})}\nLatest message: {text}")
    if reply is None:
        reply = extract_inputs_by_rules(text)
    clean = {"wants_estimate_now": bool(reply.get("wants_estimate_now"))}
    for key in TEXT_KEYS:
        value = reply.get(key)
        clean[key] = str(value).strip() if isinstance(value, str) and value.strip() else None
    for key in NUMERIC_KEYS:
        value = reply.get(key)
        if isinstance(value, str):          # some models return "60,000" as text
            value = _to_float(value.strip())
        clean[key] = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    # the first message IS the pitch (kept word for word); later answers must not overwrite it
    clean["business_idea"] = None if previous.get("business_idea") else text.strip()
    return clean


def merge_inputs(previous: dict, new: dict) -> dict:
    """New values replace old ones; things the user did not mention are kept."""
    merged = {k: previous.get(k) for k in ALL_KEYS}
    for key in ALL_KEYS:
        if new.get(key) is not None:
            merged[key] = new[key]
    return merged


# --------------------------------------------------------------------------------------
# Graph nodes
# --------------------------------------------------------------------------------------
def plan_node(state: dict) -> dict:
    previous_inputs = state.get("previous_inputs") or {}
    previous_results = state.get("previous_results") or {}
    new = extract_inputs(state.get("user_text", ""), previous_inputs)
    inputs = merge_inputs(previous_inputs, new)
    changed = [k for k in ALL_KEYS if inputs.get(k) != previous_inputs.get(k)]

    rounds = state.get("clarify_rounds", 0)
    missing = [k for k in CLARIFY_ORDER if inputs.get(k) in (None, "")]
    # once a report exists, or the user said "just estimate", do not start asking again
    if new["wants_estimate_now"] or previous_results:
        rounds = max(rounds, MAX_CLARIFY_ROUNDS)
    ask = bool(missing) and rounds < MAX_CLARIFY_ROUNDS
    questions = [QUESTIONS[k] for k in missing[:3]] if ask else []

    # which agents must recalculate? (first run, or one of their inputs changed)
    recalc = {agent: (not previous_results.get(agent)) or bool(set(changed) & fields)
              for agent, fields in AGENT_DEPENDS_ON.items()}
    plan = [f"Business Model Agent: {'recalculate' if recalc['business'] else 'reuse previous result'}",
            f"Environmental Impact Agent: {'recalculate' if recalc['environmental'] else 'reuse previous result'}",
            f"Evidence Research Agent: {'refresh' if recalc['evidence'] else 'reuse previous result'}",
            "Green Innovation Agent: review", "Validation and Honesty Agent: check", "Final response"]
    log = [f"plan: changed inputs = {changed or 'none'}; clarification needed = {ask}"]
    return {"inputs": inputs, "changed_fields": changed, "needs_clarification": ask, "questions": questions,
            "clarify_rounds": rounds + 1 if ask else rounds, "recalc": recalc, "plan": plan, "log": log}


def route_after_plan(state: dict):
    """Routing: ask questions, or start the three specialist agents IN PARALLEL."""
    if state.get("needs_clarification"):
        return "clarify"
    return ["business", "environmental", "evidence"]


def clarify_node(state: dict) -> dict:
    questions = state.get("questions", [])
    text = ("I need a little more information before I can evaluate this properly.\n\n"
            + "\n".join(f"{i}. {q}" for i, q in enumerate(questions, 1))
            + "\n\nYou can answer by voice or text. If you prefer, say **\"just estimate\"** and I will continue with what I have "
              "(I will then show clearly what is unknown, instead of guessing).")
    return {"final_response": text, "spoken_summary": "I need a little more information. " + " ".join(questions),
            "assumptions": [], "missing_inputs": [QUESTIONS[k] for k in CLARIFY_ORDER if (state.get("inputs") or {}).get(k) in (None, "")],
            "evidence_list": [], "results": state.get("previous_results") or {}, "log": ["clarify: questions sent to the user"]}


def combine_node(state: dict) -> dict:
    """The three parallel agents have finished: gather their results in one place."""
    recalculated = [name for name, flag in state.get("recalc", {}).items() if flag]
    combined = {"business": state.get("business"), "environmental": state.get("environmental"), "evidence": state.get("evidence"),
                "recalculated": recalculated}
    return {"combined": combined, "log": [f"combine: results received; recalculated agents = {recalculated or 'none'}"]}


# --------------------------------------------------------------------------------------
# Final response
# --------------------------------------------------------------------------------------
def aed(value) -> str:
    return "unknown" if value is None else f"AED {value:,.0f}"


INPUT_LABELS = {
    "budget_aed": ("Startup budget", "AED {}"), "scale_quantity_per_month": ("Sales or jobs per month", "{}"),
    "quantity_low": ("Low-case quantity", "{}"), "quantity_high": ("High-case quantity", "{}"),
    "price_per_unit": ("Price per unit", "AED {}"), "variable_cost_per_unit": ("Variable cost per unit", "AED {}"),
    "fixed_costs_monthly": ("Fixed costs per month", "AED {}"), "initial_investment": ("Initial investment", "AED {}"),
    "electricity_kwh_month": ("Electricity", "{} kWh/month"), "water_litres_month": ("Water", "{} litres/month"),
    "waste_kg_month": ("Waste", "{} kg/month"), "transport_km_month": ("Distance driven", "{} km/month"),
    "diesel_litres_month": ("Diesel", "{} litres/month"), "petrol_litres_month": ("Petrol", "{} litres/month"),
    "green_extra_investment": ("Greener option, extra investment", "AED {}"),
    "green_monthly_cost_change": ("Greener option, monthly cost change", "AED {}"),
}


def _number(value: float) -> str:
    return f"{value:,.0f}" if value == int(value) else f"{value:,.2f}"


def build_assumptions(state: dict) -> list[str]:
    inputs, business = state.get("inputs", {}), state.get("business", {})
    environmental = state.get("environmental", {})
    out = ["All amounts are in AED and per month unless stated. Figures you gave are treated as YOUR estimates; I did not verify them.",
           "Dubai (DEWA) tariffs and emission factors are NOT UAE-wide figures."]
    given = [f"{label}: {template.format(_number(inputs[k]))}" for k, (label, template) in INPUT_LABELS.items() if inputs.get(k) is not None]
    if given:
        out.append("Inputs taken from you: " + "; ".join(given) + ".")
    if business.get("financials", {}).get("status") in ("complete", "partial"):
        out.append(SIMPLE_CALCULATION_NOTE)
    if business.get("scenarios"):
        out.append("Scenarios: " + business["scenarios"]["basis"] + ".")
    categories = environmental.get("categories", {})
    energy = categories.get("energy", {})
    if energy.get("status") == "quantified":
        out.append(f"Electricity emissions use the {energy['factor_year']} {energy['factor_geography']} emission factor from the fact sheet.")
    if categories.get("transport", {}).get("assumption"):
        out.append(categories["transport"]["assumption"])
    if environmental.get("water_benchmark"):
        out.append("Car-wash water figures treat each unit sold as one car washed and use typical ranges, not your equipment data.")
    out.append("The evidence table shows how well each fact was checked; confirm team-sheet values against the originals before relying on them.")
    return out


def _financial_section(business: dict) -> list[str]:
    fin = business["financials"]
    lines = ["### Financial estimate (calculated by Python from YOUR inputs)"]
    if fin["status"] == "invalid_input":
        lines.append(f"- Some inputs are invalid (negative or not numbers): {', '.join(fin['invalid'])}. Please correct them.")
    if fin["status"] != "complete":
        lines.append("- **Cannot give a full estimate.** Missing: " + (", ".join(fin["missing"]) or "none") + ".")
    rows = [("Revenue", fin["revenue"]), ("Variable costs", fin["variable_costs"]), ("Total costs", fin["total_costs"]), ("Profit per month", fin["profit"])]
    shown = [(n, v) for n, v in rows if v is not None]
    if shown:
        lines += ["", "| Item (per month) | Amount |", "|---|---|"] + [f"| {n} | {aed(v)} |" for n, v in shown]
    if fin["profit_margin_pct"] is not None:
        lines.append(f"\n- Profit margin: **{fin['profit_margin_pct']:.1f}%**")
    lines.append(f"- Payback: **{fin['payback_months']:.1f} months**" if fin["payback_months"] is not None else f"- Payback: not available. {fin['payback_note']}")
    check = business.get("budget_check")
    if check:
        lines.append("- Within your budget." if check["within_budget"] else f"- **Initial investment is above your budget by {aed(check['shortfall'])}.**")
    if business.get("scenarios"):
        sc = business["scenarios"]
        lines += ["", f"**Low / likely / high scenarios** ({sc['basis']})", "", "| Scenario | Quantity | Profit per month | Margin | Payback (months) |", "|---|---|---|---|---|"]
        for name in ("low", "likely", "high"):
            s = sc["scenarios"][name]
            margin = "n/a" if s["profit_margin_pct"] is None else f"{s['profit_margin_pct']:.1f}%"
            payback = "n/a" if s["payback_months"] is None else f"{s['payback_months']:.1f}"
            lines.append(f"| {name} | {s['quantity_per_month']:,.0f} | {aed(s['profit'])} | {margin} | {payback} |")
    else:
        lines.append("- Low/likely/high scenarios are shown only when all five financial inputs are provided.")
    if business.get("tax_check"):
        lines += ["", "**UAE tax checkpoints** (12 x the monthly estimate; confirm with the Federal Tax Authority)"]
        lines += [f"- {t}" for t in business["tax_check"]]
    return lines


def _environment_section(environmental: dict, clean: dict) -> list[str]:
    lines = ["| Category | Status | Result or what is needed | Where impact likely comes from |", "|---|---|---|---|"]
    for key in ("energy", "water", "waste", "carbon", "materials", "transport", "end_of_life"):
        c = environmental["categories"][key]
        if c["status"] == "quantified":
            detail = f"**{c['kgco2e_per_month']:,.1f} kg CO2e per month**" + (f" ({c['formula']})" if c.get("formula") else "")
            if key == "carbon":
                detail += f", covering only: {', '.join(CATEGORY_LABELS[k].lower() for k in c['covers'])}"
        else:
            detail = c.get("reason") or ("Needs: " + c.get("needed", ""))
        lines.append(f"| {CATEGORY_LABELS[key]} | {c['status'].replace('_', ' ')} | {detail} | {clean['env_notes'].get(key, '').replace('|', '/') or '-'} |")
    bench = environmental.get("water_benchmark")
    if bench:
        lines += ["", f"**Water benchmark for {bench['washes_per_month']:,.0f} washes per month**", "",
                  "| Method | Litres per car | Water per month (m3) |", "|---|---|---|"]
        for row in bench["rows"]:
            (a, b), (c, d) = row["litres_per_car"], row["m3_per_month"]
            lines.append(f"| {row['method']} | {a:g} to {b:g} | {c:,.1f} to {d:,.1f} |")
        lines += ["", bench["basis"]]
    return lines


def confidence_label(status: str) -> str:
    if status == "verified_official":
        return "official document"
    if status.startswith("verified_official"):
        return "official excerpt"
    return "team sheet, original not checked"


def source_link(sources: list[dict]) -> str:
    """One clickable source per fact: the first with a real web address."""
    for s in sources:
        if s["url"].startswith("http"):
            return f"[{s['name'].split(' (')[0].replace('|', '/')}]({s['url']})"
    return sources[0]["name"].replace("|", "/") if sources else "no source yet"


def _evidence_section(evidence: dict) -> list[str]:
    facts = evidence.get("facts", [])
    lines = ["Only facts relevant to this business are listed.", "",
             "| Fact | Value | Where, year | How checked | Source |", "|---|---|---|---|---|"]
    for f in facts:
        if f["verified"]:
            unit = "" if f["unit"] == "n/a" else " " + f["unit"].split(" (")[0]
            value = f"{f['value']:,}" if isinstance(f["value"], (int, float)) else f["value"]
            if unit == " %":
                unit = "%"
            lines.append(f"| {f['name']} | {value}{unit} | {f['geography']}, {f['year'] or 'undated'} | "
                         f"{confidence_label(f['status'])} | {source_link(f['sources'])} |")
    unknown = [f for f in facts if not f["verified"]]
    if unknown:
        lines.append("\n**No verified value (not used):** " + "; ".join(f["name"] for f in unknown))
    web = evidence.get("web", {})
    lines.append(f"\nWeb research: {web.get('message', 'not used')}")
    for r in web.get("results", [])[:4]:
        lines.append(f"- LEAD (unverified): [{r['title']}]({r['url']})")
    return lines


def finalize_node(state: dict) -> dict:
    inputs, business = state.get("inputs", {}), state.get("business", {})
    environmental, evidence = state.get("environmental", {}), state.get("evidence", {})
    innovation, validation = state.get("innovation", {}), state.get("validation", {})
    clean = validation["clean"]
    assumptions = build_assumptions(state)

    fin = business["financials"]
    missing_inputs = list(fin["missing"]) + environmental.get("missing_activity_data", [])
    missing_inputs += [QUESTIONS[k] for k in CLARIFY_ORDER if inputs.get(k) in (None, "")]

    out = ["# GreenVenture assessment", f"**Your pitch:** {inputs.get('business_idea', '')}",
           f"**Location:** {inputs.get('location') or 'not stated'}", "",
           "## 1. Assumptions (stated before any estimate)"] + [f"- {a}" for a in assumptions]
    out += ["", "## 2. Missing information"] + ([f"- {m}" for m in missing_inputs] or ["- Nothing essential is missing."])
    out += ["", "## 3. Business model", f"- **Target customers:** {clean['target_customers']}",
            f"- **Value proposition:** {clean['value_proposition']}",
            "- **Revenue streams:** " + ("; ".join(clean["revenue_streams"]) or "not specified"), ""] + _financial_section(business)
    out += ["", "## 4. Environmental impact", "Only figures with an activity amount from you AND a verified factor are quantified. Nothing is estimated from thin air.", ""] + _environment_section(environmental, clean)
    out += ["", "## 5. Greener alternatives and trade-offs"]
    for alt in clean["alternatives"]:
        out += [f"- **{alt.get('name')}**: {alt.get('what_changes', '')} *Environmental benefit:* {alt.get('environmental_benefit', '')} *Financial trade-off:* {alt.get('financial_tradeoff', '')}"]
    comparison = innovation.get("quantified_comparison")
    if comparison:
        g = comparison["greener"]
        out += ["", f"**Quantified using your figures** ({comparison['basis']})",
                f"- Profit per month changes by {aed(comparison['profit_change_per_month'])}; extra investment {aed(comparison['extra_investment'])}.",
                "- Payback: " + (f"{comparison['payback_baseline']:.1f}" if comparison["payback_baseline"] is not None else "n/a") + " months now vs "
                + (f"{g['payback_months']:.1f}" if g["payback_months"] is not None else "n/a") + " months with the greener option."]
    out += [f"- {n}" for n in innovation.get("notes", [])]
    out += ["", "## 6. Evidence and sources"] + _evidence_section(evidence)
    out += ["", "## 7. Honesty check"] + [f"- {'**BLOCKING** ' if i['severity'] == 'blocking' else ''}{i['message']}" for i in validation["issues"]]
    out += ["- All calculations were done in Python. Any AI-written text was screened for numbers and sustainability claims.", f"- {llm_status()}"]
    if not validation["passed"]:
        out += ["- **Some checks failed. Treat the numbers above with caution.**"]

    spoken = ["Here is your GreenVenture summary."]
    if fin["profit"] is not None:
        spoken.append(f"Estimated monthly profit is {fin['profit']:,.0f} dirhams based on your figures"
                      + (f", with a payback of about {fin['payback_months']:.0f} months." if fin["payback_months"] is not None else ", and payback cannot be calculated."))
    else:
        spoken.append("I cannot calculate profit yet because some financial inputs are missing.")
    carbon = environmental["categories"]["carbon"]
    if carbon["status"] == "quantified":
        covered = " and ".join(CATEGORY_LABELS[k].lower() for k in carbon["covers"])
        spoken.append(f"Quantified emissions from {covered} are {carbon['kgco2e_per_month']:,.0f} kilograms of CO2 equivalent per month.")
    else:
        spoken.append("I could not quantify carbon emissions yet, because activity data or verified factors are missing.")
    if missing_inputs:
        spoken.append("Please see the list of missing information on screen.")
    results = {"business": business, "environmental": environmental, "evidence": evidence}
    return {"final_response": "\n".join(out), "spoken_summary": " ".join(spoken), "assumptions": assumptions,
            "missing_inputs": missing_inputs, "evidence_list": evidence.get("facts", []), "results": results,
            "log": ["final: response written"]}


# --------------------------------------------------------------------------------------
# Helpers for the UI and tests
# --------------------------------------------------------------------------------------
def make_initial_state(user_text: str, previous_inputs=None, previous_results=None, clarify_rounds: int = 0) -> dict:
    return {"user_text": user_text, "previous_inputs": previous_inputs or {}, "previous_results": previous_results or {},
            "clarify_rounds": clarify_rounds, "log": []}


def run_pipeline_without_langgraph(state: dict) -> dict:
    """Runs the SAME nodes in the SAME order as graph/workflow.py, but as plain Python.
    Used by the unit tests (and as a debugging aid). The real application uses the LangGraph workflow."""

    def apply(update: dict):
        for key, value in update.items():
            state[key] = state.get("log", []) + value if key == "log" else value

    state = dict(state)
    apply(plan_node(state))
    if route_after_plan(state) == "clarify":
        apply(clarify_node(state))
        return state
    for node in (business_node, environmental_node, evidence_node, combine_node, innovation_node, validation_node, finalize_node):
        apply(node(state))
    return state
