from __future__ import annotations

SIMPLE_CALCULATION_NOTE = (
    "Simple calculation: it excludes financing costs, depreciation, tax (including VAT and corporate tax) "
    "and working capital, unless you included them in the numbers you gave."
)
SCENARIO_SPREAD = 0.30  # +/-30% quantity when the user gave no own low/high (an ASSUMPTION, shown as such)

# the five numbers the calculator needs, and the friendly name used when asking the user
REQUIRED_INPUTS = {
    "price_per_unit": "selling price per unit",
    "quantity_per_month": "quantity sold per month",
    "variable_cost_per_unit": "variable cost per unit",
    "fixed_costs_monthly": "fixed costs per month",
    "initial_investment": "initial investment (startup cost)",
}


def _is_valid_number(x) -> bool:
    """True for a real, non-negative number (bool and NaN are rejected)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and x >= 0


def calculate_revenue(price_per_unit, quantity):
    """Revenue = selling price x quantity sold."""
    if not (_is_valid_number(price_per_unit) and _is_valid_number(quantity)):
        return None
    return price_per_unit * quantity


def calculate_variable_costs(variable_cost_per_unit, quantity):
    """Variable costs = variable cost per unit x quantity."""
    if not (_is_valid_number(variable_cost_per_unit) and _is_valid_number(quantity)):
        return None
    return variable_cost_per_unit * quantity


def calculate_total_costs(fixed_costs, variable_costs):
    """Total costs = fixed costs + variable costs."""
    if not (_is_valid_number(fixed_costs) and _is_valid_number(variable_costs)):
        return None
    return fixed_costs + variable_costs


def calculate_profit(revenue, total_costs):
    """Profit = revenue - total costs (can be negative)."""
    if revenue is None or total_costs is None:
        return None
    return revenue - total_costs


def calculate_profit_margin(profit, revenue):
    """Profit margin (%) = profit / revenue x 100. None when revenue is missing or zero."""
    if profit is None or revenue is None or revenue <= 0:
        return None
    return profit / revenue * 100


def calculate_payback_months(initial_investment, monthly_net_cash_flow):
    """Simple payback (months) = initial investment / monthly net cash flow.
    Not calculated when cash flow is zero or negative, or the investment is missing/invalid."""
    if not _is_valid_number(initial_investment):
        return None
    if monthly_net_cash_flow is None or monthly_net_cash_flow <= 0:
        return None
    return initial_investment / monthly_net_cash_flow


def check_inputs(inputs: dict) -> dict:
    """Return {'missing': [...], 'invalid': [...]} for the five required inputs."""
    missing, invalid = [], []
    for key in REQUIRED_INPUTS:
        value = inputs.get(key)
        if value is None:
            missing.append(key)
        elif not _is_valid_number(value):
            invalid.append(key)
    return {"missing": missing, "invalid": invalid}


def calculate_financials(inputs: dict) -> dict:
    """Calculate everything that can be calculated from `inputs` (a dict with the five required keys).

    status: 'complete' (all five inputs valid), 'partial' (some missing), 'invalid_input' (negative or non-numeric).
    """
    problems = check_inputs(inputs)
    price, qty = inputs.get("price_per_unit"), inputs.get("quantity_per_month")
    var_cost, fixed = inputs.get("variable_cost_per_unit"), inputs.get("fixed_costs_monthly")
    investment = inputs.get("initial_investment")

    revenue = calculate_revenue(price, qty)
    variable_costs = calculate_variable_costs(var_cost, qty)
    total_costs = calculate_total_costs(fixed, variable_costs)
    profit = calculate_profit(revenue, total_costs)
    margin = calculate_profit_margin(profit, revenue)
    payback = calculate_payback_months(investment, profit)

    if problems["invalid"]:
        status = "invalid_input"
    elif problems["missing"]:
        status = "partial"
    else:
        status = "complete"

    # explain why payback is absent (never silently)
    if payback is None:
        if investment is None:
            payback_note = "Payback not calculated: initial investment is missing."
        elif not _is_valid_number(investment):
            payback_note = "Payback not calculated: initial investment is invalid."
        elif profit is None:
            payback_note = "Payback not calculated: profit cannot be calculated yet (inputs missing)."
        else:
            payback_note = "Payback not calculated: monthly profit is zero or negative."
    else:
        payback_note = "Simple payback = initial investment / monthly profit."

    return {
        "status": status,
        "missing": [REQUIRED_INPUTS[k] for k in problems["missing"]],
        "missing_keys": problems["missing"],
        "invalid": [REQUIRED_INPUTS[k] for k in problems["invalid"]],
        "revenue": revenue,
        "variable_costs": variable_costs,
        "total_costs": total_costs,
        "profit": profit,
        "profit_margin_pct": margin,
        "payback_months": payback,
        "payback_note": payback_note,
        "note": SIMPLE_CALCULATION_NOTE,
        "calculated_by": "python",
    }


def calculate_scenarios(inputs: dict, quantity_low=None, quantity_high=None) -> dict | None:
    """Low / likely / high scenarios that differ ONLY in quantity sold. Needs all five inputs.

    If the user gave their own low/high quantities they are used; otherwise +/-30% is applied and
    marked as an assumption (a sensitivity test, not a forecast)."""
    base = calculate_financials(inputs)
    if base["status"] != "complete":
        return None
    likely_qty = inputs["quantity_per_month"]
    user_range = _is_valid_number(quantity_low) and _is_valid_number(quantity_high)
    low_qty = quantity_low if user_range else likely_qty * (1 - SCENARIO_SPREAD)
    high_qty = quantity_high if user_range else likely_qty * (1 + SCENARIO_SPREAD)
    scenarios = {}
    for name, qty in (("low", low_qty), ("likely", likely_qty), ("high", high_qty)):
        result = calculate_financials({**inputs, "quantity_per_month": qty})
        result["quantity_per_month"] = qty
        scenarios[name] = result
    return {
        "scenarios": scenarios,
        "basis": "quantity range supplied by the user" if user_range
        else f"ASSUMPTION: quantity {int(SCENARIO_SPREAD * 100)}% below / above the likely value (sensitivity test, not a forecast)",
    }


import json
from functools import lru_cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@lru_cache(maxsize=1)
def load_fact_sheet() -> dict:
    return json.loads((DATA_DIR / "fact_sheet.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_sources() -> dict:
    """Return {source_id: source_dict}."""
    data = json.loads((DATA_DIR / "sources.json").read_text(encoding="utf-8"))
    return {s["id"]: s for s in data["sources"]}


def is_verified(fact: dict) -> bool:
    """Usable number = has a value and its status starts with 'verified'."""
    return fact.get("value") is not None and str(fact.get("status", "")).startswith("verified")


def get_fact(fact_id: str) -> dict | None:
    for fact in load_fact_sheet()["facts"]:
        if fact["id"] == fact_id:
            return with_sources(fact)
    return None


def with_sources(fact: dict) -> dict:
    """Copy of the fact with full source details (name, url, year, how it was checked) attached."""
    sources = load_sources()
    out = dict(fact)
    out["sources"] = [sources[s] for s in fact.get("source_ids", []) if s in sources]
    out["verified"] = is_verified(fact)
    return out


def search_facts(query: str, limit: int = 8) -> list[dict]:
    """Keyword search over name, topic, tags and notes. Returns facts (verified or not), best first."""
    words = [w for w in query.lower().replace(",", " ").split() if len(w) > 2]
    scored = []
    for fact in load_fact_sheet()["facts"]:
        haystack = " ".join([fact["name"], fact["topic"], " ".join(fact.get("tags", [])), fact.get("notes", "")]).lower()
        score = sum(haystack.count(w) for w in words)
        if score:
            scored.append((score, fact))
    scored.sort(key=lambda pair: -pair[0])
    return [with_sources(f) for _, f in scored[:limit]]


def facts_by_topic(topic: str) -> list[dict]:
    return [with_sources(f) for f in load_fact_sheet()["facts"] if f["topic"] == topic]


def get_grid_emission_factor(location: str | None) -> dict:
    """Best VERIFIED Dubai grid emission factor (newest year with a verified value).

    The factor is a DEWA (Dubai) figure, so it is only 'applicable' when the business is in Dubai."""
    candidates = [f for f in facts_by_topic("electricity_emission_factor") if f["verified"]]
    if not candidates:
        return {"found": False, "applicable": False, "fact": None,
                "reason": "No verified electricity emission factor in the fact sheet."}
    best = max(candidates, key=lambda f: f.get("year") or 0)
    in_dubai = bool(location) and "dubai" in location.lower()
    if not in_dubai:
        return {"found": True, "applicable": False, "fact": best,
                "reason": f"The verified factor is for Dubai (DEWA); the business location is '{location or 'unknown'}', so it is not applied."}
    return {"found": True, "applicable": True, "fact": best, "reason": "Dubai location: DEWA factor applied."}


def list_unknown_facts() -> list[dict]:
    """Facts that have no verified value yet."""
    return [with_sources(f) for f in load_fact_sheet()["facts"] if not is_verified(f)]


def export_pdf(path: str | Path) -> Path:
    """Write a readable PDF version of the fact sheet (needs the 'reportlab' package)."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    data, sources = load_fact_sheet(), load_sources()
    meta = data["meta"]
    styles = getSampleStyleSheet()
    small = styles["BodyText"].clone("small", fontSize=7.5, leading=9)

    def p(text, bold=False):
        safe = str(text).replace("&", "&amp;").replace("<", "&lt;")
        return Paragraph(f"<b>{safe}</b>" if bold else safe, small)

    doc = SimpleDocTemplate(str(path), pagesize=landscape(A4), leftMargin=10 * mm, rightMargin=10 * mm,
                            topMargin=10 * mm, bottomMargin=10 * mm, title=meta["title"])
    story = [Paragraph(meta["title"], styles["Title"]),
             Paragraph(f"Version {meta['version']} | last reviewed {meta['last_reviewed']} | geography: {meta['default_geography']}", styles["Normal"]),
             Spacer(1, 4 * mm),
             Paragraph("<b>Policy.</b> " + meta["policy"].replace("&", "&amp;"), styles["Normal"]),
             Spacer(1, 2 * mm),
             Paragraph("<b>Warning.</b> " + meta["geography_warning"], styles["Normal"]),
             Spacer(1, 4 * mm)]

    rows = [[p("Item", bold=True), p("Value", bold=True), p("Unit", bold=True), p("Geography", bold=True), p("Year", bold=True),
             p("Status", bold=True), p("Sources", bold=True), p("Limitations / notes", bold=True)]]
    for f in data["facts"]:
        value = f["value"] if f["value"] is not None else "UNKNOWN (null)"
        if f.get("candidate_value") is not None:
            value = f"null (unconfirmed candidate: {f['candidate_value']})"
        notes = "; ".join(f.get("limitations", [])) + (" | " + f["notes"] if f.get("notes") else "")
        rows.append([p(f["name"]), p(value), p(f["unit"]), p(f["geography"]), p(f.get("year") or "n/a"),
                     p(f["status"]), p(", ".join(f.get("source_ids", [])) or "none"), p(notes)])
    table = Table(rows, colWidths=[44 * mm, 22 * mm, 28 * mm, 22 * mm, 11 * mm, 42 * mm, 16 * mm, 90 * mm], repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                               ("GRID", (0, 0), (-1, -1), 0.25, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story += [table, Spacer(1, 6 * mm), Paragraph("Sources", styles["Heading2"])]
    for s in sources.values():
        story.append(Paragraph(f"<b>{s['id']}</b> {s['name'].replace('&', '&amp;')} ({s['publisher'].replace('&', '&amp;')}, {s['type']}, {s['year'] or 'undated'}): "
                               f"{s['url'].replace('&', '&amp;')}<br/><i>How checked:</i> {s['how_checked'].replace('&', '&amp;')}", small))
        story.append(Spacer(1, 1.5 * mm))
    doc.build(story)
    return Path(path)


if __name__ == "__main__":  # python tools/tools.py  -> rebuilds the PDF
    print("Written:", export_pdf(DATA_DIR / "GreenVenture_Fact_Sheet.pdf"))


import os

import requests

TIMEOUT_SECONDS = 15


def _tavily(query: str, max_results: int) -> list[dict]:
    response = requests.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {os.getenv('TAVILY_API_KEY')}"},
        json={"query": query, "max_results": max_results, "search_depth": "basic"},
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return [{"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("content", "")[:400]}
            for r in response.json().get("results", [])]


def _brave(query: str, max_results: int) -> list[dict]:
    response = requests.get(
        "https://api.search.brave.com/res/v1/web/search",
        headers={"X-Subscription-Token": os.getenv("BRAVE_API_KEY"), "Accept": "application/json"},
        params={"q": query, "count": max_results},
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return [{"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("description", "")[:400]}
            for r in response.json().get("web", {}).get("results", [])]


def search_web(query: str, max_results: int = 4) -> dict:
    """Return {'status', 'provider', 'message', 'results': [{title, url, snippet, verified: False}]}."""
    providers = []
    if os.getenv("TAVILY_API_KEY"):
        providers.append(("tavily", _tavily))
    if os.getenv("BRAVE_API_KEY"):
        providers.append(("brave", _brave))
    if not providers:
        return {"status": "no_api_key", "provider": None, "results": [],
                "message": "Web search is not configured (no TAVILY_API_KEY or BRAVE_API_KEY). Using the fact sheet and your inputs only."}

    errors = []
    for name, function in providers:  # try Tavily, then Brave
        try:
            results = function(query, max_results)
            for r in results:
                r["verified"] = False  # a snippet is never verified evidence
                r["note"] = "Search result = a lead to check, not verified evidence."
            return {"status": "ok", "provider": name, "results": results, "message": f"{len(results)} result(s) from {name}."}
        except Exception as error:  # network, quota, bad key ...
            errors.append(f"{name}: {type(error).__name__}")
    return {"status": "error", "provider": None, "results": [], "message": "Web search failed (" + "; ".join(errors) + "). Continuing without it."}


import json
try:
    from langchain.tools import tool
except ImportError:
    tool = None


def lookup_fact_sheet(query: str) -> str:
    """
    Search the GreenVenture fact sheet for UAE environmental,
    financial and regulatory information.
    """

    results = search_facts(query)

    if not results:
        return "No matching facts found in the fact sheet."

    return json.dumps(results, indent=2, ensure_ascii=False)


if tool is not None:
    lookup_fact_sheet = tool(lookup_fact_sheet)
