"""
Scenario and integration tests. They run WITHOUT any API key and without LangGraph:
the plain-Python runner executes the same nodes, in the same order, as graph/workflow.py.
"""
import json
from pathlib import Path

import pytest

from agents import agent as llm_module
from agents.agent import make_initial_state, run_pipeline_without_langgraph
from agents.agent import clean_text
from tools import tools as fact_sheet
from tools.tools import search_web

ROOT = Path(__file__).resolve().parent.parent

PITCH = ("A mobile car-wash service in Dubai that wants to use water-recycling equipment "
         "and eco-friendly cleaning products.")
DETAILED = (PITCH + " My budget is AED 60,000. I expect 400 washes a month, charging AED 60 per wash. "
            "Variable cost is AED 12 per wash, fixed costs AED 9,000 a month, initial investment AED 45,000. "
            "Target customers are office workers and apartment residents. We use about 1,200 kWh a month.")


@pytest.fixture(autouse=True)
def no_api_keys(monkeypatch):
    """Every test runs as if all API keys are blank."""
    for name in ("GROQ_API_KEY", "GOOGLE_API_KEY", "TAVILY_API_KEY", "BRAVE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    llm_module._providers.cache_clear()


def run(text, **previous):
    return run_pipeline_without_langgraph(make_initial_state(text, **previous))


# ---------------------------------------------------------------- clarification
def test_vague_pitch_triggers_2_to_3_questions():
    r = run(PITCH)
    assert r["needs_clarification"] is True
    assert 2 <= len(r["questions"]) <= 3
    assert "budget" in " ".join(r["questions"]).lower()
    assert r["clarify_rounds"] == 1


def test_just_estimate_skips_questions_and_reports_unknowns():
    r = run(PITCH + " Just estimate.")
    assert not r["needs_clarification"]
    fin = r["business"]["financials"]
    assert fin["status"] == "partial" and fin["profit"] is None
    assert "## 2. Missing information" in r["final_response"]
    assert "Cannot give a full estimate" in r["final_response"]


def test_questions_stop_after_two_rounds():
    r1 = run(PITCH)
    r2 = run("hmm", previous_inputs=r1["inputs"], clarify_rounds=r1["clarify_rounds"])
    r3 = run("hmm again", previous_inputs=r2["inputs"], clarify_rounds=r2["clarify_rounds"])
    assert r2["needs_clarification"] and not r3["needs_clarification"]


# ---------------------------------------------------------------- complete pitch
def test_complete_pitch_numbers_come_from_python():
    r = run(DETAILED)
    fin = r["business"]["financials"]
    assert r["inputs"]["location"] == "Dubai" and r["inputs"]["budget_aed"] == 60000
    assert fin["status"] == "complete"
    assert (fin["revenue"], fin["total_costs"], fin["profit"]) == (24000, 13800, 10200)
    assert fin["payback_months"] == pytest.approx(45000 / 10200)
    assert r["business"]["budget_check"]["within_budget"] is True
    assert set(r["business"]["scenarios"]["scenarios"]) == {"low", "likely", "high"}
    assert r["validation"]["passed"] is True


def test_environment_quantifies_only_what_is_supported():
    cats = run(DETAILED)["environmental"]["categories"]
    energy = cats["energy"]
    assert energy["status"] == "quantified"
    assert energy["kgco2e_per_month"] == pytest.approx(1200 * 0.3833)   # DEWA 2025 factor
    assert cats["water"]["status"] == "activity_data_missing"
    assert cats["waste"]["status"] == "activity_data_missing"
    assert cats["materials"]["status"] == "qualitative_only"
    assert cats["carbon"]["covers"] == ["energy"]


def test_activity_without_verified_factor_is_not_converted():
    r = run(DETAILED + " Water use is 80,000 litres a month and the vans drive 3,000 km a month.")
    cats = r["environmental"]["categories"]
    assert cats["water"]["status"] == "factor_missing" and "kgco2e_per_month" not in cats["water"]
    assert cats["transport"]["status"] == "quantified"          # diesel van factor exists
    assert cats["transport"]["kgco2e_per_month"] == pytest.approx(3000 * 0.249)
    assert cats["carbon"]["covers"] == ["energy", "transport"]


def test_dubai_factor_not_applied_outside_dubai():
    text = DETAILED.replace("Dubai", "Abu Dhabi")
    energy = run(text)["environmental"]["categories"]["energy"]
    assert energy["status"] == "factor_not_applicable" and "Dubai" in energy["reason"]


def test_assumptions_come_before_estimates():
    out = run(DETAILED)["final_response"]
    assert out.index("Assumptions") < out.index("Business model") < out.index("Environmental impact")
    assert "financing" in out   # the simple-calculation caveat is stated


def test_final_response_has_no_unsupported_claims():
    out = run(DETAILED)["final_response"].lower()
    for phrase in ("carbon neutral", "net zero", "zero emission", "guaranteed"):
        assert phrase not in out


# ---------------------------------------------------------------- recalculation
def test_budget_change_recalculates_only_business():
    first = run(DETAILED)
    second = run("My budget is now AED 40,000.", previous_inputs=first["inputs"], previous_results=first["results"])
    assert second["changed_fields"] == ["budget_aed"]
    assert second["recalc"] == {"business": True, "environmental": False, "evidence": False}
    assert second["business"]["budget_check"]["within_budget"] is False
    assert second["business"]["budget_check"]["shortfall"] == 5000
    assert "above your budget" in second["final_response"]


def test_location_change_recalculates_environment():
    first = run(DETAILED)
    second = run("Actually I will operate in Sharjah.", previous_inputs=first["inputs"], previous_results=first["results"])
    assert second["recalc"]["environmental"] is True
    assert second["environmental"]["categories"]["energy"]["status"] == "factor_not_applicable"


def test_scale_change_updates_profit():
    first = run(DETAILED)
    second = run("I now expect 500 washes a month.", previous_inputs=first["inputs"], previous_results=first["results"])
    assert second["business"]["financials"]["profit"] == 500 * 48 - 9000


# ---------------------------------------------------------------- honesty
def test_user_greenwashing_claim_is_flagged():
    r = run(DETAILED + " It will be carbon neutral.")
    assert any("carbon neutral" in i["message"].lower() for i in r["validation"]["issues"])


def test_llm_text_is_screened_for_numbers_and_claims():
    issues = []
    cleaned = clean_text("This is carbon neutral. It saves 40% of water. Water may be reused on site.", "test", issues)
    assert cleaned == "Water may be reused on site."
    assert len(issues) == 2


def test_greener_option_is_quantified_only_with_user_figures():
    no_figures = run(DETAILED)
    assert no_figures["innovation"]["quantified_comparison"] is None
    with_figures = run(DETAILED + " The recycling system has an extra investment of AED 15,000 and saves AED 500 a month.")
    comparison = with_figures["innovation"]["quantified_comparison"]
    assert comparison["profit_change_per_month"] == 500 and comparison["extra_investment"] == 15000
    assert comparison["calculated_by"] == "python"


def test_alternatives_have_no_numbers():
    for alt in run(DETAILED)["validation"]["clean"]["alternatives"]:
        assert not any(ch.isdigit() for ch in json.dumps(alt))


# ---------------------------------------------------------------- fact sheet
def test_fact_sheet_lookup():
    assert fact_sheet.get_fact("uae_vat_standard_rate")["value"] == 5
    grid = fact_sheet.get_grid_emission_factor("Dubai")
    assert grid["applicable"] and grid["fact"]["value"] == 0.3833 and grid["fact"]["year"] == 2025
    assert fact_sheet.get_grid_emission_factor("Abu Dhabi")["applicable"] is False
    assert fact_sheet.get_grid_emission_factor(None)["applicable"] is False
    assert fact_sheet.search_facts("electricity tariff")[0]["topic"] == "electricity_tariff"


def test_unverified_candidate_is_not_used_as_value():
    fact = fact_sheet.get_fact("dubai_waste_fee_cd_treatment")
    assert fact["value"] is None and fact["candidate_value"] == 2.0 and fact["verified"] is False


def test_fact_sheet_integrity():
    data = json.loads((ROOT / "data" / "fact_sheet.json").read_text(encoding="utf-8"))
    sources = {s["id"] for s in json.loads((ROOT / "data" / "sources.json").read_text(encoding="utf-8"))["sources"]}
    for fact in data["facts"]:
        assert set(fact["source_ids"]) <= sources, fact["id"]
        if fact["value"] is None:
            assert not fact["status"].startswith("verified"), fact["id"]
        else:
            assert fact["status"].startswith("verified") and fact["source_ids"] and fact["unit"], fact["id"]
    assert len(fact_sheet.list_unknown_facts()) >= 10   # honest: most items are still unknown


# ---------------------------------------------------------------- tools without keys
def test_web_search_without_keys_returns_message():
    r = search_web("anything")
    assert r["status"] == "no_api_key" and r["results"] == [] and "not configured" in r["message"]


def test_web_search_results_are_never_verified(monkeypatch):
    class FakeResponse:
        def raise_for_status(self): pass
        def json(self): return {"results": [{"title": "T", "url": "https://example.org", "content": "snippet"}]}

    monkeypatch.setenv("TAVILY_API_KEY", "dummy")
    monkeypatch.setattr("tools.tools.requests.post", lambda *a, **k: FakeResponse())
    r = search_web("q")
    assert r["status"] == "ok" and r["results"][0]["url"] == "https://example.org" and r["results"][0]["verified"] is False


def test_web_search_failure_is_handled(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "dummy")
    def boom(*a, **k): raise ConnectionError("offline")
    monkeypatch.setattr("tools.tools.requests.post", boom)
    assert search_web("q")["status"] == "error"


# ---------------------------------------------------------------- project hygiene
def test_env_files_contain_only_blank_placeholders():
    for name in (".env.example",):      # .env holds your real keys locally and is git-ignored
        values = {}
        for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                values[k.strip()] = v.strip()
        for key in ("GROQ_API_KEY", "GOOGLE_API_KEY", "TAVILY_API_KEY", "BRAVE_API_KEY", "LANGSMITH_API_KEY", "CLIMATIQ_API_KEY"):
            assert values[key] == "", f"{name}: {key} must be blank"
        assert values["GROQ_MODEL"] == "openai/gpt-oss-120b"
        assert values["LANGSMITH_PROJECT"] == "GreenVenture" and values["WHISPER_MODEL"] == "base"


def test_no_hardcoded_keys_in_code():
    import re
    pattern = re.compile(r"(gsk_|tvly-|AIza|sk-)[A-Za-z0-9_\-]{10,}")
    for path in ROOT.rglob("*.py"):
        assert not pattern.search(path.read_text(encoding="utf-8")), path


def test_all_python_files_compile():
    for path in ROOT.rglob("*.py"):
        compile(path.read_text(encoding="utf-8"), str(path), "exec")


# ---------------------------------------------------------------- regressions
def test_each_agent_has_its_own_prompt():
    assert "Business Model Agent" in llm_module.BUSINESS_SYSTEM
    assert "Environmental Impact Agent" in llm_module.ENV_SYSTEM
    assert "Green Innovation Agent" in llm_module.INNOVATION_SYSTEM


def test_bad_or_retired_model_names_are_repaired(monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b - on_demand")
    assert llm_module.model_name("GROQ_MODEL", "d") == "openai/gpt-oss-120b"
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.0-flash")
    assert llm_module.model_name("GEMINI_MODEL", "gemini-3.6-flash") == "gemini-3.6-flash"


def test_quantity_is_not_read_as_price():
    found = llm_module.extract_inputs_by_rules("I'll sell 3,000 coffees per month at 18 dirhams each.")
    assert found["price_per_unit"] == 18 and found["scale_quantity_per_month"] == 3000


def test_car_wash_water_benchmark_follows_scale():
    first = run(DETAILED)
    rows = first["environmental"]["water_benchmark"]["rows"]
    assert rows[0]["m3_per_month"] == [48, 72] and rows[1]["m3_per_month"] == [6, 12]
    second = run("I now expect 500 washes a month.", previous_inputs=first["inputs"], previous_results=first["results"])
    assert second["environmental"]["water_benchmark"]["rows"][0]["m3_per_month"] == [60, 90]


def test_tax_checkpoints():
    vat, corporate = run(DETAILED)["business"]["tax_check"]
    assert "288,000" in vat and "voluntary" in vat
    assert "122,400" in corporate and "within" in corporate


def test_evidence_is_limited_to_relevant_facts():
    ids = {f["id"] for f in run(DETAILED)["evidence"]["facts"]}
    assert "dewa_grid_ef_2025" in ids and not ids & {"dewa_ev_charging_ac", "dubai_waste_fee_weee", "dewa_grid_ef_2020"}
    elsewhere = run(DETAILED.replace("Dubai", "Sharjah"))["evidence"]["facts"]
    assert not any(f["geography"].startswith("Dubai") for f in elsewhere if f["verified"] and not f["id"].startswith("car_wash"))


def test_no_new_questions_after_just_estimate():
    first = run(PITCH + " Just estimate.")
    second = run("My budget is 50,000 AED.", previous_inputs=first["inputs"], previous_results=first["results"],
                 clarify_rounds=first["clarify_rounds"])
    assert not second["needs_clarification"] and second["inputs"]["budget_aed"] == 50000
