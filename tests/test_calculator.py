"""Unit tests for tools/tools.py. Run from the project root:  pytest -q"""
import pytest

from tools import tools as calc

FULL = {"price_per_unit": 60, "quantity_per_month": 400, "variable_cost_per_unit": 12,
        "fixed_costs_monthly": 9000, "initial_investment": 45000}


def test_basic_formulas():
    assert calc.calculate_revenue(60, 400) == 24000
    assert calc.calculate_variable_costs(12, 400) == 4800
    assert calc.calculate_total_costs(9000, 4800) == 13800
    assert calc.calculate_profit(24000, 13800) == 10200
    assert calc.calculate_profit_margin(10200, 24000) == pytest.approx(42.5)
    assert calc.calculate_payback_months(45000, 10200) == pytest.approx(45000 / 10200)


def test_full_calculation():
    r = calc.calculate_financials(FULL)
    assert r["status"] == "complete"
    assert r["revenue"] == 24000 and r["profit"] == 10200
    assert r["profit_margin_pct"] == pytest.approx(42.5)
    assert r["payback_months"] == pytest.approx(4.4118, abs=1e-3)
    assert r["calculated_by"] == "python"
    assert "financing" in r["note"] and "depreciation" in r["note"] and "tax" in r["note"] and "working capital" in r["note"]


def test_missing_is_not_zero():
    # without fixed costs we must NOT pretend they are 0 and report a profit
    r = calc.calculate_financials({**FULL, "fixed_costs_monthly": None})
    assert r["status"] == "partial"
    assert r["profit"] is None and r["payback_months"] is None
    assert "fixed costs per month" in r["missing"]
    assert r["revenue"] == 24000  # what CAN be calculated still is


def test_all_missing():
    r = calc.calculate_financials({})
    assert r["status"] == "partial" and len(r["missing"]) == 5
    assert r["revenue"] is None and r["profit"] is None


def test_negative_and_non_numeric_inputs_are_invalid():
    r = calc.calculate_financials({**FULL, "price_per_unit": -5})
    assert r["status"] == "invalid_input" and r["revenue"] is None
    assert calc.calculate_financials({**FULL, "quantity_per_month": "many"})["status"] == "invalid_input"
    assert calc.calculate_financials({**FULL, "initial_investment": float("nan")})["status"] == "invalid_input"
    assert calc.calculate_financials({**FULL, "initial_investment": True})["status"] == "invalid_input"


def test_no_payback_when_profit_zero_or_negative():
    loss = calc.calculate_financials({**FULL, "price_per_unit": 10})   # revenue 4000 < costs 13800
    assert loss["profit"] < 0 and loss["payback_months"] is None and "zero or negative" in loss["payback_note"]
    zero = calc.calculate_financials({**FULL, "price_per_unit": 34.5})  # revenue 13800 = costs
    assert zero["profit"] == pytest.approx(0) and zero["payback_months"] is None


def test_margin_none_when_no_revenue():
    r = calc.calculate_financials({**FULL, "quantity_per_month": 0})
    assert r["revenue"] == 0 and r["profit_margin_pct"] is None


def test_missing_investment_blocks_only_payback():
    r = calc.calculate_financials({**FULL, "initial_investment": None})
    assert r["profit"] == 10200 and r["payback_months"] is None and "investment is missing" in r["payback_note"]


def test_scenarios_need_all_inputs():
    assert calc.calculate_scenarios({**FULL, "variable_cost_per_unit": None}) is None


def test_scenarios_assumed_spread():
    s = calc.calculate_scenarios(FULL)
    assert s["scenarios"]["low"]["quantity_per_month"] == pytest.approx(280)
    assert s["scenarios"]["high"]["quantity_per_month"] == pytest.approx(520)
    assert "ASSUMPTION" in s["basis"]
    assert s["scenarios"]["low"]["profit"] < s["scenarios"]["likely"]["profit"] < s["scenarios"]["high"]["profit"]


def test_scenarios_user_range():
    s = calc.calculate_scenarios(FULL, quantity_low=300, quantity_high=450)
    assert s["scenarios"]["low"]["quantity_per_month"] == 300 and "user" in s["basis"]
