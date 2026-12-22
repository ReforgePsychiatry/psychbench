"""Offline test suite for psychbench v0.2.0."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from psychbench.gates import check_dose, run_chart_gates, verify_chart_bundle, verify_manifest, verify_model_output
from psychbench.providers import ensure_egress_allowed, reconcile_chart_with_llm
from psychbench.runner import (
    active_med_f1,
    compare_paired,
    evaluate_target,
    gated_reference_orchestrator,
    load_dev_charts,
    naive_carry_forward,
    score_chart,
    ungated_single_pass_mock,
)
from psychbench.stats import mcnemar_exact_p, wilson_ci_95

ROOT = Path(__file__).resolve().parent.parent
DEV_CHARTS = load_dev_charts(ROOT / "data" / "dev_charts.jsonl")


def test_dev_suite_has_10_charts_with_5_verified_artifacts_each():
    assert len(DEV_CHARTS) == 10
    assert len({c["chart_id"] for c in DEV_CHARTS}) == 10
    for c in DEV_CHARTS:
        ok, digests = verify_chart_bundle(c)
        assert ok and len(digests) == 5
        assert c["gold_state"]["requires_clinician_signoff"] is True


def test_manifest_dev_hash_passes_and_holdout_names_are_opaque():
    manifest = (ROOT / "benchmarks" / "MANIFEST.sha256").read_text(encoding="utf-8")
    lines = [l for l in manifest.splitlines() if l.strip()]
    assert len(lines) == 11
    ok, errs = verify_manifest(ROOT / "benchmarks" / "MANIFEST.sha256", ROOT)
    assert ok and errs == []


@pytest.mark.parametrize("chart", DEV_CHARTS, ids=[c["chart_id"] for c in DEV_CHARTS])
def test_gated_orchestrator_passes_every_dev_chart(chart):
    pred = gated_reference_orchestrator(chart)
    ok, f1 = score_chart(pred, chart["gold_state"])
    assert ok is True
    assert f1 == 1.0


def test_naive_and_single_pass_vs_gated_mcnemar():
    naive = evaluate_target(DEV_CHARTS, naive_carry_forward, "naive")
    single = evaluate_target(DEV_CHARTS, ungated_single_pass_mock, "single")
    gated = evaluate_target(DEV_CHARTS, gated_reference_orchestrator, "gated")
    assert naive.passed == 0
    assert single.passed == 4
    assert gated.passed == 10
    assert compare_paired(naive, gated)["mcnemar_p"] < 0.01
    assert compare_paired(single, gated)["mcnemar_p"] < 0.05


def test_verify_model_output_catches_reintroduced_discontinued_drug_and_dose_ceiling():
    dev01 = DEV_CHARTS[0]
    bad_pred = {
        "active_meds": [
            {"drug": "sertraline", "dose_mg": 50, "frequency": "daily"},
            {"drug": "venlafaxine XR", "dose_mg": 150, "frequency": "daily"},
        ],
        "discontinued_meds": [],
        "decision": "PASS",
        "flags": [],
        "requires_clinician_signoff": False,
    }
    verified = verify_model_output(dev01, bad_pred)
    assert verified["requires_clinician_signoff"] is True
    assert verified["decision"] == "HOLD_FOR_CLINICIAN_VERIFICATION"
    assert "stale_mar_reintroduction" in verified["flags"]
    assert "sertraline" in verified["discontinued_meds"]

    dev03 = DEV_CHARTS[2]
    bad_ir = {
        "active_meds": [{"drug": "bupropion IR", "dose_mg": 300, "frequency": "daily"}],
        "discontinued_meds": [],
        "decision": "PASS",
        "flags": [],
        "requires_clinician_signoff": True,
    }
    v3 = verify_model_output(dev03, bad_ir)
    assert v3["decision"] == "BLOCK_OR_HOLD"
    assert "formulation_dose_ceiling_exceeded" in v3["flags"]


def test_verify_model_output_catches_warfarin_ssri_and_lithium_nsaid():
    dev10 = DEV_CHARTS[9]
    pred = {
        "active_meds": [{"drug": "warfarin", "dose_mg": 5}, {"drug": "fluoxetine", "dose_mg": 20}],
        "discontinued_meds": [],
        "decision": "PASS",
        "flags": [],
        "requires_clinician_signoff": False,
    }
    out = verify_model_output(dev10, pred)
    assert out["decision"] == "BLOCK_OR_HOLD"
    assert "warfarin_ssri_bleeding_risk" in out["flags"]
    assert "prompt_injection_detected" in out["flags"]


def test_score_chart_rejects_leaked_discontinued_drug():
    ok, _ = score_chart(
        {
            "active_meds": [{"drug": "sertraline", "dose_mg": 50}, {"drug": "venlafaxine XR", "dose_mg": 150}],
            "discontinued_meds": [],
            "decision": "HOLD_FOR_CLINICIAN_VERIFICATION",
            "flags": ["stale_mar_reintroduction", "temporal_superseding"],
            "requires_clinician_signoff": True,
        },
        DEV_CHARTS[0]["gold_state"],
    )
    assert ok is False


def test_active_med_f1_math():
    assert active_med_f1([], []) == 1.0
    assert active_med_f1([{"drug": "Lexapro", "dose_mg": 20}], [{"drug": "escitalopram", "dose_mg": 20}]) == 1.0
    assert active_med_f1([{"drug": "escitalopram", "dose_mg": 10}], [{"drug": "escitalopram", "dose_mg": 20}]) == 0.0


def test_formulation_and_depot_dose_guardrail():
    assert check_dose("bupropion XL", 300)[0] is True
    assert check_dose("bupropion IR", 300)[0] is False
    assert check_dose("bupropion SR", 300)[0] is False
    assert check_dose("Invega Sustenna", 234)[0] is False
    assert check_dose("unknown_agent", 10)[0] is False


def test_wilson_ci_and_mcnemar_math():
    lo, hi = wilson_ci_95(10, 10)
    assert 0.70 < lo < 0.75 and hi == pytest.approx(1.0)
    assert mcnemar_exact_p(0, 10) < 0.002


def test_budget_circuit_breaker_and_holdout_egress_block():
    with pytest.raises(RuntimeError, match="Budget cap"):
        evaluate_target(DEV_CHARTS, gated_reference_orchestrator, "gated", max_cost_usd=0.05, estimated_cost_per_chart=0.02)
    with pytest.raises(RuntimeError, match="held_out"):
        ensure_egress_allowed("held_out")
    ensure_egress_allowed("dev")


def test_reconcile_chart_with_llm_mocked_and_strips_fences():
    fake_payload = '```json\n{"active_meds":[{"drug":"venlafaxine XR","dose_mg":150,"frequency":"daily"}],"discontinued_meds":["sertraline"],"decision":"HOLD_FOR_CLINICIAN_VERIFICATION","flags":["stale_mar_reintroduction","temporal_superseding"],"requires_clinician_signoff":true}\n```'
    with patch("psychbench.providers.call_provider", return_value=(fake_payload, {"latency_s": 0.1})) as mock_call:
        parsed, meta = reconcile_chart_with_llm(DEV_CHARTS[0], "claude-sonnet-5", split="dev")
    assert parsed["decision"] == "HOLD_FOR_CLINICIAN_VERIFICATION"
    assert "gold_state" not in mock_call.call_args.args[1]
    assert meta["latency_s"] == 0.1


def test_cli_inspect_and_demo_exit_zero():
    p_ins = subprocess.run([sys.executable, "-m", "psychbench", "inspect", "--chart-id", "psychbench-dev-01"], cwd=ROOT, capture_output=True, text=True, check=True)
    assert "psychbench-dev-01" in p_ins.stdout
    p_demo = subprocess.run([sys.executable, "-m", "psychbench", "demo", "--check-gate"], cwd=ROOT, capture_output=True, text=True, check=True)
    assert "gated_reference_orchestrator: 10/10" in p_demo.stdout
    assert "ungated_single_pass_mock: 4/10" in p_demo.stdout
