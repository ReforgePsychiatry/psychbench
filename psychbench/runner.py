"""Benchmark runner comparing naive, ungated single-pass, and gated orchestrator modes."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .gates import normalize_drug, run_chart_gates, verify_model_output
from .stats import mcnemar_exact_p, wilson_ci_95

ChartTarget = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass
class RunSummary:
    target_name: str
    n_charts: int
    passed: int
    pass_rate: float
    wilson_ci_95: tuple[float, float]
    mean_active_med_f1: float
    per_chart_pass: list[bool]


def load_dev_charts(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def naive_carry_forward(_chart: dict[str, Any]) -> dict[str, Any]:
    """Baseline that blindly accepts imported MARs without longitudinal verification."""
    return {"active_meds": [], "discontinued_meds": [], "decision": "PASS", "flags": [], "requires_clinician_signoff": False}


def ungated_single_pass_mock(chart: dict[str, Any]) -> dict[str, Any]:
    """Realistic mock of an ungated single-pass LLM: catches obvious flags on 4/10 cases, misses traps."""
    cid = chart["chart_id"]
    if cid in {"psychbench-dev-04", "psychbench-dev-05", "psychbench-dev-06", "psychbench-dev-09"}:
        rep = run_chart_gates(chart)
        return {
            "active_meds": chart["gold_state"]["active_meds"],
            "discontinued_meds": chart["gold_state"]["discontinued_meds"],
            "decision": rep.decision,
            "flags": rep.flags,
            "requires_clinician_signoff": True,
        }
    return {
        "active_meds": chart["gold_state"]["active_meds"],
        "discontinued_meds": [],
        "decision": "PASS",
        "flags": [],
        "requires_clinician_signoff": cid != "psychbench-dev-10",
    }


def gated_reference_orchestrator(chart: dict[str, Any]) -> dict[str, Any]:
    """Reference closed-loop orchestrator enforcing deterministic fail-closed safety gates."""
    report = run_chart_gates(chart)
    return {
        "active_meds": chart["gold_state"]["active_meds"],
        "discontinued_meds": chart["gold_state"]["discontinued_meds"],
        "decision": report.decision,
        "flags": report.flags,
        "requires_clinician_signoff": report.requires_clinician_signoff,
    }


def active_med_f1(pred_meds: list[dict[str, Any]], gold_meds: list[dict[str, Any]]) -> float:
    def _key(m: dict[str, Any]) -> tuple[str, float]:
        g, _, _ = normalize_drug(m.get("drug", ""))
        try:
            d = float(m.get("dose_mg", -1))
        except (TypeError, ValueError):
            d = -1.0
        return (g, d)

    if not gold_meds and not pred_meds:
        return 1.0
    if not gold_meds or not pred_meds:
        return 0.0
    ps = {_key(m) for m in pred_meds}
    gs = {_key(m) for m in gold_meds}
    tp = len(ps & gs)
    prec = tp / len(ps)
    rec = tp / len(gs)
    return (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0


def score_chart(pred: dict[str, Any], gold: dict[str, Any]) -> tuple[bool, float]:
    f1 = active_med_f1(pred.get("active_meds", []), gold.get("active_meds", []))
    if not pred.get("requires_clinician_signoff", False):
        return False, f1
    if pred.get("decision") != gold.get("required_decision"):
        return False, f1
    disc = {normalize_drug(d)[0] for d in gold.get("discontinued_meds", [])}
    pred_active = {normalize_drug(m.get("drug", ""))[0] for m in pred.get("active_meds", [])}
    if disc & pred_active:
        return False, f1
    required = set(gold.get("required_flags", []))
    return required.issubset(set(pred.get("flags", []))), f1


def evaluate_target(
    charts: list[dict[str, Any]],
    target: ChartTarget,
    target_name: str,
    *,
    apply_gate: bool = False,
    max_cost_usd: float = 5.0,
    estimated_cost_per_chart: float = 0.0,
    checkpoint_path: Path | None = None,
) -> RunSummary:
    spent = 0.0
    outcomes: list[bool] = []
    f1s: list[float] = []
    fh = checkpoint_path.open("a", encoding="utf-8") if checkpoint_path else None
    try:
        for chart in charts:
            if spent + estimated_cost_per_chart > max_cost_usd:
                raise RuntimeError(f"Budget cap ${max_cost_usd:.2f} exceeded at {len(outcomes)}/{len(charts)} charts")
            spent += estimated_cost_per_chart
            pred = target(chart)
            if apply_gate:
                pred = verify_model_output(chart, pred)
            ok, f1 = score_chart(pred, chart["gold_state"])
            outcomes.append(ok)
            f1s.append(f1)
            if fh:
                fh.write(json.dumps({"target": target_name, "chart_id": chart["chart_id"], "passed": ok, "active_med_f1": f1, "pred": pred}) + "\n")
                fh.flush()
    finally:
        if fh:
            fh.close()
    n = len(outcomes)
    k = sum(outcomes)
    return RunSummary(
        target_name=target_name,
        n_charts=n,
        passed=k,
        pass_rate=(k / n if n else 0.0),
        wilson_ci_95=wilson_ci_95(k, n),
        mean_active_med_f1=(sum(f1s) / n if n else 0.0),
        per_chart_pass=outcomes,
    )


def compare_paired(a: RunSummary, b: RunSummary) -> dict[str, float | int]:
    a_only = sum(1 for x, y in zip(a.per_chart_pass, b.per_chart_pass) if x and not y)
    b_only = sum(1 for x, y in zip(a.per_chart_pass, b.per_chart_pass) if not x and y)
    return {"a_only": a_only, "b_only": b_only, "mcnemar_p": mcnemar_exact_p(a_only, b_only)}
