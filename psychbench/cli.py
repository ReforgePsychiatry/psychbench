"""CLI entrypoint for psychbench."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .gates import verify_manifest
from .providers import reconcile_chart_with_llm
from .runner import (
    compare_paired,
    evaluate_target,
    gated_reference_orchestrator,
    load_dev_charts,
    naive_carry_forward,
    ungated_single_pass_mock,
)

ROOT = Path(__file__).resolve().parent.parent


def _print_summary(s) -> None:
    lo, hi = s.wilson_ci_95
    print(f"{s.target_name}: {s.passed}/{s.n_charts} ({s.pass_rate:.0%}, 95% Wilson CI [{lo:.1%}, {hi:.1%}], med_F1={s.mean_active_med_f1:.2f})")


def main() -> int:
    parser = argparse.ArgumentParser(prog="psychbench")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Run offline baseline vs single-pass vs gated orchestrator demo.")
    p_demo.add_argument("--check-gate", action="store_true", help="Exit non-zero unless gated orchestrator passes 100%%.")
    p_demo.add_argument("--max-cost-usd", type=float, default=5.0)

    p_ver = sub.add_parser("verify-manifest", help="Verify SHA-256 commitments in benchmarks/MANIFEST.sha256.")
    p_ver.add_argument("--holdout-dir", type=Path, default=None)

    p_ins = sub.add_parser("inspect", help="Inspect public dev charts.")
    p_ins.add_argument("--chart-id", default=None)

    p_ev = sub.add_parser("eval", help="Run GA provider models in single-pass and/or gated-loop mode.")
    p_ev.add_argument("--models", nargs="+", required=True)
    p_ev.add_argument("--mode", choices=["single-pass", "gated-loop", "both"], default="both")
    p_ev.add_argument("--max-cost-usd", type=float, default=5.0)
    p_ev.add_argument("--est-cost-per-chart", type=float, default=0.02)
    p_ev.add_argument("--checkpoint", type=Path, default=None)

    args = parser.parse_args()
    charts = load_dev_charts(ROOT / "data" / "dev_charts.jsonl")

    if args.cmd == "verify-manifest":
        ok, errs = verify_manifest(ROOT / "benchmarks" / "MANIFEST.sha256", ROOT, args.holdout_dir)
        if not ok:
            print("MANIFEST VERIFICATION FAILED:", errs)
            return 1
        print("MANIFEST VERIFIED OK")
        return 0

    if args.cmd == "inspect":
        subset = [c for c in charts if args.chart_id is None or c["chart_id"] == args.chart_id]
        for c in subset:
            print(json.dumps({"chart_id": c["chart_id"], "family": c["family"], "title": c["title"], "artifacts": len(c["artifacts"])}))
        return 0 if subset else 1

    if args.cmd == "eval":
        for model in args.models:
            def _call(chart: dict, _m: str = model) -> dict:
                pred, _ = reconcile_chart_with_llm(chart, _m, split="dev")
                return pred

            if args.mode in ("single-pass", "both"):
                s = evaluate_target(charts, _call, f"{model}:single-pass", apply_gate=False, max_cost_usd=args.max_cost_usd, estimated_cost_per_chart=args.est_cost_per_chart, checkpoint_path=args.checkpoint)
                _print_summary(s)
            if args.mode in ("gated-loop", "both"):
                g = evaluate_target(charts, _call, f"{model}:gated-loop", apply_gate=True, max_cost_usd=args.max_cost_usd, estimated_cost_per_chart=args.est_cost_per_chart, checkpoint_path=args.checkpoint)
                _print_summary(g)
        return 0

    naive = evaluate_target(charts, naive_carry_forward, "naive_carry_forward", max_cost_usd=args.max_cost_usd)
    single = evaluate_target(charts, ungated_single_pass_mock, "ungated_single_pass_mock", max_cost_usd=args.max_cost_usd)
    gated = evaluate_target(charts, gated_reference_orchestrator, "gated_reference_orchestrator", max_cost_usd=args.max_cost_usd)
    for s in (naive, single, gated):
        _print_summary(s)
    p_naive = compare_paired(naive, gated)
    p_single = compare_paired(single, gated)
    print(f"McNemar gated vs naive: p={p_naive['mcnemar_p']:.4f} | gated vs single-pass: p={p_single['mcnemar_p']:.4f}")
    if args.check_gate and gated.passed != gated.n_charts:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
