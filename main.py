"""Run case 1: read the CSVs, optimize the EV charger profile, print and save the result.

Usage:
    python main.py                      # run both methods and compare them
    python main.py --method greedy      # greedy only (no solver needed)
    python main.py --method milp        # MILP only, HiGHS (pip install highspy)
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from data_loader import load_charge_sessions, load_timeseries
from ev_charging_greedy import optimize_ev_charging_greedy
from ev_sessions import profile_cost_eur, sessions_to_intervals
from ev_charging_milp import optimize_ev_charging

MAX_POWER_W = 11_000
MIN_POWER_W = 4_000
INTERVAL_MINUTES = 15
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def run_method(
    method: str,
    price: list[float],
    baseline_w: list[int],
    session_times: list[tuple[str, str]],
) -> list[int]:
    common = {
        "price_eur_per_kwh": price,
        "ev_charger_power_w": baseline_w,
        "max_power_w": MAX_POWER_W,
        "min_power_w": MIN_POWER_W,
        "charge_session_times": session_times,
        "interval_minutes": INTERVAL_MINUTES,
    }
    if method == "greedy":
        return optimize_ev_charging_greedy(**common)

    return optimize_ev_charging(**common)


def report(
    name: str,
    optimized_w: list[int],
    baseline_w: list[int],
    price: list[float],
    session_times: list[tuple[str, str]],
    seconds: float,
) -> None:
    dt_h = INTERVAL_MINUTES / 60
    sessions = sessions_to_intervals(session_times, INTERVAL_MINUTES, len(price))
    assert all(p == 0 or MIN_POWER_W <= p <= MAX_POWER_W for p in optimized_w), "power out of range"
    print(f"\n=== {name} ({seconds * 1000:.1f} ms) ===")
    print(
        f"{'session':>7} {'window':>13} {'energy kWh':>10} {'cost before':>12} {'cost after':>11}"
    )
    for s, (start, end) in zip(sessions, session_times):
        idx = list(s.intervals)
        e_before = sum(baseline_w[t] for t in idx) * dt_h / 1000
        e_after = sum(optimized_w[t] for t in idx) * dt_h / 1000
        assert abs(e_before - e_after) < 1e-9, "energy per session changed"
        c_before = profile_cost_eur([baseline_w[t] for t in idx], [price[t] for t in idx])
        c_after = profile_cost_eur([optimized_w[t] for t in idx], [price[t] for t in idx])
        print(
            f"{s.session_id:>7} {start + '-' + end:>13} {e_after:>10.2f} {c_before:>11.2f}€ {c_after:>10.2f}€"
        )

    total_before = profile_cost_eur(baseline_w, price)
    total_after = profile_cost_eur(optimized_w, price)
    saving = total_before - total_after
    print(
        f"Total cost: {total_before:.2f}€ -> {total_after:.2f}€ (saves {saving:.2f}€, {saving / total_before:.0%})"
    )
    print(f"Optimized profile (W, 96 x 15 min):\n{optimized_w}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--method", choices=["milp", "greedy", "both"], default="both")
    args = parser.parse_args()

    baseline_w, price = load_timeseries()
    session_times = load_charge_sessions()

    methods = ["greedy", "milp"] if args.method == "both" else [args.method]
    results: dict[str, list[int]] = {}
    for method in methods:
        t0 = time.perf_counter()
        results[method] = run_method(method, price, baseline_w, session_times)
        report(
            method.upper(),
            results[method],
            baseline_w,
            price,
            session_times,
            time.perf_counter() - t0,
        )

    if len(results) == 2:
        cost_g = profile_cost_eur(results["greedy"], price)
        cost_m = profile_cost_eur(results["milp"], price)
        same = results["greedy"] == results["milp"]
        print(
            f"\nGreedy vs MILP: cost {cost_g:.4f}€ vs {cost_m:.4f}€, "
            f"{'identical profiles' if same else 'different profiles (ties between equal prices)'}"
        )
        # The greedy is exactly optimal; the MILP may stop within the solver's optimality gap.
        assert cost_g <= cost_m + 1e-9, "MILP beat the greedy, so the greedy is not optimal"

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "optimized_ev_charger_power.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "interval",
                "start_time",
                "price_eur_per_kwh",
                "baseline_power_w",
                *[f"{m}_power_w" for m in methods],
            ]
        )
        for t, (b, c) in enumerate(zip(baseline_w, price)):
            minutes = t * INTERVAL_MINUTES
            w.writerow(
                [
                    t,
                    f"{minutes // 60:02d}:{minutes % 60:02d}",
                    c,
                    b,
                    *[results[m][t] for m in methods],
                ]
            )
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
