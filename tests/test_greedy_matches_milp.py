"""Cross-check the greedy against the MILP on random sessions.

Run with:  python -m pytest tests   (or: python tests/test_greedy_matches_milp.py)
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ev_charging_greedy import optimize_ev_charging_greedy, schedule_session_greedy
from ev_charging_milp import optimize_ev_charging
from ev_sessions import profile_cost_eur


def test_remainder_below_min_power() -> None:
    # 11 + 11 + 2 kW-intervals of energy: the last 2 kW is below the 4 kW minimum.
    assert schedule_session_greedy([0.1, 0.2, 0.3, 0.4], 24_000, 11_000, 4_000) == [
        11_000,
        9_000,
        4_000,
        0,
    ]


def test_random_sessions_match_milp(n_cases: int = 200, seed: int = 0) -> None:
    rng = random.Random(seed)
    for _ in range(n_cases):
        n_slots = rng.randint(1, 16)
        prices = [round(rng.uniform(0.05, 0.30), 2) for _ in range(n_slots)]
        power_sum_kw = rng.choice([0, *range(4, 11 * n_slots + 1)])
        # Baseline: charge as early as possible, which is a valid way to deliver this energy.
        baseline = schedule_session_greedy(list(range(n_slots)), power_sum_kw * 1000, 11_000, 4_000)
        end = n_slots * 15
        sessions = [("00:00", f"{end // 60:02d}:{end % 60:02d}")]

        greedy = optimize_ev_charging_greedy(prices, baseline, 11_000, 4_000, sessions)
        milp = optimize_ev_charging(prices, baseline, 11_000, 4_000, sessions)
        cost_greedy = profile_cost_eur(greedy, prices)
        cost_milp = profile_cost_eur(milp, prices)
        # The greedy is exactly optimal, so the MILP can never beat it...
        assert cost_greedy <= cost_milp + 1e-9, (prices, baseline)
        # ...but the MILP may stop slightly above it: solvers accept a solution once it is
        # within their relative optimality gap (HiGHS default mip_rel_gap = 1e-4).
        assert cost_milp <= cost_greedy * (1 + 1e-4) + 1e-9, (prices, baseline)


if __name__ == "__main__":
    test_remainder_below_min_power()
    test_random_sessions_match_milp()
    print("all tests passed")
