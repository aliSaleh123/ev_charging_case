"""Greedy optimization of EV charge sessions against a price profile (WE+ case 1).

No solver needed. For this exact problem the greedy is provably optimal, because:

1. Sessions are independent: the cost is a sum over sessions and no constraint links
   them (one charger, no overlap, energy cannot move between EVs).
2. Inside one session the only constraints are the energy total and the per-interval
   power set {0} U [min, max]. That is a fractional knapsack with a minimum fill.

Algorithm for one session that needs a power sum of P (watt-intervals):

    a. Use as few intervals as possible: k = ceil(P / max).
       (Every extra interval must take at least `min` at a higher price, while that
       energy fits into cheaper intervals, so more intervals never help.)
    b. Take the k cheapest intervals (ties: earliest first).
    c. Give each of them `min`, then hand out the rest cheapest-first, up to `max` each.

With min=4 kW and max=11 kW step c reduces to: all at 11 kW, except
    - remainder r >= 4 kW: the last interval gets r
    - remainder r <  4 kW: the last interval gets 4 kW and the one before it 7 kW + r

Complexity: O(N log N) per session for the sort.
"""

from __future__ import annotations

import math

from ev_sessions import prepare_sessions


def schedule_session_greedy(
    prices: list[float],
    power_sum_w: int,
    max_power_w: int,
    min_power_w: int,
) -> list[int]:
    """Optimal power per interval (watts) for one session.

    Args:
        prices: Price of each interval in the session, in time order.
        power_sum_w: Required sum of power over the session (energy / interval length).
        max_power_w: Maximum charging power, watts.
        min_power_w: Minimum non-zero charging power, watts.

    Returns:
        Power per interval in watts, same length and order as `prices`.
    """
    n_slots = len(prices)
    power = [0] * n_slots
    if power_sum_w == 0:
        return power

    # a. Fewest intervals that can hold power_sum_w. If k intervals at `min` already
    #    exceed it, more intervals will too, so then no schedule exists at all
    #    (e.g. min=10 kW, max=11 kW and 25 kW-intervals of energy).
    k = math.ceil(power_sum_w / max_power_w)
    if k > n_slots or k * min_power_w > power_sum_w:
        raise ValueError("No feasible schedule: energy cannot be split into 0 or [min, max] steps")

    # b. The k cheapest intervals; earlier wins on equal price.
    chosen = sorted(range(n_slots), key=lambda i: (prices[i], i))[:k]

    # c. Everyone gets the minimum, then fill the rest cheapest-first.
    for i in chosen:
        power[i] = min_power_w
    remaining = power_sum_w - k * min_power_w
    for i in chosen:
        extra = min(max_power_w - min_power_w, remaining)
        power[i] += extra
        remaining -= extra
    assert remaining == 0
    return power


def optimize_ev_charging_greedy(
    price_eur_per_kwh: list[float],
    ev_charger_power_w: list[int],
    max_power_w: int,
    min_power_w: int,
    charge_session_times: list[tuple[str, str]],
    interval_minutes: int = 15,
) -> list[int]:
    """Same inputs and output as the MILP's optimize_ev_charging, solved greedily.

    Args:
        price_eur_per_kwh: Price per interval, EUR/kWh (96 values for 15-minute steps).
        ev_charger_power_w: Current (baseline) charger power per interval, watts.
            Only used to compute how much energy each session needs.
        max_power_w: Maximum charging power, watts (11000).
        min_power_w: Minimum non-zero charging power, watts (4000).
        charge_session_times: (plug-in, unplug) per session as "HH:MM" strings.
        interval_minutes: Length of one interval in minutes.

    Returns:
        Optimized charger power per interval in watts, same length as the inputs.
    """
    demands = prepare_sessions(
        price_eur_per_kwh,
        ev_charger_power_w,
        max_power_w,
        min_power_w,
        charge_session_times,
        interval_minutes,
    )

    optimized = [0] * len(price_eur_per_kwh)
    for d in demands:
        idx = list(d.session.intervals)
        session_power = schedule_session_greedy(
            [price_eur_per_kwh[t] for t in idx], d.power_sum_w, max_power_w, min_power_w
        )
        for t, p in zip(idx, session_power):
            optimized[t] = p
    return optimized
