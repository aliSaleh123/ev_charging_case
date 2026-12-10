"""MILP optimization of EV charge sessions against a price profile (WE+ case 1).

Decision variables, for every 15-minute interval t in which an EV is plugged in:
    p[t]  charging power in watts (integer, >= 0)
    u[t]  1 if the charger is charging in interval t, 0 if suspended (binary)

Constraints:
    min_power_w * u[t] <= p[t] <= max_power_w * u[t]   (either 0 W, or between min and max)
    sum_{t in session s} p[t] * dt = E_s                (energy per session is unchanged)
    p[t] = 0 for every interval in which no EV is plugged in

Objective:
    minimize  sum_t price[t] * p[t] * dt   (EUR, with p in kW and dt in hours)

The binary u[t] is what makes this a MILP instead of an LP: the allowed power set
{0} U [min, max] is not convex, so it cannot be written with continuous variables only.
"""

from __future__ import annotations

import pyomo.environ as pyo
from pyomo.opt import TerminationCondition

from ev_sessions import prepare_sessions


def optimize_ev_charging(
    price_eur_per_kwh: list[float],
    ev_charger_power_w: list[int],
    max_power_w: int,
    min_power_w: int,
    charge_session_times: list[tuple[str, str]],
    interval_minutes: int = 15,
    solver_name: str = "appsi_highs",
    prefer_early_charging: bool = True,
) -> list[int]:
    """Shift each session's energy to its cheapest intervals.

    Args:
        price_eur_per_kwh: Price per interval, EUR/kWh (96 values for 15-minute steps).
        ev_charger_power_w: Current (baseline) charger power per interval, watts.
            Only used to compute how much energy each session needs.
        max_power_w: Maximum charging power, watts (11000).
        min_power_w: Minimum non-zero charging power, watts (4000).
        charge_session_times: (plug-in, unplug) per session as "HH:MM" strings.
        interval_minutes: Length of one interval in minutes.
        solver_name: Any Pyomo MILP solver, e.g. "appsi_highs", "gurobi", "cbc".
        prefer_early_charging: If two schedules cost the same, charge earlier. This only
            breaks ties (equal prices); it never makes a schedule more expensive.

    Returns:
        Optimized charger power per interval in watts, same length as the inputs.
    """
    n = len(price_eur_per_kwh)
    dt_h = interval_minutes / 60.0
    demands = prepare_sessions(
        price_eur_per_kwh,
        ev_charger_power_w,
        max_power_w,
        min_power_w,
        charge_session_times,
        interval_minutes,
    )
    sessions = [d.session for d in demands]
    plugged = {t for s in sessions for t in s.intervals}
    energy_wh = {d.session.session_id: d.energy_wh(interval_minutes) for d in demands}

    # ---- Model ----
    m = pyo.ConcreteModel("ev_charging")
    m.T = pyo.Set(initialize=sorted(plugged), ordered=True)
    m.S = pyo.Set(initialize=[s.session_id for s in sessions])
    session_intervals = {s.session_id: list(s.intervals) for s in sessions}

    # Power is continuous: nothing physical requires whole watts, and extra integer. intgrs only make the MILP harder.
    m.p = pyo.Var(m.T, domain=pyo.NonNegativeIntegers, bounds=(0, max_power_w))  # W
    m.u = pyo.Var(m.T, domain=pyo.Binary)

    m.power_upper = pyo.Constraint(m.T, rule=lambda m, t: m.p[t] <= max_power_w * m.u[t])
    m.power_lower = pyo.Constraint(m.T, rule=lambda m, t: m.p[t] >= min_power_w * m.u[t])
    m.session_energy = pyo.Constraint(
        m.S,
        rule=lambda m, s: sum(m.p[t] for t in session_intervals[s]) * dt_h == energy_wh[s],
    )

    # Cost in EUR: price [EUR/kWh] * p [W] / 1000 * dt [h].
    cost = sum(price_eur_per_kwh[t] * m.p[t] / 1000.0 * dt_h for t in m.T)
    if prefer_early_charging:
        # Tiny penalty that grows with time. Its total is far below the smallest price
        # step (0.01 EUR/kWh), so it only decides between equally cheap intervals.
        eps = 1e-7
        cost += sum(eps * (t / n) * m.p[t] / 1000.0 * dt_h for t in m.T)
    m.cost = pyo.Objective(expr=cost, sense=pyo.minimize)

    # ---- Solve ----
    solver = pyo.SolverFactory(solver_name)
    results = solver.solve(m)
    condition = results.solver.termination_condition
    if condition != TerminationCondition.optimal:
        raise RuntimeError(f"Solver did not find an optimal solution: {condition}")

    optimized = [0] * n
    for t in m.T:
        optimized[t] = round(pyo.value(m.p[t]))
    return optimized
