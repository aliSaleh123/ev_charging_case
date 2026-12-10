"""Shared helpers for both optimizers: charge sessions, input checks and cost.

Both the MILP (ev_charging_milp.py) and the greedy algorithm (ev_charging_greedy.py)
use these, so they read the inputs and validate them in exactly the same way.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ChargeSession:
    """A charge session as interval indices: start is inclusive, end is exclusive."""

    session_id: int
    start_index: int
    end_index: int

    @property
    def intervals(self) -> range:
        return range(self.start_index, self.end_index)


@dataclass(frozen=True)
class SessionDemand:
    """A session plus the energy it must receive.

    power_sum_w is the sum of the baseline power over the session's intervals
    ("watt-intervals"). Energy in Wh = power_sum_w * interval length in hours. Keeping
    it as an integer sum of watts lets the greedy work without rounding errors.
    """

    session: ChargeSession
    power_sum_w: int

    def energy_wh(self, interval_minutes: int) -> float:
        return self.power_sum_w * interval_minutes / 60.0


def time_to_minutes(hhmm: str) -> int:
    """Convert "HH:MM" to minutes after midnight. "24:00" is allowed and means end of day."""
    hours, minutes = hhmm.strip().split(":")
    total = int(hours) * 60 + int(minutes)
    if not 0 <= total <= 24 * 60:
        raise ValueError(f"Time out of range: {hhmm!r}")
    return total


def sessions_to_intervals(
    charge_session_times: list[tuple[str, str]],
    interval_minutes: int,
    n_intervals: int,
) -> list[ChargeSession]:
    """Map (plug-in, unplug) times to interval indices.

    Assumption: if a time is not on an interval boundary, only intervals in which the
    EV is plugged in for the whole interval are used (start rounds up, end rounds down).
    """
    sessions: list[ChargeSession] = []
    for session_id, (start, end) in enumerate(charge_session_times, start=1):
        start_index = math.ceil(time_to_minutes(start) / interval_minutes)
        end_index = math.floor(time_to_minutes(end) / interval_minutes)
        if end_index <= start_index:
            raise ValueError(f"Session {session_id} ({start}-{end}) covers no full interval")
        if end_index > n_intervals:
            raise ValueError(f"Session {session_id} ends after the profile ends")
        sessions.append(ChargeSession(session_id, start_index, end_index))

    ordered = sorted(sessions, key=lambda s: s.start_index)
    for previous, current in itertools.pairwise(ordered):
        if current.start_index < previous.end_index:
            raise ValueError(
                f"Sessions {previous.session_id} and {current.session_id} overlap on one charger"
            )
    return sessions


def prepare_sessions(
    price_eur_per_kwh: list[float],
    ev_charger_power_w: list[int],
    max_power_w: int,
    min_power_w: int,
    charge_session_times: list[tuple[str, str]],
    interval_minutes: int,
) -> list[SessionDemand]:
    """Validate the inputs and return each session with the energy it needs."""
    n = len(price_eur_per_kwh)
    if len(ev_charger_power_w) != n:
        raise ValueError("Price profile and power profile must have the same length")
    if not 0 < min_power_w <= max_power_w:
        raise ValueError("Need 0 < min_power_w <= max_power_w")

    sessions = sessions_to_intervals(charge_session_times, interval_minutes, n)

    plugged = {t for s in sessions for t in s.intervals}
    stray = [t for t in range(n) if ev_charger_power_w[t] != 0 and t not in plugged]
    if stray:
        raise ValueError(f"Baseline has charging outside any session at intervals {stray}")

    demands: list[SessionDemand] = []
    for s in sessions:
        # Energy each session must receive is kept exactly as in the baseline.
        power_sum_w = sum(ev_charger_power_w[t] for t in s.intervals)
        if power_sum_w > max_power_w * len(s.intervals):
            raise ValueError(f"Session {s.session_id} needs more energy than fits in its window")
        if 0 < power_sum_w < min_power_w:
            raise ValueError(
                f"Session {s.session_id} needs less energy than one interval at min power"
            )
        demands.append(SessionDemand(s, power_sum_w))
    return demands


def profile_cost_eur(
    power_w: list[int], price_eur_per_kwh: list[float], interval_minutes: int = 15
) -> float:
    dt_h = interval_minutes / 60.0
    return sum(p / 1000.0 * dt_h * c for p, c in zip(power_w, price_eur_per_kwh))
