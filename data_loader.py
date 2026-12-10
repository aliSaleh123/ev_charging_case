"""Read the case data from the CSV files in data/."""

from __future__ import annotations

import csv
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"


def load_timeseries(path: Path = DATA_DIR / "timeseries.csv") -> tuple[list[int], list[float]]:
    """Return (ev_charger_power_w, electricity_price_eur_per_kwh), ordered by interval."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["interval"]))
    expected = list(range(len(rows)))
    if [int(r["interval"]) for r in rows] != expected:
        raise ValueError(f"{path.name}: intervals must be 0..{len(rows) - 1} without gaps")
    power_w = [int(r["ev_charger_power_w"]) for r in rows]
    price = [float(r["electricity_price_eur_per_kwh"]) for r in rows]
    return power_w, price


def load_charge_sessions(path: Path = DATA_DIR / "charge_sessions.csv") -> list[tuple[str, str]]:
    """Return [(start_time, end_time), ...] as "HH:MM" strings, ordered by session_id."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["session_id"]))
    return [(r["start_time"], r["end_time"]) for r in rows]
