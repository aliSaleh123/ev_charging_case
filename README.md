# we_positive: EV charging optimization (WE+ case 1)

Shifts the energy of each EV charge session to the cheapest 15-minute intervals while
it is plugged in. Two independent implementations with the same inputs and output:

- a mixed-integer linear program (MILP) in Pyomo, which extends to harder variants, and
- a greedy algorithm, which is provably optimal for this exact case and needs no solver.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python main.py                          # run both methods and compare them
python main.py --method greedy          # greedy only (no solver needed)
python main.py --method milp            # MILP only, HiGHS (installed with highspy)
python -m pytest tests                  # greedy vs MILP on 200 random sessions
```

Output on the case data:

```
session        window energy kWh  cost before  cost after
      1   02:00-06:30      27.50        3.55€       3.52€
      2   09:00-14:30      35.75        5.06€       2.34€
      3   17:00-23:00      38.50       11.30€       9.16€

Total cost: 19.91€ -> 15.02€ (saves 4.89€, 25%)
```

Both methods reach the same cost (15.02 €). Their profiles differ only between intervals
with equal prices. The 96-value profiles are printed and saved to
`results/optimized_ev_charger_power.csv`.

## Files

| File | What it does |
|---|---|
| `data/timeseries.csv` | 96 intervals: start time, baseline charger power (W), price (EUR/kWh) |
| `data/charge_sessions.csv` | Plug-in and unplug time of each session |
| `data_loader.py` | Reads the two CSVs |
| `ev_sessions.py` | Shared by both methods: session times to intervals, input checks, cost |
| `ev_charging_milp.py` | `optimize_ev_charging(...)`: builds and solves the MILP |
| `ev_charging_greedy.py` | `optimize_ev_charging_greedy(...)`: the greedy, no solver |
| `main.py` | Loads data, runs one or both methods, prints costs, writes the result CSV |
| `tests/` | Checks the greedy against the MILP on random sessions |

## The function

```python
def optimize_ev_charging(
    price_eur_per_kwh: list[float],          # 96 prices
    ev_charger_power_w: list[int],           # 96 baseline powers, W
    max_power_w: int,                        # 11000
    min_power_w: int,                        # 4000
    charge_session_times: list[tuple[str, str]],  # [("02:00", "06:30"), ...]
    interval_minutes: int = 15,
    solver_name: str = "appsi_highs",
    prefer_early_charging: bool = True,
) -> list[int]:                              # 96 optimized powers, W
```

## Model

Sets: `T` = intervals in which an EV is plugged in, `S` = sessions, `T_s` = intervals of session `s`.
`dt` = 0.25 h.

Variables, for each `t` in `T`:

- `p[t]` charging power in W, integer, `0 <= p[t] <= P_max`
- `u[t]` binary, 1 = charging, 0 = suspended

Constraints:

1. `P_min * u[t] <= p[t] <= P_max * u[t]`: power is either 0 or between 4 and 11 kW.
2. `sum_{t in T_s} p[t] * dt = E_s` for each session: the energy of every session stays
   the same as in the baseline, so energy never moves between sessions (different EVs).
3. `p[t] = 0` outside sessions (those intervals have no variable at all).

Objective: minimize `sum_t price[t] * p[t]/1000 * dt` (EUR).

Why a MILP and not an LP: the allowed power set `{0} ∪ [4, 11] kW` has a gap, so it is not
convex. The binary `u[t]` models that "either off, or at least 4 kW" choice. Without
the 4 kW minimum the problem would be a plain LP, and even a greedy "fill the cheapest
intervals first" would be optimal.

In this data set every session's energy is an exact multiple of one interval at 11 kW,
so the minimum never binds and the result equals the greedy answer (checked). The
minimum does matter when there is a remainder, for example a session needing
`11 + 11 + 2` kW-intervals of energy cannot end with a 2 kW interval; the model returns
`[11000, 9000, 4000]` instead.

## Greedy algorithm

The problem separates per session: the cost is a sum over sessions and no constraint
links them. Inside one session the only constraints are the energy total and the
per-interval power set `{0} ∪ [4, 11] kW`, which makes it a fractional knapsack with a
minimum fill. For a session that needs `P` kW-intervals of energy:

1. Use the fewest intervals possible: `k = ceil(P / 11)`. Any extra interval has to take
   at least 4 kW at a higher price, while that energy fits into cheaper intervals.
2. Take the `k` cheapest intervals, with earlier first on equal price.
3. Give each 4 kW, then hand out the rest cheapest-first up to 11 kW each.

With 4 and 11 kW, step 3 means: all at 11 kW, except for the remainder `r = P − 11(k−1)`.
If `r ≥ 4` the last interval gets `r`. If `r < 4` the last gets 4 kW and the one before
it gets `7 + r` kW. This runs in O(N log N) per session.

The greedy is exact. The MILP stops once it is within the solver's optimality gap
(HiGHS default `mip_rel_gap = 1e-4`), so on some random sessions it lands a tiny bit
above the greedy, e.g. 4.11761 € vs 4.1175 €. The test allows for that.

The greedy only works because each session has a single energy constraint. Anything
that couples intervals or sessions (several chargers on one grid limit, ramp limits, a
battery) breaks it, while the MILP just gets one more constraint.

## Assumptions

- Session times not on a 15-minute boundary are rounded inward (start up, end down), so
  the EV is plugged in for every interval the model may use.
- The energy each EV needs is the energy it got in the baseline profile (no SoC data).
- No charging losses or tapering, as stated in the case. The price is known in advance.
- Ties (equal prices) are broken towards charging earlier, which gives the driver more
  energy sooner if they leave early. The tie-breaker is too small to change the cost.
- One charger, non-overlapping sessions (checked, an error is raised otherwise).

## Exercise question: why model the charger, not the EV or the session?

- The charger is the asset WE+ can actually control and see: it is a fixed device at a
  known grid connection, it receives the power setpoints (for example over OCPP), and it
  reports measurements. The EV is usually a black box with no direct data access (no SoC,
  no battery limits) and changes from session to session.
- The charger is persistent; EVs and sessions are temporary. A session is just a period
  of the charger's state (plugged in from t1 to t2), so modelling the charger gives one
  stable entity with a history and many sessions over time.
- Grid limits, contracts and site constraints apply at the charger and connection level,
  so that is the level where optimization and aggregation (for example a mobility hub)
  have to happen.

## Possible extensions

- Several chargers sharing a grid connection limit (add `sum_c p[c,t] <= limit`).
- Unknown unplug time or energy demand: use a forecast and re-optimize as data arrives.
- Plot baseline vs optimized power against the price curve.
