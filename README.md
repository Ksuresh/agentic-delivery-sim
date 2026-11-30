# chad-sim (v2.0): delivery speed limit, review coupling and team design in agent-assisted software delivery

Discrete-event simulator, tests, experiments, validation and audit for the paper
*"Faster Code, Same Delivery? Review Coupling, Bottleneck Migration and Team Design in Agent-Assisted Software Delivery"*.

Repository: https://github.com/Ksuresh/agentic-delivery-sim (tag `v1.5` matches the submitted manuscript).
Code and results only; the manuscript is distributed separately.

## v2.0: delivery speed limit (JSEP manuscript)

v2.0 adds the closed-form delivery speed limit and the experiments of the manuscript
"How Much Agent Speed Can a Software Team Use? A Delivery Speed Limit and Restructuring Rules
for Agent-Assisted Development".

- `chad/speedlimit.py`: delivery ceiling T(a), saturation interval S = [a_lo, a_hi], review-bound
  optimum (including the gamma = 0 case), review-work shares, numerical ceiling for convex and
  saturating coupling.
- Experiments (run with `python -m experiments.<name>` from the repository root; seeds are fixed):

| Script | Manuscript | Output in `results/` |
|---|---|---|
| `calibrated` | parameter ranges, delta check | `CAL_*` |
| `patterns_jsep` | pattern check (Table 4) | `PAT_summary.json` |
| `validate_limit` | simulation agreement, 240 designs | `VAL_*` |
| `horizon_check` | longer-horizon check | `HOR_*` |
| `coupling_sensitivity` | coupling forms | `COUP_*` |
| `convex_outliers` | convex-coupling outliers | `CONVEX_outliers_*` |
| `gamma0_qa` | Corollary 1(ii) check | `GAMMA0_summary.json` |
| `team_design`, `td_stats` | operating models, overload | `TD_runs.csv`, `TD_summary.csv`, `TD_stats.json` |
| `td_arrival`, `td_eta_arrival`, `td_followup` | demand levels, AI-verified share, backlog and fixed follow-up | `TD_arrival.csv`, `TD_eta_arrival.csv`, `TD_followup.csv` |
| `discovery_rate` | sustained discovery rate | `DISC_summary.json` |
| `jsep_stats` | confidence intervals, TOST, inventory | `JSEP_stats.json` |
| `jsep_extras`, `xp_figures` | design map, worked example, figures | `JSEP_extras.json`, `figures/` |

## Changes in v1.4
- `summary()` adds `lead_rmst16` (fixed-horizon restricted mean lead time: items committed at least 16 weeks
  before the run end, each lead time truncated at 16 weeks) and `frac_over16`. All earlier metrics are
  unchanged bit-for-bit; E3 and E7 were re-run to add the new columns.
- `analysis.py` adds: censoring robustness (`table_E3_censoring_check.csv`, `table_E7_censoring_check.csv`,
  `K["CENS"]`); PRCC with indicator coding for coupling form and review rights
  (`table_E8_prcc_indicator.csv`, `K["PRCC_IND"]`); exact one-sided 95% bounds on detector false-alarm
  rates (`K["FA_UB"]`).
- The CHAD weekly step (`Sim.adapt`) is documented as Algorithm 1 in the manuscript.

## Layout
- `chad/sim.py` — event-driven simulator: P → I → Q → R with rework, prerequisites, governance invariants,
  review capability (full / partial / restricted), three review-coupling forms, AI-assisted review (η),
  agent cost, and ten operating models (`scrum`, `scrum_cr`, `fixed`, `flow`, `pods`, `xpods`, `static`,
  `adaptive`, `adaptive_swarm`, `dedicated`). Also the fluid model: `work_per_item`, `fluid_capacities`,
  `fluid_pooled` (Lemma 1, exact), `fluid_static_n`, `make_team`.
- `tests/` — 79 verification tests (conservation, no self-review, QA-only high-risk review, review-capability
  rules, reproducibility, common random numbers across team structures, deterministic limit vs fluid ceiling,
  closed form vs LP solver).
- `experiments/run_all.py` — E1–E8, pattern-oriented validation (POM) and migration detector (fixed seeds).
- `experiments/analysis.py` — every number quoted in the paper → `results/key_numbers.json` and summary tables.
- `experiments/figures.py` — all figures.
- `experiments/audit.py` — internal reproducibility audit (separately implemented, written by the author; not third-party replication) → `results/AUDIT.md`.
- `results/` — raw CSVs (132,760 runs + 270 detector runs), summary tables, key numbers, audit report.
- `figures/` — PNG figures.

## Reproduce
```bash
pip install -r requirements.txt
python -m pytest -q tests                              # 79 tests, ~2 s
python -m experiments.run_all --jobs 2                 # ~22 min on 2 cores
python -m experiments.analysis
python -m experiments.figures
python -m experiments.audit                            # writes results/AUDIT.md
```
Run a subset with `--only E3,E7` (keys: FLUID, DET, DETS, E1–E8, E1D, POM, POMA).
Seed bases: E1 1000, E2 2000, E3 3000, E4 4000, E5 5000, E6 6000, E7 7000, E8 8000, POM 10000, detector 11000.
