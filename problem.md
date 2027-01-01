# Current problem

- Challenge: `two-phase-microchannel-boiling-coldplate@1.0` (Carbon-JAX v3.2 component contract).
- Objective: reduce output-weighted MNMAE on the public practice set across all 16 outputs while preserving all contract and physical-law checks.
- Primary metrics: the 16 per-output NMAEs, named in `facts.json`/SPEC (for example `junction_peak_temp_c`), evaluated on `practice.npz` references. Report baseline, candidate, and delta for every output. Use output-weighted MNMAE as the cycle-level summary and stopping metric; lower is better. A targeted output improvement does not count as overall improvement unless weighted MNMAE falls by at least 0.001. Report all regressions explicitly. Report official Carbon preflight separately; do not describe practice-set results as hidden-exam scores.
- Initial baseline: `src/recipe_v3.py`, mean practice output-weighted MNMAE `0.8519419576`; paired seeds 0–4 and official preflight/laws passed. Current best measured candidate: `experiments/exp_003_flux_beta_dp/recipe_v3.py`, mean weighted MNMAE `0.8293390369`; all five preflights/laws passed. Full per-output results are under `experiments/cycle_003_eval_001/`.
- Shared data: `data/challenge/`; use `train.npz` (216 rows) for training and `practice.npz` (32 rows) for public development evaluation. Do not treat practice as hidden exam data.
- Reproducibility: keep the training procedure fixed and use seeds 0–4 for repeated local experiments. Store split indices and predictions under each unique experiment directory; never duplicate the source data there.
- Constraints: one primary hypothesis per experiment; preserve the starter contract, model interface, and baseline.
- Stop rule: at most 10 completed cycles or 4 consecutive valid cycles without improving the primary metric by at least 0.001 MNMAE. This absolute tolerance is predeclared; a failed evaluation is not an iteration without improvement.
