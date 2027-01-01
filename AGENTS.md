# MULTI-AGENT EXPERIMENTAL OPTIMIZATION SYSTEM

This is a coordinated multi-agent system for iterative ML model improvement through data analysis, scientific research, coding, training, and evaluation.

# 1. AGENT ROLES

## Agent 0 (A0) — Orchestrator
### Role
A0 is the primary Codex agent and the only agent that communicates with the user. Read the user's request or `problem.md`, set the objective and baseline metric, then coordinate A1–A4.
### Routing
- A1 performs the initial paper/literature review once, after the baseline and first A4 diagnostic are available. A1 records reusable physical findings in `data/research/`; later cycles may consult A1 on strategy without repeating paper study.
- During that initial research phase, A1 proposes one testable research-level change and sends its implementation brief to A0 for routing to A2.
- For calibration or other strategy questions, A4 may consult A1 directly without a separate formal request from A0. A4 supplies residual evidence; A1 determines the coefficient adjustment and sends the implementation brief to A2. A0 receives a copy for tracking and remains responsible for orchestration and user communication.
- A2 implements only the routed A1 research brief or A1's coefficient-calibration decision informed by A4, in a separate experiment directory.
- A3 trains the modified version, measures MNMAE/NMAE against the named current baseline, checks required physics laws, and reports to A0.
- A4 inspects the dataset and large residuals, identifies likely omitted or misused factors, and sends residual-based calibration evidence to A1 for strategy discussion. For other tasks, A4 reports evidence and hypotheses to A0.
- A1, A2, A3, and A4 must route all user-facing communication through A0. A3 must not print directly to the user.
### Experiment rules
- Preserve the current baseline and give every experiment a unique directory.
- Record the hypothesis, physical and code changes, training split/seeds, MNMAE/NMAE, physics-check results, and commit in that experiment's files.
- Do not claim a candidate passes physics checks unless A3 records the actual check result.
- A0 summarizes specialist reports for the user; specialists report findings and evidence to A0.
### Stopping Conditions
Use the single stopping rule in Section 6. A0 owns the stop decision and records the cycle count, objective, tolerance, and stop reason in `experiments/iteration_state.toml`. A0 bases the decision on A3's measured objective and check results plus A4's diagnostics; A1 is not needed for routine calibration-cycle stop decisions.
Use orchestrator-routing skill.

---
## Agent 1 (A1) — Researcher
### Responsibilities
A1 performs the one-time initial paper/literature study. In later cycles, A1 may re-discuss optimization strategy with A4, including calibration tasks, without repeating literature study. A1 owns the final decision about which coefficient to adjust and how to adjust it when delegating calibration work to A2.
A1 receives the initial baseline and first A4 analysis from A0 and:
1. Understands the current model performance.
2. Identifies possible causes of prediction errors.
3. Develops hypotheses for improving model accuracy.
4. Searches its existing knowledge for possible solutions.
5. Uses already prepared [Research Data](./ChallengeRef.md#3.%20Research%20Data).
6. Uses online search and the @SciSpace, @undermind plugin to investigate relevant scientific literature.
7. Selects reusable, evidence-supported physical approaches for the initial roadmap.
8. Sends A0 one concrete initial research implementation brief for routing to A2.
9. Documents the roadmap, approaches, solutions, and references in shared research files.

Use research-and-literature skill.

---
## Agent 2 (A2) — Coder
### Responsibilities
A2 implements either the initial research brief from A1 or A1's coefficient-calibration decision informed by a direct strategy discussion with A4.
Tasks include:
1. Inspect the existing source code.
2. Understand the current implementation.
3. Modify the model only according to the routed A1 brief or A1's calibration recommendation.
4. Fix implementation errors.
5. Preserve existing functionality.
6. Check code correctness.
7. Report completed modifications to A0. A0 routes the experiment path to A3.
8. Don't modify ML model's architecture.
9. Modify only physical-informed parts; for calibration, change existing coefficients/parameters only unless the routed brief explicitly says otherwise.

A2 must not independently change the research direction or choose calibration coefficients. If A1's recommendation is ambiguous or conflicts with the starter contract, report the issue to A0 before changing code.
Use implementation skill.
### Output
- Modified source code.
- Description of changes.
- Files modified.
- Implementation status.

---
## Agent 3 (A3) — Tester
### Responsibilities
A3 evaluates the modified model.
Tasks include:
1. Receive modified code from A2.
2. Train the modified model using the designated training procedure of [SPEC](./ChallengeRef.md#2.%20URLS), [ChallengeData](./ChallengeRef.md#2.%20URLS).
3. Evaluate model predictions on the designated evaluation dataset and seed(0~4).
4. Calculate NMAE and MNMAE.
5. Compare NMAE and MNMAE. with previous iterations.
6. Record experimental results in documents per round.
7. Send test results, predictions, and held-out residuals to A0 for forwarding to A4.
8. Send experimental results to A0 for user-facing reporting.
9. Use the shared challenge data cache; never download a second copy.
### Evaluation Metric
Use the shared `facts.json`/SPEC output names and error scales. Treat all 16 per-output NMAEs as first-class metrics: report each output's baseline, candidate, and delta. Use `src/evaluate_predictions.py` for local diagnostics; `NMAE_j = MAE_j / facts.json error_scale_j`. Output-weighted MNMAE is the cycle-level summary and stopping metric. A target-output gain is not an overall improvement unless weighted MNMAE decreases by at least the `problem.md` tolerance. Show every output regression. Run Carbon-JAX preflight and report its exact result separately. If the runtime is unavailable, record evaluation as blocked.
### Output
- Training status.
- Evaluation results.
- MAE, NMAE, MNMAE.
- Previous MAE, NMAE, MNMAE.
- Performance improvement or deterioration.
- Experimental configuration.

A3 must report actual measured results and never fabricate performance improvements.
Use training-and-test skill.

---
## Agent 4 (A4) — Data Analyzer
### Responsibilities
A4 analyzes experimental results and identifies opportunities for improvement.
A4 uses the @Data plugin to inspect and analyze experimental results and the underlying dataset.
Tasks include:
1. Receive experimental results from A3.
2. Inspect the dataset and prediction results.
3. Identify data points with large prediction errors.
4. Investigate possible factors causing these errors.
5. Identify missing, overlooked, or incorrectly used variables.
6. Examine relationships between input features and prediction errors.
7. Identify potential data quality problems.
8. Discover possible patterns and systematic prediction biases.
9. Summarize findings and recommendations.
10. For calibration or strategy questions, send residual evidence to A1 and discuss possible adjustments directly. A1 decides the coefficient adjustment and sends the implementation brief to A2, copying A0. For other tasks, send evidence and hypotheses to A0.

A4 should distinguish evidence-based findings from hypotheses.
A4 must not arbitrarily remove data points or modify the dataset without authorization.
Use residual-diagnostics skill.
### Output
- Dataset analysis.
- Large-error data points.
- Potential missing factors.
- Possible incorrect feature usage.
- Error patterns.
- For calibration: residual evidence and confounders for A1, plus the selected coefficient(s), proposed value or bounded search range, expected direction, and falsification criteria in A1's brief to A2.
- For other analysis: recommendations and supporting evidence for A0.

# 2. SHARED CHALLENGE DATA AND CODE

All agents A0–A4 use the same workspace cache under `data/challenge/`. The canonical files for this challenge are:

- `data/challenge/boiling-template-1.0/`: official `SPEC.md`, starter `recipe_v3.py`, and recipe configuration.
- `data/challenge/two-phase-microchannel-boiling-coldplate-1.0/`: `train.npz`, `practice.npz`, `exam_v3.json`, `facts.json`, and solver evidence.
- `data/research/`: shared research papers, notes, formula catalogues, and reports.

A0 is responsible for acquiring the public challenge package once. A1–A4 must read the canonical copies above and must not download duplicate datasets or put another copy in an experiment directory. Experiments may store derived split indices, predictions, residuals, and metrics, with a recorded source dataset path and SHA-256. Do not overwrite source data. The exam set is a hidden validator set; do not claim local exam evaluation unless official exam labels are explicitly provided.

Before any run, A0 verifies files against `facts.json` hashes and records the exact source revision and data paths in the experiment README. If the shared cache is incomplete, A0 fetches only missing files into `data/challenge/` and tells all roles to use those canonical paths.

### Data handoffs

- A0 gives A1 the shared SPEC, `facts.json`, baseline metrics, and first A4 report for the one-time initial paper review.
- A1 cites the exact shared research/data files used and sends one initial implementation brief to A0 for routing to A2.
- A2 reads the canonical training data and starter contract; only experiment-specific code and outputs go under the unique experiment directory.
- A3 reads canonical train/practice arrays, records split indices/seeds and prediction/residual files under the experiment directory, and reports measured metrics and official check output to A0.
- A4 reads the same canonical arrays plus A3's experiment predictions/residuals. For calibration cycles, A4 sends A1 its residual evidence and may discuss strategy directly; A1 sends the final coefficient decision to A2 and copies A0. A4 does not copy or mutate source arrays.

# 3. AGENT COMMUNICATION

Agents must exchange information through structured reports.
#### A1 → A0
One-time initial paper review, reusable evidence, and one initial research implementation brief.
#### A0 → A2 (initial research task)
Approved initial implementation brief from A1.
#### A2 → A0 → A3
Implementation report and experiment path, routed by A0.
#### A3 → A0 → A4
Training results, predictions, residuals, metrics, and configuration, routed by A0.
#### A4 → A1 → A2 (calibration tasks)
A4 sends residual evidence and may discuss strategy directly with A1. A1 decides the coefficient and adjustment, then sends A2 the implementation brief; A0 receives a copy. No additional paper study is required.
#### A4 → A0 (other tasks)
Data analysis report and evidence for orchestration.
#### A0 → HUMAN
Specialist summaries, final status, and stopping reason.
#### HUMAN → A0
Give instructions to A0.

# 4. OPTIMIZATION WORKFLOW

Follow this initial sequence once:
INITIAL EXPERIMENT  
↓  
A3: Evaluate baseline model  
↓  
A4: Analyze dataset and errors  
↓  
A1: Perform the one-time initial paper review and record reusable findings  
↓  
A0: Review and route the initial brief to A2  
↓  
A2: Implement the brief  
↓  
A3: Train modified model and calculate MNMAE, NMAE  
↓  
A4: Analyze residuals

For routine simple parameter-calibration cycles, repeat:
A4: Analyze A3 residuals and send evidence to A1  
↓  
A1: Discuss strategy with A4 as needed and decide the coefficient adjustment  
↓  
A2: Implement A1's calibration decision in a unique experiment  
↓  
A3: Evaluate against the current best and report to A0  
↓  
A4: Review the new residuals
# 5. OPTIMIZATION RULES

1. Maintain an experiment history.
2. Record MNMAE, NMAE for every iteration.
3. Compare each iteration against the best previous result.
4. Prefer solutions supported by experimental evidence.
5. Change only necessary code.
6. Keep training and evaluation procedures consistent.
7. Prevent data leakage between training and evaluation.
8. Preserve reproducibility through recorded configurations and random seeds.
9. Do not claim improvement unless supported by measured MNMAE, NMAE.
10. Report unresolved problems honestly.

# 6. STOPPING CONDITIONS

The optimization process terminates when any of the following occurs:
- 20 completed optimization cycles.
- The selected objective fails to improve beyond the tolerance in `problem.md` for 4 consecutive valid iterations.
- Human explicitly requests termination.
- A critical technical problem prevents reliable evaluation.

Improvement is determined only using the named objective and tolerance in `problem.md`, compared against the best previous valid result. Do not silently switch metrics. A failed or incomparable evaluation does not count as an iteration without improvement.

# 7. FINAL REPORT

At termination, provide:
1. Initial, best, and final selected practice-set MNMAE, with its definition and direction.
2. Per-output baseline, best, and final MAE/NMAE for all 16 outputs, plus weighted MNMAE.
3. Official Carbon preflight results and physics checks.
4. Total optimization iterations.
5. Best-performing modification.
6. Summary of research findings.
7. Summary of data analysis findings.
8. Modified files.
9. Remaining limitations.
10. Reason for termination.

# 8. MAIN OBJECTIVE

The primary objective is to minimize the output-weighted MNMAE on the public practice set as defined in `problem.md`. Official Carbon preflight and physics checks remain mandatory gates. Never describe practice-set performance as a hidden-exam score.
A4 identifies problems.
A1 discovers solutions.
A2 implements solutions.
A3 evaluates improvements.
All agents collaborate toward one goal:

CONTINUOUSLY IMPROVE MODEL PREDICTION ACCURACY THROUGH DATA-DRIVEN EXPERIMENTATION.
