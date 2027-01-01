<!-- Purpose: guide A0 through a complete, bounded experiment cycle. Example: route a completed A3 evaluation to A4 for residual diagnosis before asking A1 for a follow-up idea. -->
---
name: orchestrator-routing
description: Use when A0 receives a modeling task and must coordinate research, implementation, training, and residual analysis through A1–A4.
---

# Orchestrator routing

1. Read the user request and `problem.md`; identify the baseline, official score direction, predeclared tolerance, physics checks, and cycle limit. Do not start an optimization cycle while the official metric direction or tolerance is unset.
2. Ask A1 for one testable hypothesis and implementation brief; A1 reports only to A0.
3. A0 routes the approved brief to A2, then routes A2's experiment path to A3.
4. A3 reports results and held-out residuals to A0; A0 routes them to A4.
5. A4 reports its diagnosis to A0; A0 forwards it to A1 and decides whether another cycle is warranted.
6. Update `experiments/iteration_state.toml`. Apply the single rule in `AGENTS.md` Section 6: stop after 10 completed cycles or four consecutive valid iterations without improvement beyond the tolerance in `problem.md`.
7. Give the user a concise, evidence-backed status and result.

All specialist communication is internal to A0. A0 is the user-facing agent.
