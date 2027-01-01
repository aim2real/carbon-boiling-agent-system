<!-- Purpose: constrain A2 to an auditable, isolated implementation. Example: add one pressure-loss term in experiments/exp_002/ without changing the baseline. -->
---
name: implementation
description: Use when A2 implements a single experiment requested by A1, keeping the baseline intact and recording code provenance.
---

# Implementation
1. Read the A1 brief routed by A0, applicable `AGENTS.md`, current baseline, and target source.
2. Create a new experiment directory; do not overwrite the baseline.
3. Implement only the requested hypothesis and preserve smoothness, bounds, and contract requirements.
4. Add a README that records the physics change, code change, and how A3 should evaluate it.
5. Report the experiment path, changed files, and any unresolved assumptions to A0.
6. Maintain code style: clean and maintainable such as baseline.
