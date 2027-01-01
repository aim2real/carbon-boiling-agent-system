<!-- Purpose: make A3's training and evaluation comparable across experiment cycles. Example: train seeds 0–2 and report mean pressure MAE plus per-seed values. -->
---
name: training-and-test
description: Use when A3 trains an experiment candidate, measures MAE/NMAE, or checks physics and contract requirements.
---

# Training and test

1. Verify the candidate path, baseline name, dataset, split policy, and seed list.
2. Train the candidate and baseline on paired splits when a comparison is requested.
3. Report MAE and NMAE definitions, per-seed results, and mean results.
4. Run the required official preflight/physics checks; record the exact pass or failure code. If the Carbon-JAX runtime is unavailable, report evaluation as blocked and do not substitute local diagnostics for official results.
5. Save machine-readable metrics and a brief README update in the experiment directory.
6. Send the results and per-row held-out residuals to A0. Do not communicate directly with the user.
