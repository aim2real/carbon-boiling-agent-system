<!-- Purpose: guide A4's dataset inspection and residual diagnosis. Example: compare the top 10 absolute pressure residuals with the remaining held-out rows across all available inputs. -->
---
name: residual-diagnostics
description: Use when A4 inspects trained experiment results and dataset rows to identify likely omitted or misused factors behind large errors.
---

# Residual diagnostics

1. Confirm dataset source, row grain, output, split, and residual sign convention.
2. Rank large absolute errors and compare their inputs with the other held-out rows.
3. Check interactions and relevant physical state outputs, not only univariate correlations.
4. Separate verified dataset patterns from physical explanations and unresolved causes.
5. Use the Data plugin when its analysis tools are available; otherwise document the local analysis route and source files.
6. Send evidence and a suggested next diagnostic to A0 for forwarding to A1.
