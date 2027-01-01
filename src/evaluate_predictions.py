"""Report transparent local MAE/NMAE diagnostics for saved challenge predictions.

This is not Carbon's official exam scorer. Use the Carbon preflight/grade CLI
for contract, physics-law, and official score verification.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "challenge" / "two-phase-microchannel-boiling-coldplate-1.0"


def evaluate(predictions: np.ndarray, targets: np.ndarray, facts: dict) -> dict:
    pred = np.asarray(predictions, dtype=np.float64)
    truth = np.asarray(targets, dtype=np.float64)
    if pred.shape != truth.shape or pred.ndim != 2 or pred.shape[1] != 16:
        raise ValueError(f"predictions and targets must have matching shape (N, 16); got {pred.shape} and {truth.shape}")
    if not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError("predictions and targets must contain only finite values")

    names = facts["outputs"]["names"]
    scales_by_name = facts["error_scale"]["scales"]
    scales = np.asarray([scales_by_name[name]["value"] for name in names], dtype=np.float64)
    # Output weights are part of the exam contract; they are not the same as
    # the public-data error scales recorded in facts.json.
    exam = json.loads((DATA / "exam_v3.json").read_text(encoding="utf-8"))
    weights = np.asarray(exam["output_weights"], dtype=np.float64)
    if np.any(scales <= 0) or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("facts.json contains invalid error scales or output weights")

    mae = np.mean(np.abs(pred - truth), axis=0)
    nmae = mae / scales
    return {
        "rows": int(len(truth)),
        "definition": "NMAE_j = mean_i(abs(pred_ij - target_ij)) / facts.json error_scale.scales[output_j].value",
        "mae_by_output": {name: float(value) for name, value in zip(names, mae)},
        "nmae_by_output": {name: float(value) for name, value in zip(names, nmae)},
        "mnmae_unweighted": float(np.mean(nmae)),
        "mnmae_output_weighted": float(np.average(nmae, weights=weights)),
        "note": "Local diagnostics only; official Carbon scoring and physics checks require the Carbon-JAX v3.2 CLI.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="NPZ containing a predictions array of shape (N, 16)")
    parser.add_argument("--dataset", choices=("train", "practice"), required=True)
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()

    with np.load(args.predictions, allow_pickle=False) as archive:
        if "predictions" not in archive:
            parser.error("prediction NPZ must contain an array named 'predictions'")
        predictions = archive["predictions"]
    dataset_path = DATA / f"{args.dataset}.npz"
    with np.load(dataset_path, allow_pickle=False) as archive:
        target_key = "targets" if "targets" in archive else "references"
        if target_key not in archive:
            parser.error(f"{dataset_path.name} contains neither 'targets' nor 'references'")
        targets = archive[target_key]
    facts = json.loads((DATA / "facts.json").read_text(encoding="utf-8"))
    report = evaluate(predictions, targets, facts)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
