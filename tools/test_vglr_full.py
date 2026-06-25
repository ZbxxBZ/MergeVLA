"""
Evaluate a trained full VGLR router head on a saved MergeVLA router table.

This is an offline test script. It does not call LIBERO, does not load the VLA
checkpoint, and does not modify the official MergeVLA rollout path. The input
`.pt` must contain the same kind of hidden features used by training.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_vglr_full import (
    VGLRFullHead,
    compute_metrics,
    load_router_table,
    normalize_logits,
    resolve_device,
    vglr_probs,
    write_predictions,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Test full VGLR on a MergeVLA router_eval .pt table.")
    parser.add_argument("--input_pt", required=True, help="router_eval_*.pt with hidden features")
    parser.add_argument("--model_pt", required=True, help="vglr_full_*.pt produced by train_vglr_full.py")
    parser.add_argument("--output_dir", default="./vglr_full_eval")
    parser.add_argument("--hidden_key", default="auto", help="Override hidden key, or keep 'auto' to use checkpoint")
    parser.add_argument(
        "--hidden_pooling",
        default="auto",
        choices=("auto", "mean", "last_layer_mean", "first_layer_mean", "last_token", "flatten"),
        help="Override hidden pooling, or keep 'auto' to use checkpoint",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--eval_samples", type=int, default=256)
    parser.add_argument("--high_conf_threshold", type=float, default=0.8)
    parser.add_argument("--ece_bins", type=int, default=10)
    return parser


def load_checkpoint(path: str | Path, device: torch.device) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    required = ("state_dict", "expert_names", "model_config", "normalization")
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise KeyError(f"Missing keys in {path}: {missing}")
    return checkpoint


def select_data_config(args: argparse.Namespace, checkpoint: dict[str, Any]) -> tuple[str, str]:
    saved_data_config = checkpoint.get("data_config", {})
    hidden_key = args.hidden_key
    if hidden_key == "auto":
        hidden_key = saved_data_config.get("hidden_key", "auto")

    hidden_pooling = args.hidden_pooling
    if hidden_pooling == "auto":
        hidden_pooling = saved_data_config.get("hidden_pooling", "last_layer_mean")

    return hidden_key, hidden_pooling


@torch.no_grad()
def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    device = resolve_device(args.device)
    checkpoint = load_checkpoint(args.model_pt, device)
    hidden_key, hidden_pooling = select_data_config(args, checkpoint)
    table = load_router_table(args.input_pt, hidden_key, hidden_pooling)

    if list(checkpoint["expert_names"]) != table.expert_names:
        raise ValueError(
            "Expert names in model checkpoint do not match input table. "
            f"checkpoint={checkpoint['expert_names']}, input={table.expert_names}"
        )

    model = VGLRFullHead(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    logits = table.logits.to(device)
    labels = table.labels.to(device)
    normalized_logits = normalize_logits(table.logits).to(device)

    # Hidden normalization must reuse training-set statistics saved in the model checkpoint.
    hidden_mean = checkpoint["normalization"]["hidden_mean"].to(device)
    hidden_std = checkpoint["normalization"]["hidden_std"].to(device).clamp_min(1e-6)
    normalized_hidden = ((table.hidden_features.to(device) - hidden_mean) / hidden_std).float()

    base_probs = F.softmax(logits, dim=-1)
    corrected_probs, params = vglr_probs(
        logits,
        normalized_logits,
        normalized_hidden,
        model,
        args.eval_samples,
    )

    metrics = {
        "baseline": compute_metrics(
            base_probs,
            labels,
            table.expert_names,
            args.high_conf_threshold,
            args.ece_bins,
        ),
        "vglr_full": compute_metrics(
            corrected_probs,
            labels,
            table.expert_names,
            args.high_conf_threshold,
            args.ece_bins,
        ),
        "mean_abs_delta": float(params["delta_mu"].abs().mean().item()),
    }
    if model.covariance == "diag":
        metrics["mean_sigma"] = float(params["log_sigma"].exp().mean().item())
    else:
        metrics["mean_cholesky_diag"] = float(params["cholesky"].diagonal(dim1=-2, dim2=-1).mean().item())

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    metrics_path = output_dir / f"vglr_full_eval_{timestamp}_metrics.json"
    pred_path = output_dir / f"vglr_full_eval_{timestamp}_predictions.csv"

    # Use all-false masks so the CSV split column is "eval" for every row.
    empty_mask = torch.zeros_like(table.labels, dtype=torch.bool)
    write_predictions(
        pred_path,
        table.logits,
        normalized_logits.cpu(),
        normalized_hidden.cpu(),
        table.labels,
        model.cpu(),
        table.expert_names,
        table.descriptions,
        table.task_suite_names,
        table.state_indices,
        empty_mask,
        empty_mask,
        args.eval_samples,
    )

    results = {
        "input_pt": str(args.input_pt),
        "model_pt": str(args.model_pt),
        "expert_names": table.expert_names,
        "hidden": {
            "key": table.hidden_key,
            "pooling": hidden_pooling,
            "raw_shape": table.raw_hidden_shape,
            "feature_dim": int(table.hidden_features.shape[1]),
        },
        "metrics": metrics,
        "outputs": {
            "metrics": str(metrics_path),
            "predictions": str(pred_path),
        },
    }
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def main() -> None:
    args = build_parser().parse_args()
    results = evaluate(args)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
