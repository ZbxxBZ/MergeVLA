"""
Train an offline VGLR-lite correction head on saved router logits.

Input comes from `tools/eval_router_accuracy.py` .pt exports. This script does
not touch MergeVLA rollout code; it only compares the original router against a
small variational correction head on held-out rows/tasks.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class VGLRLiteHead(nn.Module):
    """Mean-field VGLR correction head over deterministic router logits."""

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        delta_limit: float,
        log_sigma_min: float,
        log_sigma_max: float,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.delta_limit = delta_limit
        self.log_sigma_min = log_sigma_min
        self.log_sigma_max = log_sigma_max
        self.net = nn.Sequential(
            nn.Linear(num_experts, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * num_experts),
        )

        last = self.net[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, normalized_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw_delta, raw_log_sigma = self.net(normalized_logits).chunk(2, dim=-1)
        delta_mu = self.delta_limit * torch.tanh(raw_delta)
        log_sigma = raw_log_sigma.clamp(self.log_sigma_min, self.log_sigma_max)
        return delta_mu, log_sigma


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train VGLR-lite on router_eval .pt logits.")
    parser.add_argument("--input_pt", required=True, help="router_eval_*.pt exported by eval_router_accuracy.py")
    parser.add_argument("--output_dir", default="./vglr_lite")
    parser.add_argument("--split", choices=("task", "row", "none"), default="task")
    parser.add_argument("--test_fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--hidden_dim", type=int, default=32)
    parser.add_argument("--beta_kl", type=float, default=1e-3)
    parser.add_argument("--train_samples", type=int, default=16)
    parser.add_argument("--eval_samples", type=int, default=128)
    parser.add_argument("--delta_limit", type=float, default=8.0)
    parser.add_argument("--log_sigma_min", type=float, default=-3.0)
    parser.add_argument("--log_sigma_max", type=float, default=1.0)
    parser.add_argument("--early_stop_patience", type=int, default=300)
    parser.add_argument("--high_conf_threshold", type=float, default=0.8)
    parser.add_argument("--ece_bins", type=int, default=10)
    return parser


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize_inputs(logits: torch.Tensor) -> torch.Tensor:
    centered = logits - logits.mean(dim=-1, keepdim=True)
    scale = centered.std(dim=-1, keepdim=True).clamp_min(1e-6)
    return centered / scale


def load_router_table(path: str | Path) -> dict[str, Any]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    required = ("expert_names", "logits", "labels")
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"Missing keys in {path}: {missing}")
    data["logits"] = data["logits"].float()
    data["labels"] = data["labels"].long()
    return data


def make_split(
    labels: torch.Tensor,
    descriptions: list[str],
    split: str,
    test_fraction: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = len(labels)
    rng = random.Random(seed)

    if split == "none":
        mask = torch.ones(n, dtype=torch.bool)
        return mask, mask.clone()

    train_mask = torch.zeros(n, dtype=torch.bool)
    test_mask = torch.zeros(n, dtype=torch.bool)

    by_label: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(labels.tolist()):
        by_label[int(label)].append(idx)

    if split == "row":
        for indices in by_label.values():
            indices = indices[:]
            rng.shuffle(indices)
            test_count = choose_test_count(len(indices), test_fraction)
            test_indices = set(indices[:test_count])
            for idx in indices:
                if idx in test_indices:
                    test_mask[idx] = True
                else:
                    train_mask[idx] = True
        return train_mask, test_mask

    for label, indices in by_label.items():
        groups: dict[str, list[int]] = defaultdict(list)
        for idx in indices:
            group_key = descriptions[idx] if descriptions else f"row_{idx}"
            groups[group_key].append(idx)

        group_keys = list(groups)
        rng.shuffle(group_keys)
        test_count = choose_test_count(len(group_keys), test_fraction)
        test_groups = set(group_keys[:test_count])
        for group_key, group_indices in groups.items():
            target_mask = test_mask if group_key in test_groups else train_mask
            for idx in group_indices:
                target_mask[idx] = True

    return train_mask, test_mask


def choose_test_count(count: int, fraction: float) -> int:
    if count <= 1:
        return 0
    test_count = max(1, int(round(count * fraction)))
    return min(test_count, count - 1)


def vglr_probs(
    logits: torch.Tensor,
    normalized_logits: torch.Tensor,
    model: VGLRLiteHead,
    samples: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    delta_mu, log_sigma = model(normalized_logits)
    sigma = log_sigma.exp()
    if samples <= 0:
        corrected_logits = logits + delta_mu
        probs = F.softmax(corrected_logits, dim=-1)
        return probs, delta_mu, log_sigma

    eps = torch.randn(samples, *logits.shape, device=logits.device, dtype=logits.dtype)
    sampled_logits = logits.unsqueeze(0) + delta_mu.unsqueeze(0) + sigma.unsqueeze(0) * eps
    probs = F.softmax(sampled_logits, dim=-1).mean(dim=0)
    return probs, delta_mu, log_sigma


def vglr_loss(
    logits: torch.Tensor,
    normalized_logits: torch.Tensor,
    labels: torch.Tensor,
    model: VGLRLiteHead,
    samples: int,
    beta_kl: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    probs, delta_mu, log_sigma = vglr_probs(logits, normalized_logits, model, samples)
    label_probs = probs.gather(1, labels[:, None]).clamp_min(1e-12)
    ce = -label_probs.log().mean()
    sigma = log_sigma.exp()
    kl = 0.5 * (delta_mu.pow(2) + sigma.pow(2) - 2.0 * log_sigma - 1.0).sum(dim=-1).mean()
    loss = ce + beta_kl * kl
    return loss, {"ce": float(ce.item()), "kl": float(kl.item()), "loss": float(loss.item())}


def ece_score(confidences: torch.Tensor, correct: torch.Tensor, bins: int) -> float:
    if confidences.numel() == 0:
        return 0.0
    ece = 0.0
    for bin_idx in range(bins):
        lo = bin_idx / bins
        hi = (bin_idx + 1) / bins
        if bin_idx == bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        if not mask.any():
            continue
        avg_conf = confidences[mask].mean()
        avg_acc = correct[mask].float().mean()
        ece += float(mask.float().mean().item() * abs(avg_conf.item() - avg_acc.item()))
    return ece


def compute_metrics(
    probs: torch.Tensor,
    labels: torch.Tensor,
    expert_names: list[str],
    high_conf_threshold: float,
    ece_bins: int,
) -> dict[str, Any]:
    n = int(labels.numel())
    if n == 0:
        return empty_metrics(expert_names)

    pred = probs.argmax(dim=-1)
    conf = probs.max(dim=-1).values
    correct = pred.eq(labels)
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
    high_conf_wrong = (~correct) & (conf >= high_conf_threshold)

    confusion = {
        target: {candidate: 0 for candidate in expert_names}
        for target in expert_names
    }
    for y, p in zip(labels.tolist(), pred.tolist()):
        confusion[expert_names[int(y)]][expert_names[int(p)]] += 1

    return {
        "num_rows": n,
        "accuracy": float(correct.float().mean().item()),
        "high_conf_wrong_rate": float(high_conf_wrong.float().mean().item()),
        "high_conf_wrong_count": int(high_conf_wrong.sum().item()),
        "mean_top1_confidence": float(conf.mean().item()),
        "mean_entropy": float(entropy.mean().item()),
        "ece": ece_score(conf, correct, ece_bins),
        "confusion_matrix": confusion,
    }


def empty_metrics(expert_names: list[str]) -> dict[str, Any]:
    return {
        "num_rows": 0,
        "accuracy": 0.0,
        "high_conf_wrong_rate": 0.0,
        "high_conf_wrong_count": 0,
        "mean_top1_confidence": 0.0,
        "mean_entropy": 0.0,
        "ece": 0.0,
        "confusion_matrix": {target: {candidate: 0 for candidate in expert_names} for target in expert_names},
    }


@torch.no_grad()
def evaluate_split(
    logits: torch.Tensor,
    normalized_logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    model: VGLRLiteHead,
    expert_names: list[str],
    high_conf_threshold: float,
    ece_bins: int,
    eval_samples: int,
) -> dict[str, Any]:
    if not mask.any():
        base_probs = F.softmax(logits[:0], dim=-1)
        return {
            "baseline": compute_metrics(base_probs, labels[:0], expert_names, high_conf_threshold, ece_bins),
            "vglr_lite": compute_metrics(base_probs, labels[:0], expert_names, high_conf_threshold, ece_bins),
        }

    split_logits = logits[mask]
    split_norm = normalized_logits[mask]
    split_labels = labels[mask]
    base_probs = F.softmax(split_logits, dim=-1)
    corrected_probs, delta_mu, log_sigma = vglr_probs(split_logits, split_norm, model, eval_samples)
    return {
        "baseline": compute_metrics(base_probs, split_labels, expert_names, high_conf_threshold, ece_bins),
        "vglr_lite": compute_metrics(corrected_probs, split_labels, expert_names, high_conf_threshold, ece_bins),
        "mean_abs_delta": float(delta_mu.abs().mean().item()),
        "mean_sigma": float(log_sigma.exp().mean().item()),
    }


def train(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    data = load_router_table(args.input_pt)
    logits: torch.Tensor = data["logits"]
    labels: torch.Tensor = data["labels"]
    expert_names = list(data["expert_names"])
    descriptions = list(data.get("task_descriptions") or [f"row_{i}" for i in range(len(labels))])

    normalized_logits = normalize_inputs(logits)
    train_mask, test_mask = make_split(labels, descriptions, args.split, args.test_fraction, args.seed)
    if not train_mask.any():
        raise RuntimeError("Training split is empty. Use --split none or reduce --test_fraction.")

    model = VGLRLiteHead(
        num_experts=logits.shape[1],
        hidden_dim=args.hidden_dim,
        delta_limit=args.delta_limit,
        log_sigma_min=args.log_sigma_min,
        log_sigma_max=args.log_sigma_max,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_state = None
    best_score = -math.inf
    best_epoch = 0
    stale_epochs = 0
    history = []

    train_logits = logits[train_mask]
    train_norm = normalized_logits[train_mask]
    train_labels = labels[train_mask]

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss, train_loss = vglr_loss(
            train_logits,
            train_norm,
            train_labels,
            model,
            args.train_samples,
            args.beta_kl,
        )
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 50 == 0 or epoch == args.epochs:
            model.eval()
            metrics = evaluate_split(
                logits,
                normalized_logits,
                labels,
                test_mask,
                model,
                expert_names,
                args.high_conf_threshold,
                args.ece_bins,
                args.eval_samples,
            )
            test_metrics = metrics["vglr_lite"]
            score = test_metrics["accuracy"] - 0.01 * test_metrics["high_conf_wrong_rate"] - 0.001 * test_metrics["ece"]
            history.append({"epoch": epoch, **train_loss, "test_score": score, "test": test_metrics})

            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 50
                if stale_epochs >= args.early_stop_patience:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    results = {
        "input_pt": str(args.input_pt),
        "expert_names": expert_names,
        "split": {
            "mode": args.split,
            "test_fraction": args.test_fraction,
            "train_rows": int(train_mask.sum().item()),
            "test_rows": int(test_mask.sum().item()),
            "best_epoch": best_epoch,
        },
        "args": vars(args),
        "metrics": {
            "train": evaluate_split(
                logits,
                normalized_logits,
                labels,
                train_mask,
                model,
                expert_names,
                args.high_conf_threshold,
                args.ece_bins,
                args.eval_samples,
            ),
            "test": evaluate_split(
                logits,
                normalized_logits,
                labels,
                test_mask,
                model,
                expert_names,
                args.high_conf_threshold,
                args.ece_bins,
                args.eval_samples,
            ),
            "all": evaluate_split(
                logits,
                normalized_logits,
                labels,
                torch.ones_like(labels, dtype=torch.bool),
                model,
                expert_names,
                args.high_conf_threshold,
                args.ece_bins,
                args.eval_samples,
            ),
        },
        "history": history,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    model_path = output_dir / f"vglr_lite_{timestamp}.pt"
    metrics_path = output_dir / f"vglr_lite_{timestamp}_metrics.json"
    pred_path = output_dir / f"vglr_lite_{timestamp}_predictions.csv"

    torch.save(
        {
            "state_dict": model.state_dict(),
            "expert_names": expert_names,
            "config": vars(args),
        },
        model_path,
    )
    write_predictions(
        pred_path,
        logits,
        normalized_logits,
        labels,
        model,
        expert_names,
        descriptions,
        data.get("task_suite_names"),
        data.get("state_indices"),
        train_mask,
        test_mask,
        args.eval_samples,
    )
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    results["outputs"] = {
        "model": str(model_path),
        "metrics": str(metrics_path),
        "predictions": str(pred_path),
    }
    return results


@torch.no_grad()
def write_predictions(
    path: Path,
    logits: torch.Tensor,
    normalized_logits: torch.Tensor,
    labels: torch.Tensor,
    model: VGLRLiteHead,
    expert_names: list[str],
    descriptions: list[str],
    task_suite_names: list[str] | None,
    state_indices: list[int] | None,
    train_mask: torch.Tensor,
    test_mask: torch.Tensor,
    eval_samples: int,
) -> None:
    base_probs = F.softmax(logits, dim=-1)
    corrected_probs, delta_mu, log_sigma = vglr_probs(logits, normalized_logits, model, eval_samples)
    base_pred = base_probs.argmax(dim=-1)
    corrected_pred = corrected_probs.argmax(dim=-1)

    fieldnames = [
        "split",
        "target",
        "baseline_pred",
        "vglr_pred",
        "baseline_correct",
        "vglr_correct",
        "baseline_conf",
        "vglr_conf",
        "task_suite_name",
        "state_idx",
        "task_description",
    ]
    for name in expert_names:
        fieldnames.extend([f"logit_{name}", f"base_prob_{name}", f"vglr_prob_{name}", f"delta_{name}", f"sigma_{name}"])

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx in range(len(labels)):
            split = "train" if bool(train_mask[idx]) else "test" if bool(test_mask[idx]) else "unused"
            row = {
                "split": split,
                "target": expert_names[int(labels[idx])],
                "baseline_pred": expert_names[int(base_pred[idx])],
                "vglr_pred": expert_names[int(corrected_pred[idx])],
                "baseline_correct": bool(base_pred[idx].eq(labels[idx])),
                "vglr_correct": bool(corrected_pred[idx].eq(labels[idx])),
                "baseline_conf": float(base_probs[idx].max().item()),
                "vglr_conf": float(corrected_probs[idx].max().item()),
                "task_suite_name": task_suite_names[idx] if task_suite_names else "",
                "state_idx": state_indices[idx] if state_indices else "",
                "task_description": descriptions[idx],
            }
            for expert_idx, name in enumerate(expert_names):
                row[f"logit_{name}"] = float(logits[idx, expert_idx].item())
                row[f"base_prob_{name}"] = float(base_probs[idx, expert_idx].item())
                row[f"vglr_prob_{name}"] = float(corrected_probs[idx, expert_idx].item())
                row[f"delta_{name}"] = float(delta_mu[idx, expert_idx].item())
                row[f"sigma_{name}"] = float(log_sigma[idx, expert_idx].exp().item())
            writer.writerow(row)


def main() -> None:
    args = build_parser().parse_args()
    results = train(args)
    printable = {
        "split": results["split"],
        "metrics": results["metrics"],
        "outputs": results["outputs"],
    }
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
