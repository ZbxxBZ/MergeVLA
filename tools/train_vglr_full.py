"""
Train an offline hidden-state VGLR router head for MergeVLA.

This script follows the same offline boundary as `train_vglr_lite.py`: it reads
router tables exported as `.pt` files, trains a small correction head, and never
changes the official LIBERO rollout/eval path.

Expected `.pt` keys:
  - expert_names: list[str]
  - logits: FloatTensor [num_rows, num_experts]
  - labels: LongTensor [num_rows]
  - hidden_features or hidden_states or multi_layer_hidden_states:
      Tensor whose first dimension is num_rows. High-rank hidden states are
      pooled into one feature vector per row before training.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


HIDDEN_KEY_CANDIDATES = (
    "hidden_features",
    "hidden_states",
    "multi_layer_hidden_states",
    "action_hidden_states",
    "pooled_hidden_states",
)


@dataclass
class RouterFullTable:
    logits: torch.Tensor
    labels: torch.Tensor
    hidden_features: torch.Tensor
    expert_names: list[str]
    descriptions: list[str]
    task_suite_names: list[str] | None
    state_indices: list[int] | None
    hidden_key: str
    raw_hidden_shape: list[int]


class VGLRFullHead(nn.Module):
    """VGLR correction head conditioned on router logits and hidden features."""

    def __init__(
        self,
        num_experts: int,
        hidden_input_dim: int,
        hidden_dim: int,
        fusion_dim: int,
        covariance: str,
        delta_limit: float,
        log_sigma_min: float,
        log_sigma_max: float,
        chol_offdiag_limit: float,
    ) -> None:
        super().__init__()
        if covariance not in {"diag", "full"}:
            raise ValueError(f"Unsupported covariance mode: {covariance}")

        self.num_experts = num_experts
        self.hidden_input_dim = hidden_input_dim
        self.covariance = covariance
        self.delta_limit = delta_limit
        self.log_sigma_min = log_sigma_min
        self.log_sigma_max = log_sigma_max
        self.chol_offdiag_limit = chol_offdiag_limit

        self.logit_encoder = nn.Sequential(
            nn.Linear(num_experts, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.hidden_encoder = nn.Sequential(
            nn.Linear(hidden_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

        cov_params = num_experts if covariance == "diag" else num_experts * (num_experts + 1) // 2
        self.fusion = nn.Sequential(
            nn.Linear(2 * hidden_dim, fusion_dim),
            nn.GELU(),
            nn.Linear(fusion_dim, fusion_dim),
            nn.GELU(),
            nn.Linear(fusion_dim, num_experts + cov_params),
        )

        # Start from the deterministic router: Delta_mu=0 and covariance near I.
        last = self.fusion[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, normalized_logits: torch.Tensor, normalized_hidden: torch.Tensor) -> dict[str, torch.Tensor]:
        logit_feat = self.logit_encoder(normalized_logits)
        hidden_feat = self.hidden_encoder(normalized_hidden)
        raw = self.fusion(torch.cat([logit_feat, hidden_feat], dim=-1))

        raw_delta = raw[:, : self.num_experts]
        raw_cov = raw[:, self.num_experts :]
        delta_mu = self.delta_limit * torch.tanh(raw_delta)

        if self.covariance == "diag":
            log_sigma = raw_cov.clamp(self.log_sigma_min, self.log_sigma_max)
            return {"delta_mu": delta_mu, "log_sigma": log_sigma}

        cholesky = build_cholesky(
            raw_cov,
            self.num_experts,
            self.log_sigma_min,
            self.log_sigma_max,
            self.chol_offdiag_limit,
        )
        return {"delta_mu": delta_mu, "cholesky": cholesky}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train full VGLR on MergeVLA router logits plus hidden features.")
    parser.add_argument("--input_pt", required=True, help="router_eval_*.pt with hidden features")
    parser.add_argument("--output_dir", default="./vglr_full")
    parser.add_argument("--hidden_key", default="auto", help="Hidden tensor key in input .pt, or 'auto'")
    parser.add_argument(
        "--hidden_pooling",
        choices=("mean", "last_layer_mean", "first_layer_mean", "last_token", "flatten"),
        default="last_layer_mean",
        help="How to reduce high-rank hidden states to one vector per row.",
    )
    parser.add_argument("--split", choices=("task", "row", "none"), default="task")
    parser.add_argument("--test_fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--eval_interval", type=int, default=50)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--fusion_dim", type=int, default=128)
    parser.add_argument("--covariance", choices=("diag", "full"), default="diag")
    parser.add_argument("--beta_kl", type=float, default=1e-3)
    parser.add_argument("--train_samples", type=int, default=16)
    parser.add_argument("--eval_samples", type=int, default=128)
    parser.add_argument("--delta_limit", type=float, default=8.0)
    parser.add_argument("--log_sigma_min", type=float, default=-3.0)
    parser.add_argument("--log_sigma_max", type=float, default=1.0)
    parser.add_argument("--chol_offdiag_limit", type=float, default=2.0)
    parser.add_argument("--early_stop_patience", type=int, default=300)
    parser.add_argument("--high_conf_threshold", type=float, default=0.8)
    parser.add_argument("--ece_bins", type=int, default=10)
    return parser


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def normalize_logits(logits: torch.Tensor) -> torch.Tensor:
    # Row-wise normalization keeps the correction head focused on expert ordering.
    centered = logits - logits.mean(dim=-1, keepdim=True)
    scale = centered.std(dim=-1, keepdim=True).clamp_min(1e-6)
    return centered / scale


def find_hidden_key(data: dict[str, Any], requested_key: str) -> str:
    if requested_key != "auto":
        if requested_key not in data:
            raise KeyError(f"Missing requested hidden key '{requested_key}' in input .pt")
        return requested_key

    for key in HIDDEN_KEY_CANDIDATES:
        if key in data:
            return key

    raise KeyError(
        "Input .pt does not contain hidden features. Add one of these keys when exporting router data: "
        f"{list(HIDDEN_KEY_CANDIDATES)}. The current logits-only router_eval .pt is enough for VGLR-lite, "
        "but full VGLR needs hidden states from the VLA forward pass."
    )


def pool_hidden_features(hidden: torch.Tensor, pooling: str) -> torch.Tensor:
    """Convert hidden tensors such as [N, layers, tokens, dim] to [N, dim]."""
    hidden = hidden.float()

    if hidden.dim() == 2:
        return hidden

    if pooling == "flatten":
        return hidden.flatten(start_dim=1)

    if hidden.dim() == 3:
        if pooling in {"mean", "last_layer_mean", "first_layer_mean"}:
            return hidden.mean(dim=1)
        if pooling == "last_token":
            return hidden[:, -1, :]

    if hidden.dim() == 4:
        if pooling == "mean":
            return hidden.mean(dim=(1, 2))
        if pooling == "last_layer_mean":
            return hidden[:, -1, :, :].mean(dim=1)
        if pooling == "first_layer_mean":
            return hidden[:, 0, :, :].mean(dim=1)
        if pooling == "last_token":
            return hidden[:, -1, -1, :]

    # Generic fallback: keep the embedding dimension and average every other axis.
    reduce_dims = tuple(range(1, hidden.dim() - 1))
    return hidden.mean(dim=reduce_dims)


def load_router_table(path: str | Path, hidden_key: str, hidden_pooling: str) -> RouterFullTable:
    data = torch.load(path, map_location="cpu", weights_only=False)
    required = ("expert_names", "logits", "labels")
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"Missing keys in {path}: {missing}")

    key = find_hidden_key(data, hidden_key)
    raw_hidden = torch.as_tensor(data[key])
    raw_shape = list(raw_hidden.shape)
    hidden_features = pool_hidden_features(raw_hidden, hidden_pooling)

    logits = torch.as_tensor(data["logits"]).float()
    labels = torch.as_tensor(data["labels"]).long()
    if hidden_features.shape[0] != logits.shape[0]:
        raise ValueError(
            f"Hidden features first dimension ({hidden_features.shape[0]}) does not match logits rows ({logits.shape[0]})."
        )

    return RouterFullTable(
        logits=logits,
        labels=labels,
        hidden_features=hidden_features.contiguous(),
        expert_names=list(data["expert_names"]),
        descriptions=list(data.get("task_descriptions") or [f"row_{i}" for i in range(len(labels))]),
        task_suite_names=data.get("task_suite_names"),
        state_indices=data.get("state_indices"),
        hidden_key=key,
        raw_hidden_shape=raw_shape,
    )


def choose_test_count(count: int, fraction: float) -> int:
    if count <= 1:
        return 0
    test_count = max(1, int(round(count * fraction)))
    return min(test_count, count - 1)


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
            test_indices = set(indices[: choose_test_count(len(indices), test_fraction)])
            for idx in indices:
                if idx in test_indices:
                    test_mask[idx] = True
                else:
                    train_mask[idx] = True
        return train_mask, test_mask

    # Task split prevents states from the same LIBERO task leaking into both sets.
    for indices in by_label.values():
        groups: dict[str, list[int]] = defaultdict(list)
        for idx in indices:
            group_key = descriptions[idx] if descriptions else f"row_{idx}"
            groups[group_key].append(idx)

        group_keys = list(groups)
        rng.shuffle(group_keys)
        test_groups = set(group_keys[: choose_test_count(len(group_keys), test_fraction)])
        for group_key, group_indices in groups.items():
            target = test_mask if group_key in test_groups else train_mask
            for idx in group_indices:
                target[idx] = True

    return train_mask, test_mask


def build_cholesky(
    raw: torch.Tensor,
    num_experts: int,
    log_sigma_min: float,
    log_sigma_max: float,
    offdiag_limit: float,
) -> torch.Tensor:
    batch = raw.shape[0]
    chol = raw.new_zeros((batch, num_experts, num_experts))
    tril_i, tril_j = torch.tril_indices(num_experts, num_experts, device=raw.device)
    chol[:, tril_i, tril_j] = raw

    diag_idx = torch.arange(num_experts, device=raw.device)
    diag = chol[:, diag_idx, diag_idx].clamp(log_sigma_min, log_sigma_max).exp()
    chol[:, diag_idx, diag_idx] = diag

    # Bound off-diagonal terms so a small dataset cannot create huge covariance.
    offdiag_mask = torch.ones_like(chol, dtype=torch.bool).tril(-1)
    chol = torch.where(offdiag_mask, offdiag_limit * torch.tanh(chol), chol)
    return chol


def vglr_probs(
    logits: torch.Tensor,
    normalized_logits: torch.Tensor,
    normalized_hidden: torch.Tensor,
    model: VGLRFullHead,
    samples: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    params = model(normalized_logits, normalized_hidden)
    delta_mu = params["delta_mu"]

    if samples <= 0:
        probs = F.softmax(logits + delta_mu, dim=-1)
        return probs, params

    eps = torch.randn(samples, *logits.shape, device=logits.device, dtype=logits.dtype)
    if model.covariance == "diag":
        sigma = params["log_sigma"].exp()
        sampled_logits = logits.unsqueeze(0) + delta_mu.unsqueeze(0) + sigma.unsqueeze(0) * eps
    else:
        # Full-covariance sampling: noise = L @ eps, where L is the Cholesky factor.
        noise = torch.einsum("sbi,bji->sbj", eps, params["cholesky"])
        sampled_logits = logits.unsqueeze(0) + delta_mu.unsqueeze(0) + noise

    probs = F.softmax(sampled_logits, dim=-1).mean(dim=0)
    return probs, params


def vglr_kl(params: dict[str, torch.Tensor], covariance: str) -> torch.Tensor:
    delta_mu = params["delta_mu"]
    if covariance == "diag":
        log_sigma = params["log_sigma"]
        sigma = log_sigma.exp()
        return 0.5 * (delta_mu.pow(2) + sigma.pow(2) - 2.0 * log_sigma - 1.0).sum(dim=-1).mean()

    chol = params["cholesky"]
    diag = chol.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)
    trace = chol.pow(2).sum(dim=(-1, -2))
    logdet = 2.0 * diag.log().sum(dim=-1)
    num_experts = delta_mu.shape[-1]
    return 0.5 * (trace + delta_mu.pow(2).sum(dim=-1) - num_experts - logdet).mean()


def vglr_loss(
    logits: torch.Tensor,
    normalized_logits: torch.Tensor,
    normalized_hidden: torch.Tensor,
    labels: torch.Tensor,
    model: VGLRFullHead,
    samples: int,
    beta_kl: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    probs, params = vglr_probs(logits, normalized_logits, normalized_hidden, model, samples)
    label_probs = probs.gather(1, labels[:, None]).clamp_min(1e-12)
    ce = -label_probs.log().mean()
    kl = vglr_kl(params, model.covariance)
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

    confusion = {target: {candidate: 0 for candidate in expert_names} for target in expert_names}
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


@torch.no_grad()
def evaluate_split(
    logits: torch.Tensor,
    normalized_logits: torch.Tensor,
    normalized_hidden: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    model: VGLRFullHead,
    expert_names: list[str],
    high_conf_threshold: float,
    ece_bins: int,
    eval_samples: int,
) -> dict[str, Any]:
    if not mask.any():
        base_probs = F.softmax(logits[:0], dim=-1)
        return {
            "baseline": compute_metrics(base_probs, labels[:0], expert_names, high_conf_threshold, ece_bins),
            "vglr_full": compute_metrics(base_probs, labels[:0], expert_names, high_conf_threshold, ece_bins),
        }

    split_logits = logits[mask]
    split_norm_logits = normalized_logits[mask]
    split_norm_hidden = normalized_hidden[mask]
    split_labels = labels[mask]

    base_probs = F.softmax(split_logits, dim=-1)
    corrected_probs, params = vglr_probs(split_logits, split_norm_logits, split_norm_hidden, model, eval_samples)

    result = {
        "baseline": compute_metrics(base_probs, split_labels, expert_names, high_conf_threshold, ece_bins),
        "vglr_full": compute_metrics(corrected_probs, split_labels, expert_names, high_conf_threshold, ece_bins),
        "mean_abs_delta": float(params["delta_mu"].abs().mean().item()),
    }
    if model.covariance == "diag":
        result["mean_sigma"] = float(params["log_sigma"].exp().mean().item())
    else:
        result["mean_cholesky_diag"] = float(params["cholesky"].diagonal(dim1=-2, dim2=-1).mean().item())
    return result


def normalize_hidden_from_train(
    hidden: torch.Tensor,
    train_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    train_hidden = hidden[train_mask]
    mean = train_hidden.mean(dim=0, keepdim=True)
    std = train_hidden.std(dim=0, keepdim=True).clamp_min(1e-6)
    return (hidden - mean) / std, mean, std


def build_model_config(args: argparse.Namespace, num_experts: int, hidden_input_dim: int) -> dict[str, Any]:
    return {
        "num_experts": num_experts,
        "hidden_input_dim": hidden_input_dim,
        "hidden_dim": args.hidden_dim,
        "fusion_dim": args.fusion_dim,
        "covariance": args.covariance,
        "delta_limit": args.delta_limit,
        "log_sigma_min": args.log_sigma_min,
        "log_sigma_max": args.log_sigma_max,
        "chol_offdiag_limit": args.chol_offdiag_limit,
    }


def train(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    device = resolve_device(args.device)

    table = load_router_table(args.input_pt, args.hidden_key, args.hidden_pooling)
    train_mask, test_mask = make_split(table.labels, table.descriptions, args.split, args.test_fraction, args.seed)
    if not train_mask.any():
        raise RuntimeError("Training split is empty. Use --split none or reduce --test_fraction.")

    norm_logits = normalize_logits(table.logits)
    norm_hidden, hidden_mean, hidden_std = normalize_hidden_from_train(table.hidden_features, train_mask)

    logits = table.logits.to(device)
    labels = table.labels.to(device)
    norm_logits = norm_logits.to(device)
    norm_hidden = norm_hidden.to(device)
    train_mask_device = train_mask.to(device)
    test_mask_device = test_mask.to(device)

    model_config = build_model_config(args, table.logits.shape[1], table.hidden_features.shape[1])
    model = VGLRFullHead(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_state = None
    best_score = -math.inf
    best_epoch = 0
    stale_epochs = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss, train_loss = vglr_loss(
            logits[train_mask_device],
            norm_logits[train_mask_device],
            norm_hidden[train_mask_device],
            labels[train_mask_device],
            model,
            args.train_samples,
            args.beta_kl,
        )
        loss.backward()
        optimizer.step()

        should_eval = epoch == 1 or epoch % args.eval_interval == 0 or epoch == args.epochs
        if not should_eval:
            continue

        model.eval()
        score_mask = test_mask_device if test_mask_device.any() else train_mask_device
        metrics = evaluate_split(
            logits,
            norm_logits,
            norm_hidden,
            labels,
            score_mask,
            model,
            table.expert_names,
            args.high_conf_threshold,
            args.ece_bins,
            args.eval_samples,
        )
        score_metrics = metrics["vglr_full"]
        score = score_metrics["accuracy"] - 0.01 * score_metrics["high_conf_wrong_rate"] - 0.001 * score_metrics["ece"]
        history.append({"epoch": epoch, **train_loss, "score": score, "score_metrics": score_metrics})

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += args.eval_interval
            if stale_epochs >= args.early_stop_patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    model.eval()
    all_mask_device = torch.ones_like(labels, dtype=torch.bool, device=device)
    results = {
        "input_pt": str(args.input_pt),
        "expert_names": table.expert_names,
        "hidden": {
            "key": table.hidden_key,
            "pooling": args.hidden_pooling,
            "raw_shape": table.raw_hidden_shape,
            "feature_dim": int(table.hidden_features.shape[1]),
        },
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
                norm_logits,
                norm_hidden,
                labels,
                train_mask_device,
                model,
                table.expert_names,
                args.high_conf_threshold,
                args.ece_bins,
                args.eval_samples,
            ),
            "test": evaluate_split(
                logits,
                norm_logits,
                norm_hidden,
                labels,
                test_mask_device,
                model,
                table.expert_names,
                args.high_conf_threshold,
                args.ece_bins,
                args.eval_samples,
            ),
            "all": evaluate_split(
                logits,
                norm_logits,
                norm_hidden,
                labels,
                all_mask_device,
                model,
                table.expert_names,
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
    model_path = output_dir / f"vglr_full_{timestamp}.pt"
    metrics_path = output_dir / f"vglr_full_{timestamp}_metrics.json"
    pred_path = output_dir / f"vglr_full_{timestamp}_predictions.csv"

    torch.save(
        {
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "expert_names": table.expert_names,
            "model_config": model_config,
            "data_config": {
                "hidden_key": table.hidden_key,
                "hidden_pooling": args.hidden_pooling,
            },
            "normalization": {
                "hidden_mean": hidden_mean.cpu(),
                "hidden_std": hidden_std.cpu(),
            },
            "train_config": vars(args),
            "input_pt": str(args.input_pt),
        },
        model_path,
    )

    write_predictions(
        pred_path,
        logits.cpu(),
        norm_logits.cpu(),
        norm_hidden.cpu(),
        table.labels,
        model.cpu(),
        table.expert_names,
        table.descriptions,
        table.task_suite_names,
        table.state_indices,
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
    normalized_hidden: torch.Tensor,
    labels: torch.Tensor,
    model: VGLRFullHead,
    expert_names: list[str],
    descriptions: list[str],
    task_suite_names: list[str] | None,
    state_indices: list[int] | None,
    train_mask: torch.Tensor,
    test_mask: torch.Tensor,
    eval_samples: int,
) -> None:
    model.eval()
    base_probs = F.softmax(logits, dim=-1)
    corrected_probs, params = vglr_probs(logits, normalized_logits, normalized_hidden, model, eval_samples)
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
        fieldnames.extend([f"logit_{name}", f"base_prob_{name}", f"vglr_prob_{name}", f"delta_{name}"])
        if model.covariance == "diag":
            fieldnames.append(f"sigma_{name}")
        else:
            fieldnames.append(f"chol_diag_{name}")

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx in range(len(labels)):
            split = "train" if bool(train_mask[idx]) else "test" if bool(test_mask[idx]) else "eval"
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
                row[f"delta_{name}"] = float(params["delta_mu"][idx, expert_idx].item())
                if model.covariance == "diag":
                    row[f"sigma_{name}"] = float(params["log_sigma"][idx, expert_idx].exp().item())
                else:
                    diag = params["cholesky"][idx].diagonal()
                    row[f"chol_diag_{name}"] = float(diag[expert_idx].item())
            writer.writerow(row)


def main() -> None:
    args = build_parser().parse_args()
    results = train(args)
    printable = {
        "hidden": results["hidden"],
        "split": results["split"],
        "metrics": results["metrics"],
        "outputs": results["outputs"],
    }
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
