"""
Evaluate MergeVLA's test-time router on LIBERO initial states.

This script is intentionally separate from the official LIBERO rollout entrypoint:
`experiments/robot/libero/run_libero_eval.py`. It scores candidate experts on the
same stabilized observation, writes diagnostic tables, and does not change the
suite-selected official evaluation path.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import math
import os
import sys
import time
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_TASK_SUITES = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
)


class TaskSuite(str, Enum):
    """Compatibility shim for task2idx.pt files saved from a __main__.TaskSuite."""

    LIBERO_SPATIAL = "libero_spatial"
    LIBERO_OBJECT = "libero_object"
    LIBERO_GOAL = "libero_goal"
    LIBERO_10 = "libero_10"
    LIBERO_90 = "libero_90"


def suite_name(key: Any) -> str:
    """Return the plain LIBERO suite name for str/Enum checkpoint keys."""
    value = getattr(key, "value", key)
    return str(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect MergeVLA router logits/probabilities and calibration diagnostics."
    )
    parser.add_argument("--pretrained_checkpoint", required=True, help="Merged MoE checkpoint directory.")
    parser.add_argument(
        "--pretrained_vlm_checkpoint",
        required=True,
        help="Base VLM checkpoint directory used when reconstructing MoE experts.",
    )
    parser.add_argument(
        "--task_suite_names",
        nargs="+",
        default=list(DEFAULT_TASK_SUITES),
        help="LIBERO suites to label/evaluate.",
    )
    parser.add_argument("--num_states_per_task", type=int, default=1)
    parser.add_argument("--max_tasks_per_suite", type=int, default=None)
    parser.add_argument("--num_steps_wait", type=int, default=10)
    parser.add_argument("--initial_states_path", default="DEFAULT")
    parser.add_argument("--env_img_res", type=int, default=256)
    parser.add_argument("--num_images_in_input", type=int, default=2)
    parser.add_argument("--num_open_loop_steps", type=int, default=8)
    parser.add_argument("--k_gate", type=int, default=8)
    parser.add_argument("--action_head_layer_num", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--model_family", default="mergevla")
    parser.add_argument("--use_minivlm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--center_crop", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--cache_expert_models",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep one loaded model/action-head tuple per expert. Faster but uses much more memory.",
    )
    parser.add_argument("--high_conf_threshold", type=float, default=0.8)
    parser.add_argument("--ece_bins", type=int, default=10)
    parser.add_argument(
        "--save_hidden_features",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save pooled action-head input hidden features for full VGLR training.",
    )
    parser.add_argument(
        "--hidden_feature_pooling",
        choices=("mean", "last_layer_mean"),
        default="last_layer_mean",
        help="Pooling used before saving hidden_features when --save_hidden_features is enabled.",
    )
    parser.add_argument("--output_dir", default="./router_eval")
    parser.add_argument("--csv_name", default=None)
    parser.add_argument("--json_name", default=None)
    parser.add_argument("--pt_name", default=None)
    return parser


def load_task2idx(checkpoint: str | Path) -> dict[Any, int]:
    import torch

    task2idx_path = Path(checkpoint) / "task2idx.pt"
    if not task2idx_path.exists():
        raise FileNotFoundError(f"task2idx file not found at {task2idx_path}")
    try:
        return torch.load(task2idx_path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(task2idx_path, map_location="cpu")


def validate_safetensors_file(checkpoint: str | Path, label: str) -> None:
    """Fail early when a checkpoint's model.safetensors is truncated or invalid."""
    model_path = Path(checkpoint) / "model.safetensors"
    if not model_path.exists():
        raise FileNotFoundError(f"{label} model.safetensors not found: {model_path}")

    try:
        from safetensors import safe_open

        with safe_open(str(model_path), framework="pt") as f:
            len(f.keys())
    except Exception as exc:
        raise RuntimeError(
            f"{label} model.safetensors is not readable: {model_path}\n"
            f"File size: {model_path.stat().st_size} bytes. "
            "The file is likely incomplete or corrupted; re-copy or regenerate this checkpoint."
        ) from exc


def install_torch_load_legacy_default() -> None:
    """Keep legacy LIBERO init-state pickles loadable on PyTorch 2.6+.

    LIBERO's `get_task_init_states()` calls `torch.load(path)` without passing
    `weights_only`. PyTorch 2.6 changed that default to True, which rejects the
    numpy objects stored in LIBERO's trusted local init-state files.
    """
    import torch

    original_load = torch.load

    if getattr(original_load, "_mergevla_legacy_default", False):
        return

    def torch_load_compat(*args, **kwargs):
        if "weights_only" not in kwargs:
            kwargs["weights_only"] = False
        return original_load(*args, **kwargs)

    torch_load_compat._mergevla_legacy_default = True
    torch.load = torch_load_compat


def make_config(args: argparse.Namespace, task2idx: dict[Any, int]):
    from experiments.robot.libero.run_libero_eval import GenerateConfig

    cfg = GenerateConfig()
    cfg.model_family = args.model_family
    cfg.pretrained_checkpoint = args.pretrained_checkpoint
    cfg.pretrained_vlm_checkpoint = args.pretrained_vlm_checkpoint
    cfg.use_minivlm = args.use_minivlm
    cfg.num_images_in_input = args.num_images_in_input
    cfg.load_moe = True
    cfg.k_gate = args.k_gate
    cfg.action_head_layer_num = args.action_head_layer_num
    cfg.center_crop = args.center_crop
    cfg.num_open_loop_steps = args.num_open_loop_steps
    cfg.num_steps_wait = args.num_steps_wait
    cfg.num_trials_per_task = args.num_states_per_task
    cfg.initial_states_path = args.initial_states_path
    cfg.env_img_res = args.env_img_res
    cfg.seed = args.seed
    cfg.use_wandb = False
    cfg.phase = "Inference"
    cfg.use_router = True
    cfg.num_experts = len(task2idx)
    cfg.task2idx = task2idx
    return cfg


def clone_observation(observation: dict[str, Any]) -> dict[str, Any]:
    cloned = {}
    for key, value in observation.items():
        if isinstance(value, np.ndarray):
            cloned[key] = value.copy()
        else:
            cloned[key] = copy.deepcopy(value)
    return cloned


def get_initial_state(
    cfg: Any,
    task_description: str,
    initial_states: Any,
    all_initial_states: dict[str, Any] | None,
    state_idx: int,
) -> np.ndarray | None:
    if cfg.initial_states_path == "DEFAULT":
        if state_idx >= len(initial_states):
            return None
        return initial_states[state_idx]

    task_key = task_description.replace(" ", "_")
    episode_key = f"demo_{state_idx}"
    state_record = all_initial_states[task_key][episode_key]
    if not state_record["success"]:
        return None
    return np.array(state_record["initial_state"])


def pool_hidden_feature(hidden: Any, pooling: str):
    """Pool action-head input hidden states into one CPU vector per scored candidate."""
    import torch

    if hidden is None:
        return None

    tensor = hidden.detach().float().cpu()
    if tensor.dim() > 0 and tensor.shape[0] == 1:
        tensor = tensor.squeeze(0)

    if tensor.dim() == 1:
        return tensor

    if pooling == "last_layer_mean" and tensor.dim() >= 3:
        # Expected router hidden shape after squeeze: [layers, tokens, hidden_dim].
        return tensor[-1].mean(dim=0)

    reduce_dims = tuple(range(tensor.dim() - 1))
    return tensor.mean(dim=reduce_dims)


def score_candidate(
    base_cfg: Any,
    candidate_key: Any,
    candidate_idx: int,
    observation: dict[str, Any],
    task_description: str,
    cached_components: tuple[Any, Any, Any, Any] | None,
    return_hidden_features: bool = False,
) -> tuple[float, tuple[Any, Any, Any, Any] | None, Any | None]:
    from experiments.robot.libero.run_libero_eval import initialize_moe_model
    from experiments.robot.robot_utils import get_action

    cfg = copy.copy(base_cfg)
    cfg.expert_name = candidate_key
    cfg.expert_idx = candidate_idx
    cfg.use_router = True

    components = cached_components
    if components is None:
        components = initialize_moe_model(cfg)

    model, action_head, proprio_projector, processor = components
    router_output = get_action(
        cfg,
        model,
        clone_observation(observation),
        task_description,
        processor=processor,
        action_head=action_head,
        proprio_projector=proprio_projector,
        use_minivlm=cfg.use_minivlm,
        return_action_hidden_states=return_hidden_features,
    )
    hidden = None
    if return_hidden_features:
        if not isinstance(router_output, dict) or len(router_output) != 1:
            raise RuntimeError(f"Expected one router output dict with hidden state, got {type(router_output)}")
        value = next(iter(router_output.values()))
        if not isinstance(value, tuple) or len(value) != 2:
            raise RuntimeError(f"Expected router output tuple(logit, hidden), got {type(value)}: {value}")
        router_output = {next(iter(router_output.keys())): value[0]}
        hidden = value[1]

    if not isinstance(router_output, dict) or len(router_output) != 1:
        raise RuntimeError(f"Expected one router logit dict, got {type(router_output)}: {router_output}")

    logit = next(iter(router_output.values()))
    return float(logit.detach().float().cpu().reshape(-1)[0].item()), components, hidden


def release_components(components: tuple[Any, Any, Any, Any] | None) -> None:
    if components is None:
        return
    del components
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def compute_ece(rows: list[dict[str, Any]], bins: int) -> float:
    if not rows:
        return 0.0
    ece = 0.0
    n = len(rows)
    for bin_idx in range(bins):
        lo = bin_idx / bins
        hi = (bin_idx + 1) / bins
        selected = [
            row
            for row in rows
            if lo <= row["top1_confidence"] < hi or (bin_idx == bins - 1 and row["top1_confidence"] == 1.0)
        ]
        if not selected:
            continue
        avg_conf = sum(row["top1_confidence"] for row in selected) / len(selected)
        avg_acc = sum(1.0 if row["correct"] else 0.0 for row in selected) / len(selected)
        ece += len(selected) / n * abs(avg_acc - avg_conf)
    return ece


def summarize_rows(rows: list[dict[str, Any]], candidate_names: list[str], ece_bins: int) -> dict[str, Any]:
    if not rows:
        return {
            "num_rows": 0,
            "accuracy": 0.0,
            "high_conf_wrong_rate": 0.0,
            "ece": 0.0,
            "confusion_matrix": {},
            "by_suite": {},
        }

    confusion = {target: {pred: 0 for pred in candidate_names} for target in candidate_names}
    by_suite: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["target_suite"] in confusion and row["pred_suite"] in confusion[row["target_suite"]]:
            confusion[row["target_suite"]][row["pred_suite"]] += 1
        suite_bucket = by_suite.setdefault(row["target_suite"], {"num_rows": 0, "correct": 0, "high_conf_wrong": 0})
        suite_bucket["num_rows"] += 1
        suite_bucket["correct"] += int(row["correct"])
        suite_bucket["high_conf_wrong"] += int(row["high_conf_wrong"])

    for stats in by_suite.values():
        stats["accuracy"] = stats["correct"] / stats["num_rows"] if stats["num_rows"] else 0.0
        stats["high_conf_wrong_rate"] = (
            stats["high_conf_wrong"] / stats["num_rows"] if stats["num_rows"] else 0.0
        )

    return {
        "num_rows": len(rows),
        "accuracy": sum(1.0 if row["correct"] else 0.0 for row in rows) / len(rows),
        "high_conf_wrong_rate": sum(1.0 if row["high_conf_wrong"] else 0.0 for row in rows) / len(rows),
        "mean_top1_confidence": sum(row["top1_confidence"] for row in rows) / len(rows),
        "mean_entropy": sum(row["entropy"] for row in rows) / len(rows),
        "ece": compute_ece(rows, ece_bins),
        "confusion_matrix": confusion,
        "by_suite": by_suite,
    }


def write_outputs(
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    candidate_names: list[str],
    summary: dict[str, Any],
    hidden_features: list[Any] | None = None,
) -> dict[str, str]:
    import torch

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / (args.csv_name or f"router_eval_{timestamp}.csv")
    json_path = output_dir / (args.json_name or f"router_eval_{timestamp}.json")
    pt_path = output_dir / (args.pt_name or f"router_eval_{timestamp}.pt")

    fieldnames = [
        "task_suite_name",
        "target_suite",
        "task_id",
        "state_idx",
        "task_description",
        "pred_suite",
        "correct",
        "top1_confidence",
        "target_confidence",
        "top1_logit",
        "top2_logit",
        "top1_top2_logit_margin",
        "top1_top2_prob_margin",
        "entropy",
        "high_conf_wrong",
    ]
    for name in candidate_names:
        fieldnames.extend([f"logit_{name}", f"prob_{name}"])

    with csv_path.open("w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})

    with json_path.open("w", encoding="utf-8") as f_json:
        json.dump(
            {
                "args": vars(args),
                "candidate_experts": candidate_names,
                "summary": summary,
                "rows": rows,
            },
            f_json,
            indent=2,
        )

    logits = [[row[f"logit_{name}"] for name in candidate_names] for row in rows]
    labels = [candidate_names.index(row["target_suite"]) for row in rows if row["target_suite"] in candidate_names]
    if len(labels) != len(rows):
        raise RuntimeError("Every evaluated target suite must be present in task2idx candidates.")
    payload = {
        "expert_names": candidate_names,
        "logits": torch.tensor(logits, dtype=torch.float32),
        "labels": torch.tensor(labels, dtype=torch.long),
        "task_suite_names": [row["task_suite_name"] for row in rows],
        "task_descriptions": [row["task_description"] for row in rows],
        "state_indices": [row["state_idx"] for row in rows],
        "summary": summary,
    }
    if hidden_features is not None:
        if len(hidden_features) != len(rows):
            raise RuntimeError(f"hidden_features rows ({len(hidden_features)}) != evaluated rows ({len(rows)})")
        payload["hidden_features"] = torch.stack(hidden_features).to(torch.float32)
        payload["hidden_feature_pooling"] = args.hidden_feature_pooling
        payload["hidden_feature_note"] = "Mean over candidate expert hidden features after per-candidate pooling."
    torch.save(payload, pt_path)

    return {"csv": str(csv_path), "json": str(json_path), "pt": str(pt_path)}


def main() -> None:
    args = build_parser().parse_args()

    import torch
    import torch.nn.functional as F
    import tqdm
    from libero.libero import benchmark

    install_torch_load_legacy_default()

    from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env
    from experiments.robot.libero.run_libero_eval import (
        load_initial_states,
        prepare_observation,
        validate_config,
    )
    from experiments.robot.robot_utils import get_image_resize_size, set_seed_everywhere

    task2idx = load_task2idx(args.pretrained_checkpoint)
    validate_safetensors_file(args.pretrained_checkpoint, "merged checkpoint")
    validate_safetensors_file(args.pretrained_vlm_checkpoint, "pretrained VLM checkpoint")

    candidates = sorted(task2idx.items(), key=lambda item: int(item[1]))
    candidate_names = [suite_name(key) for key, _ in candidates]
    candidate_lookup = {suite_name(key): (key, int(idx)) for key, idx in candidates}

    missing_suites = [suite for suite in args.task_suite_names if suite not in candidate_lookup]
    if missing_suites:
        raise ValueError(f"These requested suites are not present in task2idx.pt: {missing_suites}")

    cfg = make_config(args, task2idx)
    set_seed_everywhere(cfg.seed)
    resize_size = get_image_resize_size(cfg)

    benchmark_dict = benchmark.get_benchmark_dict()
    rows: list[dict[str, Any]] = []
    hidden_feature_rows: list[Any] | None = [] if args.save_hidden_features else None
    cached: dict[str, tuple[Any, Any, Any, Any]] = {}

    try:
        for suite in args.task_suite_names:
            cfg.task_suite_name = suite
            cfg.expert_name, cfg.expert_idx = candidate_lookup[suite]
            validate_config(cfg)
            task_suite = benchmark_dict[suite]()
            max_tasks = task_suite.n_tasks
            if args.max_tasks_per_suite is not None:
                max_tasks = min(max_tasks, args.max_tasks_per_suite)

            for task_id in tqdm.tqdm(range(max_tasks), desc=f"router/{suite}"):
                task = task_suite.get_task(task_id)
                initial_states, all_initial_states = load_initial_states(cfg, task_suite, task_id, log_file=None)
                env, task_description = get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)
                try:
                    for state_idx in range(args.num_states_per_task):
                        initial_state = get_initial_state(
                            cfg, task_description, initial_states, all_initial_states, state_idx
                        )
                        if initial_state is None:
                            continue

                        env.reset()
                        obs = env.set_init_state(initial_state)
                        for _ in range(cfg.num_steps_wait):
                            obs, _, _, _ = env.step(get_libero_dummy_action(cfg.model_family))

                        observation, _ = prepare_observation(obs, resize_size)
                        logits: list[float] = []
                        candidate_hidden_features = []
                        for candidate_key, candidate_idx in candidates:
                            candidate_name = suite_name(candidate_key)
                            components = cached.get(candidate_name)
                            logit, components, hidden = score_candidate(
                                cfg,
                                candidate_key,
                                int(candidate_idx),
                                observation,
                                task_description,
                                components,
                                return_hidden_features=args.save_hidden_features,
                            )
                            logits.append(logit)
                            if args.save_hidden_features:
                                pooled_hidden = pool_hidden_feature(hidden, args.hidden_feature_pooling)
                                if pooled_hidden is None:
                                    raise RuntimeError(
                                        "Hidden feature export was requested, but the model returned no hidden state."
                                    )
                                candidate_hidden_features.append(pooled_hidden)
                            if args.cache_expert_models:
                                cached[candidate_name] = components
                            else:
                                release_components(components)
                        if args.save_hidden_features:
                            hidden_feature_rows.append(torch.stack(candidate_hidden_features).mean(dim=0))

                        logits_tensor = torch.tensor(logits, dtype=torch.float32)
                        probs_tensor = F.softmax(logits_tensor, dim=0)
                        probs = probs_tensor.tolist()
                        top_values, top_indices = torch.topk(probs_tensor, k=min(2, len(probs)))
                        top_logit_values, _ = torch.topk(logits_tensor, k=min(2, len(logits)))
                        pred_pos = int(top_indices[0].item())
                        target_pos = candidate_names.index(suite)
                        entropy = float(-(probs_tensor * torch.log(probs_tensor.clamp_min(1e-12))).sum().item())

                        row = {
                            "task_suite_name": suite,
                            "target_suite": suite,
                            "task_id": task_id,
                            "state_idx": state_idx,
                            "task_description": task_description,
                            "pred_suite": candidate_names[pred_pos],
                            "correct": candidate_names[pred_pos] == suite,
                            "top1_confidence": float(top_values[0].item()),
                            "target_confidence": float(probs_tensor[target_pos].item()),
                            "top1_logit": float(top_logit_values[0].item()),
                            "top2_logit": float(top_logit_values[1].item()) if len(logits) > 1 else math.nan,
                            "top1_top2_logit_margin": (
                                float((top_logit_values[0] - top_logit_values[1]).item())
                                if len(logits) > 1
                                else math.nan
                            ),
                            "top1_top2_prob_margin": (
                                float((top_values[0] - top_values[1]).item()) if len(probs) > 1 else math.nan
                            ),
                            "entropy": entropy,
                        }
                        row["high_conf_wrong"] = (
                            not row["correct"] and row["top1_confidence"] >= args.high_conf_threshold
                        )
                        for name, logit, prob in zip(candidate_names, logits, probs):
                            row[f"logit_{name}"] = float(logit)
                            row[f"prob_{name}"] = float(prob)
                        rows.append(row)
                finally:
                    env.close()
                    del env
    finally:
        for components in cached.values():
            release_components(components)

    summary = summarize_rows(rows, candidate_names, args.ece_bins)
    paths = write_outputs(args, rows, candidate_names, summary, hidden_feature_rows)

    print(json.dumps({"summary": summary, "outputs": paths}, indent=2))


if __name__ == "__main__":
    main()
