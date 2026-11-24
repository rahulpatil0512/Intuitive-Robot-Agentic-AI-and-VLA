"""Offline check: does the trained model follow the target? (No robot needed.)

    python main.py check-model

For a few recorded frames it asks the model "what would you do now?" eight
times, once with each target (4 holes x 2 bins), and compares every answer with
what you really did in that episode. A model that follows the target gives the
closest answer for the TRUE target.

Two numbers come out:
  * target accuracy  - how often the true target gave the closest answer.
                       8 targets, so guessing gives about 12 %.
  * target effect    - how much the answer changes when only the target
                       changes. Close to 0 = the model ignores the target
                       (the problem of the first model).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from robot.target import target_vector

STATE, ACTION = "observation.state", "action"


def run_check(policy_path: Path, dataset_root: Path, repo_id: str, holes: List[str], n_bins: int,
              episodes: int = 16, device: str = "cuda", overrides: Dict[str, Any] = None) -> Dict[str, Any]:
    import numpy as np
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    cfg = PreTrainedConfig.from_pretrained(str(policy_path))
    cfg.device = device
    for k, v in (overrides or {}).items():       # e.g. {"num_steps": 5} (speed tests)
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    policy = get_policy_class(cfg.type).from_pretrained(str(policy_path), config=cfg)
    policy.to(device).eval()
    pre, _post = make_pre_post_processors(cfg, pretrained_path=str(policy_path),
                                          preprocessor_overrides={"device_processor": {"device": device}})

    # smolVLA keeps the base model's feature list (it says 6), but the real state size is
    # the one its normaliser was trained with. Read it from the saved normaliser.
    n_target = len(holes) + n_bins
    state_size = None
    for step in getattr(pre, "steps", []):
        stats = getattr(step, "stats", None) or {}
        if STATE in stats and "mean" in stats[STATE]:
            import numpy as _np
            state_size = int(_np.asarray(stats[STATE]["mean"]).reshape(-1).shape[0])
    if state_size is None:
        state_size = int(cfg.input_features[STATE].shape[0])
    if state_size != 6 + n_target:
        raise ValueError(f"This model was trained with a {state_size}-number state, not with the "
                         f"target numbers (expected {6 + n_target}). Nothing to check.")

    chunk = int(getattr(cfg, "chunk_size", 50))
    ds0 = LeRobotDataset(repo_id, root=dataset_root)
    fps = ds0.meta.fps
    ds = LeRobotDataset(repo_id, root=dataset_root,
                        delta_timestamps={ACTION: [i / fps for i in range(chunk)]})
    targets = [(h, b) for h in holes for b in range(1, n_bins + 1)]
    vectors = {t: torch.tensor(target_vector(t[0], t[1], holes, n_bins)) for t in targets}

    total = ds.meta.total_episodes
    pick = sorted(set(int(x) for x in np.linspace(0, total - 1, min(episodes, total))))
    hits, tries, effects, rows = 0, 0, [], []
    for ep in pick:
        start = int(ds.meta.episodes[ep]["dataset_from_index"])
        end = int(ds.meta.episodes[ep]["dataset_to_index"])
        true_vec = ds[start][STATE][6:]
        true_t = targets[[bool(torch.equal(true_vec, v)) for v in vectors.values()].index(True)]
        for frac in (0.15, 0.35):                      # reaching for the pill, then carrying it
            idx = start + int(frac * (end - start))
            item = ds[idx]
            errors, preds = {}, {}
            for t, vec in vectors.items():
                batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k, v in item.items()}
                batch[STATE] = batch[STATE].clone()
                batch[STATE][0, 6:] = vec
                batch = pre(batch)
                policy.reset()
                torch.manual_seed(0)                   # same noise for every target
                with torch.no_grad():
                    pred = policy.predict_action_chunk(batch)[0].float().cpu()
                gt = batch[ACTION][0].float().cpu()
                n = min(len(pred), len(gt))
                errors[t] = float(((pred[:n] - gt[:n]) ** 2).mean())
                preds[t] = pred[:n]
            best = min(errors, key=errors.get)
            hits += best == true_t
            tries += 1
            stack = torch.stack(list(preds.values()))
            effects.append(float((stack - stack.mean(0)).abs().mean()))
            rows.append({"episode": ep, "true": f"{true_t[0]} -> bin {true_t[1]}",
                         "model_chose": f"{best[0]} -> bin {best[1]}", "ok": best == true_t})
    return {"accuracy": hits / max(1, tries), "tries": tries, "state_size": state_size,
            "target_effect": float(np.mean(effects)) if effects else 0.0, "rows": rows,
            "device": device, "num_steps": getattr(cfg, "num_steps", None)}


def main_from_config(cfg: Dict[str, Any], policy: str = "", episodes: int = 16, num_steps: int = 0) -> int:
    from robot.config import resolve
    from robot.lerobot_cli import LeRobot
    lr = LeRobot(cfg)
    path = resolve(policy) if policy else lr.find_policy()
    if path is None or not Path(path).exists():
        print("[ERROR] No trained model found.")
        return 1
    print(f"Model  : {path}\nDataset: {lr.root}\nRunning (a few minutes)...\n")
    r = run_check(Path(path), lr.root, lr.repo_id, list(cfg["scene"]["holes"]),
                  int(cfg["scene"]["bins"]), episodes=episodes,
                  device=str(cfg["training"].get("device", "cuda")),
                  overrides={"num_steps": num_steps} if num_steps else None)
    print(f"  flow-matching steps (num_steps): {r.get('num_steps')}")
    for row in r["rows"]:
        print(f"  episode {row['episode']:>3}  true: {row['true']:<26} model: {row['model_chose']:<26}"
              f"{'ok' if row['ok'] else 'WRONG'}")
    acc = 100 * r["accuracy"]
    print(f"\n  target accuracy : {acc:.0f} %   ({r['tries']} checks, guessing would give about 12 %)")
    print(f"  target effect   : {r['target_effect']:.3f}   (close to 0 = target is ignored)")
    if acc >= 75:
        print("\n  -> The model follows the target. Go to the robot test (python main.py test-vla).")
    elif acc >= 40:
        print("\n  -> Partly follows the target. Try an earlier or later checkpoint.")
    else:
        print("\n  -> The model does NOT follow the target. Do not test it on the robot yet; "
              "send me this output.")
    return 0
