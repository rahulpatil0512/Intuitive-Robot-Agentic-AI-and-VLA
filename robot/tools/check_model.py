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

from robot.body.target import target_vector

STATE, ACTION = "observation.state", "action"


def _predict(policy, cfg, batch):
    """One action chunk from one observation, for any policy type (normalised units).
    Diffusion Policy wants n_obs_steps pictures in a row: the same one repeated, exactly what
    LeRobot does at the first step on the robot."""
    import torch
    n_obs = int(getattr(cfg, "n_obs_steps", 1) or 1)
    if getattr(cfg, "type", "") == "diffusion" and n_obs > 1:
        batch = dict(batch)
        for k, v in list(batch.items()):
            if k.startswith("observation.") and torch.is_tensor(v):
                batch[k] = v.unsqueeze(1).repeat(1, n_obs, *([1] * (v.ndim - 1)))
    with torch.no_grad():
        return policy.predict_action_chunk(batch)[0].float().cpu()


def _unnormalise(cfg, stats, pred):
    """Predicted actions back to joint units (MEAN_STD: smolVLA, ACT; MIN_MAX: Diffusion)."""
    import numpy as np
    import torch
    mode = str((getattr(cfg, "normalization_mapping", {}) or {}).get("ACTION", "MEAN_STD"))
    mode = getattr(mode, "value", mode).split(".")[-1].upper()
    d = pred.shape[-1]

    def t(name):
        return torch.as_tensor(np.asarray(stats[name]), dtype=torch.float32).reshape(-1)[:d]
    if "MIN_MAX" in mode and "min" in stats and "max" in stats:
        return (pred + 1) / 2 * (t("max") - t("min")) + t("min")
    if "IDENTITY" in mode:
        return pred
    return pred * t("std") + t("mean")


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
                pred = _predict(policy, cfg, batch)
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


def start_check(policy_path: Path, dataset_root: Path, repo_id: str, episodes: int = 16, seeds: int = 8,
                device: str = "cuda", leave: float = 20.0, num_steps: int = 0,
                overrides: Dict[str, Any] = None) -> Dict[str, Any]:
    """Phase 5: does the model START moving when the arm is at rest and a target is set?

    Input: the FIRST frame of recorded episodes (arm at rest, its true target), like the robot
    right after "put the red pill in bin 2". smolVLA has no clock and the picture at rest hardly
    changes, so every chunk it predicts there is a new random draw (the flow-matching noise):
    "go" or "wait". On the robot it waits until one draw says "go" - that is the random
    1.8 to 18 s wait. So the number that matters: in how many draws does the predicted chunk
    leave rest (a joint more than `leave` units away from the first predicted action)?
    Expected wait on the robot ~ (1 / that share) chunks.
    Why 20 units: a real departure in the recordings changes a joint by 61 to 67 units in its first
    1.7 s; the current model's chunks at rest mostly change 1.4 to 8.6 units (the wiggle you see),
    sometimes 12 to 22 (a hesitant start). Measured 26 Nov.
    """
    import numpy as np
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    cfg = PreTrainedConfig.from_pretrained(str(policy_path))
    cfg.device = device
    if num_steps and hasattr(cfg, "num_steps"):
        cfg.num_steps = num_steps
    for k, v in (overrides or {}).items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    policy = get_policy_class(cfg.type).from_pretrained(str(policy_path), config=cfg).to(device).eval()
    pre, _post = make_pre_post_processors(cfg, pretrained_path=str(policy_path),
                                          preprocessor_overrides={"device_processor": {"device": device}})
    act_stats = None
    for step in getattr(pre, "steps", []):        # the action statistics: back to joint units
        stats = getattr(step, "stats", None) or {}
        if ACTION in stats and ("mean" in stats[ACTION] or "min" in stats[ACTION]):
            act_stats = stats[ACTION]
    if act_stats is None:
        raise ValueError("No action statistics in the model's preprocessor.")
    ds = LeRobotDataset(repo_id, root=dataset_root)
    fps = float(ds.meta.fps)
    total = ds.meta.total_episodes
    pick = sorted(set(int(x) for x in np.linspace(0, total - 1, min(episodes, total))))
    draws, go, first, sizes = 0, 0, [], []
    per_ep = []
    for ep in pick:
        item = ds[int(ds.meta.episodes[ep]["dataset_from_index"])]
        batch = pre({k: (v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k, v in item.items()})
        n_go = 0
        for seed in range(seeds):
            policy.reset()
            torch.manual_seed(seed)
            pred = _predict(policy, cfg, batch)
            a = _unnormalise(cfg, act_stats, pred)                      # joint units
            change = (a[:, :5] - a[0, :5]).abs().max(dim=1).values
            moved = change > leave
            sizes.append(float(change.max()))
            draws += 1
            if bool(moved.any()):
                go += 1
                n_go += 1
                first.append(int(torch.argmax(moved.int())) / fps)
        per_ep.append({"episode": ep, "go": n_go, "of": seeds})
    share = go / max(1, draws)
    chunk_s = int(getattr(cfg, "chunk_size", 50)) / fps
    return {"draws": draws, "go": go, "share": share, "per_episode": per_ep,
            "first_motion_s_median": float(np.median(first)) if first else None,
            "change_median": float(np.median(sizes)) if sizes else None, "leave": leave,
            "chunk_s": chunk_s, "num_steps": getattr(cfg, "num_steps", None),
            "expected_wait_chunks": (1 / share) if share else None}


def expand_policies(items: List[str]) -> List[Path]:
    """Each item: a pretrained_model folder, a checkpoint folder, or a training output folder
    (then every checkpoints/<step>/pretrained_model in it, in step order; 'last' is skipped)."""
    from robot.config import resolve
    out: List[Path] = []
    for item in items:
        p = resolve(item)
        if (p / "config.json").is_file():
            out.append(p)
        elif (p / "pretrained_model" / "config.json").is_file():
            out.append(p / "pretrained_model")
        elif (p / "checkpoints").is_dir():
            steps = sorted((d for d in (p / "checkpoints").iterdir() if d.name.isdigit()), key=lambda d: int(d.name))
            out += [d / "pretrained_model" for d in steps if (d / "pretrained_model" / "config.json").is_file()]
        else:
            print(f"  [skip] no model in {p}")
    return out


def _label(path: Path) -> str:
    """outputs/train/<run>/checkpoints/<step>/pretrained_model -> '<run> <step>'"""
    parts = Path(path).parts
    if len(parts) >= 4 and parts[-3] == "checkpoints":
        return f"{parts[-4].replace('intuitive_pills_48_', '')} {parts[-2]}"
    return Path(path).name


def compare_from_config(cfg: Dict[str, Any], items: List[str], episodes: int = 16, num_steps: int = 5) -> int:
    """Phase 5 part 2: the offline numbers of several models in ONE table (no robot).
    Default: the model in use now + every checkpoint of the trimmed training."""
    import json
    import time
    from robot.config import resolve
    from robot.tools.lerobot_cli import LeRobot
    lr = LeRobot(cfg)
    if not items:
        now = lr.find_policy()
        name = str((cfg.get("trim") or {}).get("name") or f"{cfg['dataset']['name']}_trim")
        # every policy trained on the trimmed data (smolvla, act, diffusion, ...): its LAST checkpoint
        items = [str(now)] if now else []
        for pol in (cfg["training"].get("policies") or {}):
            run = resolve(f"outputs/train/{pol}_{name}")
            last = LeRobot._last_checkpoint(run)
            if last is not None and str(last) != str(now):
                items.append(str(last))
    policies = expand_policies(items)
    if not policies:
        print("[ERROR] No models found.")
        return 1
    src_root = Path(str(cfg["dataset"]["dir"])) / str(cfg["dataset"].get("start_check_name") or cfg["dataset"]["name"])
    src_repo = f"{cfg['dataset'].get('repo_prefix', 'local')}/{src_root.name}"
    device = str(cfg["training"].get("device", "cuda"))
    # Target accuracy on the TRIMMED frames when they exist (1 Dec): at 15 % of an untrimmed
    # episode the arm often still rests, so a model trained without idle looked bad there
    # (41-47 %) while on moving frames it scores like the old model (81 %).
    acc_root, acc_repo = lr.root, lr.repo_id
    trim = cfg.get("trim") or {}
    if trim.get("name"):
        t_root = resolve(str(trim.get("dir", "datasets"))) / str(trim["name"])
        if (t_root / "meta" / "info.json").is_file():
            acc_root, acc_repo = t_root, f"{cfg['dataset'].get('repo_prefix', 'local')}/{t_root.name}"
    print(f"Target accuracy measured on: {acc_root.name}")
    print(f"Comparing {len(policies)} model(s), {num_steps or 'trained'} flow steps, {episodes} episodes "
          f"(a few minutes each, no robot):")
    rows = []
    for p in policies:
        print(f"  {_label(p)} ...", flush=True)
        # the same settings as on the robot: flow steps + runtime.policy_overrides_by_type (Diffusion: DDIM 10)
        ptype = json.loads((p / "config.json").read_text(encoding="utf-8")).get("type", "")
        ov = {**({"num_steps": num_steps} if num_steps else {}),
              **(((cfg.get("runtime") or {}).get("policy_overrides_by_type") or {}).get(ptype) or {})}
        r = run_check(p, acc_root, acc_repo, list(cfg["scene"]["holes"]), int(cfg["scene"]["bins"]),
                      episodes=episodes, device=device, overrides=ov or None)
        s = start_check(p, src_root, src_repo, device=device, num_steps=num_steps, overrides=ov or None)
        rows.append({"model": _label(p), "path": str(p), "accuracy": r["accuracy"], "tries": r["tries"],
                     "target_effect": r["target_effect"], "start_share": s["share"], "start_go": s["go"],
                     "start_draws": s["draws"], "wait_chunks": s["expected_wait_chunks"],
                     "change_median": s["change_median"]})
    lines = ["| model | target accuracy | target effect | starts at rest | expected wait | wiggle at rest |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        wait = f"{r['wait_chunks']:.1f} chunks" if r["wait_chunks"] else "never starts"
        lines.append(f"| {r['model']} | {100 * r['accuracy']:.0f} % ({r['tries']}) | {r['target_effect']:.3f} | "
                     f"{100 * r['start_share']:.0f} % ({r['start_go']} of {r['start_draws']}) | {wait} | "
                     f"{r['change_median']:.1f} units |")
    table = "\n".join(lines)
    print("\n" + table)
    print("\nWant: target accuracy as high as the old model (81 to 88 %) AND many more starts at rest.\n"
          "Note: both are measured on recorded frames (the training data), so they are optimistic; the\n"
          "robot test (test-vla) decides.")
    out = resolve("logs") / f"compare_models_{time.strftime('%Y%m%d_%H%M%S')}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"num_steps": num_steps, "episodes": episodes, "rows": rows},
                                                   indent=1), encoding="utf-8")
    out.with_suffix(".md").write_text(table + "\n", encoding="utf-8")
    print(f"Saved: {out.with_suffix('.md')} (+ .json)")
    return 0


def main_from_config(cfg: Dict[str, Any], policy: str = "", episodes: int = 16, num_steps: int = 0) -> int:
    from robot.config import resolve
    from robot.tools.lerobot_cli import LeRobot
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
    # Phase 5: does it start at once? (first frame of the ORIGINAL recordings = arm at rest)
    src_root = Path(str(cfg["dataset"]["dir"])) / str(cfg["dataset"].get("start_check_name") or cfg["dataset"]["name"])
    src_repo = f"{cfg['dataset'].get('repo_prefix', 'local')}/{src_root.name}"
    print("\nStart check: the arm at rest with its target set (first frame of 16 recordings, 8 tries each) ...")
    s = start_check(Path(path), src_root, src_repo, device=str(cfg["training"].get("device", "cuda")),
                    num_steps=num_steps)
    print(f"  biggest joint change inside a chunk at rest: median {s['change_median']:.1f} units "
          f"(a real start in your recordings: 61 to 67)")
    print(f"  the predicted move really starts (> {s['leave']:.0f} units) in {s['go']} of {s['draws']} tries "
          f"({100 * s['share']:.0f} %)"
          + (f", first motion {s['first_motion_s_median']:.1f} s into the chunk (median)"
             if s["first_motion_s_median"] is not None else ""))
    if s["share"] > 0:
        print(f"  -> on the robot it should start after about {s['expected_wait_chunks']:.1f} chunk(s) "
              f"of {s['chunk_s']:.1f} s on average")
    else:
        print("  -> it never starts in these tries: the learned wait at rest is strong")
    return 0
