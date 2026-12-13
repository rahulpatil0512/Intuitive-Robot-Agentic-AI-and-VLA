"""Run lerobot_train under FSDP without first putting the whole model on every GPU.

LeRobot's `make_policy` ends with `policy.to(cfg.device)`, so under torchrun every rank first moves
the FULL model to its GPU and only later `accelerator.prepare` shards it. For GR00T N1.7 in float32
(~12 GB) that is an out-of-memory error on an 11 GB RTX 2080 Ti before training even starts.

This launcher builds the policy on the CPU instead (each rank needs ~12-19 GB of RAM while loading)
and then restores `device=cuda`. Under FSDP, Accelerate does not move the model itself; FSDP2's
`fully_shard` places only each rank's shard on its GPU. Training then runs on the GPUs as normal.
LeRobot itself is not modified.

Usage: torchrun --nproc_per_node=N scripts/vla_study/lerobot_train_fsdp.py <lerobot_train args>
"""

import functools
import logging
import os
import sys


def main() -> None:
    import lerobot.policies.factory as factory
    import lerobot.scripts.lerobot_train as lerobot_train

    original_make_policy = factory.make_policy

    @functools.wraps(original_make_policy)
    def make_policy_on_cpu(cfg, *args, **kwargs):
        if int(os.environ.get("WORLD_SIZE", "1")) <= 1:
            return original_make_policy(cfg, *args, **kwargs)
        wanted = cfg.device
        cfg.device = "cpu"
        try:
            policy = original_make_policy(cfg, *args, **kwargs)
        finally:
            cfg.device = wanted
        base = policy.get_base_model() if hasattr(policy, "get_base_model") else policy
        base.config.device = wanted
        logging.info("Policy built on CPU; FSDP will place one shard per GPU (device=%s).", wanted)
        return policy

    factory.make_policy = make_policy_on_cpu
    lerobot_train.make_policy = make_policy_on_cpu

    if os.environ.get("LEROBOT_MEMDEBUG") == "1":  # diagnostics: memory before the first step
        import torch

        original_update = lerobot_train.update_policy
        state = {"done": False}

        def update_policy_debug(train_metrics, policy, *args, **kwargs):
            if not state["done"]:
                state["done"] = True
                gb = torch.cuda.memory_allocated() / 2**30
                unsharded = []
                for name, p in policy.named_parameters():
                    if type(p.data).__name__ != "DTensor" and not hasattr(p, "device_mesh"):
                        unsharded.append((p.numel(), name, p.dtype, str(p.device), p.requires_grad))
                unsharded.sort(reverse=True)
                total = sum(n for n, *_ in unsharded)
                logging.warning("MEMDEBUG allocated before first step: %.2f GB; unsharded params: %.1fM", gb, total / 1e6)
                for n, name, dt, dev, rg in unsharded[:15]:
                    logging.warning("MEMDEBUG unsharded %.1fM %s %s %s grad=%s", n / 1e6, name, dt, dev, rg)
            return original_update(train_metrics, policy, *args, **kwargs)

        lerobot_train.update_policy = update_policy_debug
    sys.argv[0] = lerobot_train.__file__
    lerobot_train.main()


if __name__ == "__main__":
    main()
