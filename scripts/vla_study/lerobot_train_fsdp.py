"""Run lerobot_train under FSDP without first putting the whole model on every GPU.

LeRobot's `make_policy` ends with `policy.to(cfg.device)`, so under torchrun every rank first moves
the FULL model to its GPU and only later `accelerator.prepare` shards it. For GR00T N1.7 in float32
(~12 GB) that is an out-of-memory error on an 11 GB RTX 2080 Ti before training even starts.

This launcher builds the policy on the CPU instead (each rank needs ~12-19 GB of RAM while loading)
and then restores `device=cuda`. Under FSDP, Accelerate does not move the model itself; FSDP2's
`fully_shard` places only each rank's shard on its GPU. Training then runs on the GPUs as normal.
LeRobot itself is not modified.

The ranks build the policy ONE AFTER ANOTHER, not at the same time. Loading pi0.5 (3.6B, float32)
peaks at 32.7 GB RAM per process (measured 16 Dec 2026); 3 ranks at once = ~98 GB > the 96 GB WSL
limit, so Linux killed the run before the first checkpoint. Taking turns keeps the peak at about
one load plus the already-loaded models of the earlier ranks.

Usage: torchrun --nproc_per_node=N scripts/vla_study/lerobot_train_fsdp.py <lerobot_train args>
"""

import functools
import logging
import os
import sys


def _release_free_memory() -> None:
    """Hand the freed loading buffers (state dict copy) back to the OS so the next rank has room."""
    import ctypes
    import gc

    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:  # not glibc (e.g. Windows): nothing to trim
        pass


def _keep_pi05_images_on_their_device() -> None:
    """pi0.5 moves the camera images to `next(self.parameters()).device` (_preprocess_images).

    Under FSDP with CPU offload that first weight may still be an un-gathered shard on the CPU, so
    the images went to the CPU while the gathered vision weights were on the GPU (16 Dec 2026:
    "weight is on cuda:0, different from other tensors on cpu" in the vision patch_embedding).
    FSDP already put the batch on this rank's GPU; this keeps the images where they are.
    """
    try:
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    except ImportError:
        return
    import torch

    original = PI05Policy._preprocess_images

    @functools.wraps(original)
    def preprocess_on_input_device(self, batch):
        dev = next((v.device for k, v in batch.items() if "image" in k and torch.is_tensor(v)), None)
        if dev is None or dev.type != "cuda":
            return original(self, batch)
        marker = torch.empty(0, device=dev)
        self.parameters = lambda recurse=True: iter([marker])  # instance attribute shadows the method
        try:
            return original(self, batch)
        finally:
            del self.parameters

    PI05Policy._preprocess_images = preprocess_on_input_device


def _frozen_pi05_vlm_without_autograd() -> None:
    """With train_expert_only, run pi0.5's frozen VLM stream without recording it for backward.

    The joint layers concatenate VLM and action tokens, so autograd recorded the whole frozen 2B
    VLM forward (~1000 tokens x 18 layers): 9.6 GB of activations, OOM at batch 4 (16 Dec 2026).
    pi0.5 has switches for this (suppress_prefix_grads + knowledge_insulation) that its training
    never turns on. With the VLM frozen they change no gradient of a trainable weight: the VLM
    tokens only attend to VLM tokens, so nothing trainable feeds into them, and the forward values
    stay the same (see compute_layer_complete).
    """
    try:
        from lerobot.policies.pi05.modeling_pi05 import PaliGemmaWithExpertModel
    except ImportError:
        return
    import torch

    original = PaliGemmaWithExpertModel.forward

    @functools.wraps(original)
    def forward(self, *args, **kwargs):
        if getattr(self, "train_expert_only", False) and self.training and torch.is_grad_enabled():
            self.knowledge_insulation = True
            kwargs.setdefault("suppress_prefix_grads", True)
        return original(self, *args, **kwargs)

    PaliGemmaWithExpertModel.forward = forward


def _freeze_unused_pi05_expert_head(policy) -> None:
    """Freeze pi0.5's action-expert lm_head: it is never used, so it never gets a gradient.

    Adam then never creates state for it and the sharded optimizer checkpoint has no entry for it,
    while resume expects one for every trainable weight (16 Dec 2026: "Missing key in checkpoint
    state_dict: optimizer.state....gemma_expert.lm_head.weight.step"). Training is unchanged: a
    weight without a gradient is skipped by the optimizer either way (no update, no weight decay).
    """
    import torch

    model = getattr(policy, "model", None)
    expert = getattr(getattr(model, "paligemma_with_expert", None), "gemma_expert", None)
    head = getattr(expert, "lm_head", None)
    if isinstance(head, torch.nn.Module):
        head.requires_grad_(False)
        logging.info("pi0.5: froze the unused gemma_expert.lm_head (no gradient, no optimizer state).")


def main() -> None:
    import lerobot.policies.factory as factory
    import lerobot.scripts.lerobot_train as lerobot_train

    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        _keep_pi05_images_on_their_device()
        _frozen_pi05_vlm_without_autograd()

    original_make_policy = factory.make_policy

    @functools.wraps(original_make_policy)
    def make_policy_on_cpu(cfg, *args, **kwargs):
        if int(os.environ.get("WORLD_SIZE", "1")) <= 1:
            return original_make_policy(cfg, *args, **kwargs)
        import datetime

        import torch.distributed as dist

        rank, world = int(os.environ.get("RANK", "0")), int(os.environ["WORLD_SIZE"])
        # Own CPU (gloo) group with a long timeout: a rank may wait several minutes for its turn.
        turns = dist.new_group(backend="gloo", timeout=datetime.timedelta(hours=1))
        wanted = cfg.device
        cfg.device = "cpu"
        try:
            for turn in range(world):
                if turn == rank:
                    logging.info("Rank %d/%d: building the policy on CPU (one rank at a time).", rank, world)
                    policy = original_make_policy(cfg, *args, **kwargs)
                    _release_free_memory()
                dist.barrier(group=turns)
        finally:
            cfg.device = wanted
        dist.destroy_process_group(turns)
        base = policy.get_base_model() if hasattr(policy, "get_base_model") else policy
        base.config.device = wanted
        _freeze_unused_pi05_expert_head(base)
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
