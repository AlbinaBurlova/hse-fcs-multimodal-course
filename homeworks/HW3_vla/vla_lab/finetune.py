"""Part 5: reward-filtered flow matching (self-improvement on the policy's own successful rollouts).

We add LoRA adapters to the action expert's attention (q_proj, v_proj), train them together with
the small fp32 projections around the expert, and keep the 0.45B VLM frozen. The loss is SmolVLA's
ordinary flow-matching loss (``policy.forward``) on chunks the policy itself executed.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch
from torch import nn

from .policy import ACTION, ACTION_DIM, FP32_MODULES, VLA


class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B A x, with W frozen and A, B trained in fp32."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        if isinstance(r, bool) or not isinstance(r, Integral) or r < 1:
            raise ValueError("LoRA rank r must be a positive integer")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("LoRA alpha must be finite and positive")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = alpha / r

    @property
    def weight(self):  # SmolVLA reads q_proj.weight.dtype to cast its inputs
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        out = self.base(x)
        delta = (x.float() @ self.lora_A.t()) @ self.lora_B.t() * self.scale
        return out + delta.to(out.dtype)


def add_lora(vla: VLA, r: int = 8, alpha: float = 16.0, targets=("q_proj", "v_proj"), train_heads: bool = True):
    """Freeze everything, add LoRA to the expert attention, optionally unfreeze the fp32 heads."""
    if isinstance(r, bool) or not isinstance(r, Integral) or r < 1:
        raise ValueError("LoRA rank r must be a positive integer")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("LoRA alpha must be finite and positive")
    targets = tuple(targets)
    if len(set(targets)) != len(targets):
        raise ValueError("LoRA targets must not contain duplicates")
    projections = [(layer.self_attn, name, getattr(layer.self_attn, name))
                   for layer in vla.model.vlm_with_expert.lm_expert.layers for name in targets]
    for _, name, projection in projections:
        if isinstance(projection, LoRALinear):
            raise ValueError("LoRA is already installed; use temporary_lora for independent experiments")
        if not isinstance(projection, nn.Linear):
            raise TypeError(f"LoRA target {name!r} must be an nn.Linear")
    if not projections and not train_heads:
        raise ValueError("No trainable parameters were requested")
    policy = vla.policy
    for p in policy.parameters():
        p.requires_grad_(False)
    n_wrapped = 0
    for att, name, lin in projections:
        setattr(att, name, LoRALinear(lin, r, alpha))
        n_wrapped += 1
    if train_heads:
        for name in FP32_MODULES:
            if name == "state_proj":
                continue
            for p in getattr(vla.model, name).parameters():
                p.requires_grad_(True)
    params = [p for p in policy.parameters() if p.requires_grad]
    print(f"LoRA on {n_wrapped} expert projections; trainable params: {sum(p.numel() for p in params) / 1e6:.2f}M")
    return params


def trainable_state(vla: VLA) -> dict:
    """The trained tensors only (a few MB), to save as a checkpoint or restore later."""
    return {n: p.detach().cpu().clone() for n, p in vla.policy.named_parameters() if p.requires_grad}


def load_trainable_state(vla: VLA, state: dict) -> None:
    params = dict(vla.policy.named_parameters())
    expected = {n for n, p in params.items() if p.requires_grad}
    if set(state) != expected:
        raise ValueError("Checkpoint keys do not match the currently installed trainable adapters/heads")
    for n, v in state.items():
        if not torch.is_tensor(v) or v.shape != params[n].shape or not bool(torch.isfinite(v).all()):
            raise ValueError(f"Invalid checkpoint tensor {n!r}: shape or finite values do not match")
    with torch.no_grad():
        for n, v in state.items():
            params[n].copy_(v.to(params[n].device, params[n].dtype))


def weights_id(state: dict) -> str:
    """Hash tensor contents, independently of the checkpoint filename, device and dict order."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(raw.numpy())
    return digest.hexdigest()[:24]


def training_id(samples, settings: dict) -> str:
    """A checkpoint belongs to these inputs and settings, including a student's custom strategy."""
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())

    def add(value):
        # Array views, dictionary insertion order and pickle object sharing can change
        # on a save/load roundtrip even when all training values are identical.
        if isinstance(value, dict):
            digest.update(b"dict")
            for key in sorted(value):
                add(key)
                add(value[key])
        elif isinstance(value, (list, tuple)):
            digest.update(b"sequence")
            add(len(value))
            for item in value:
                add(item)
        elif isinstance(value, np.ndarray):
            arr = np.ascontiguousarray(value)
            digest.update(json.dumps(["array", arr.dtype.str, list(arr.shape)]).encode())
            digest.update(arr.tobytes())
        elif isinstance(value, np.generic):
            add(value.item())
        else:
            encoded = json.dumps(value, sort_keys=True, allow_nan=False).encode()
            digest.update(str(len(encoded)).encode() + b":" + encoded)

    for sample in samples:
        add(dict(obs=sample.obs, instruction=sample.instruction, target=sample.target,
                 is_pad=sample.is_pad, weight=sample.weight))
    return digest.hexdigest()[:24]


@contextmanager
def temporary_lora(vla: VLA, r: int = 8, alpha: float = 16.0):
    """Restore the base policy after training and evaluation, including on notebook interruption."""
    attention = [layer.self_attn for layer in vla.model.vlm_with_expert.lm_expert.layers]
    originals = [(att, name, getattr(att, name)) for att in attention for name in ("q_proj", "v_proj")]
    grad_flags = [(param, param.requires_grad) for param in vla.policy.parameters()]
    was_training = vla.policy.training
    heads = {name: {k: v.detach().cpu().clone() for k, v in getattr(vla.model, name).state_dict().items()}
             for name in FP32_MODULES if name != "state_proj"}
    try:
        yield add_lora(vla, r=r, alpha=alpha)
    finally:
        for att, name, projection in originals:
            setattr(att, name, projection)
        for name, state in heads.items():
            getattr(vla.model, name).load_state_dict(state)
        for param, flag in grad_flags:
            param.requires_grad_(flag)
        vla.policy.train(was_training)


@dataclass
class FTSample:
    """One fine-tuning example: an observation and the H actions that followed it."""

    obs: dict
    instruction: str
    target: np.ndarray  # (H, 7) normalized actions
    is_pad: np.ndarray  # (H,) True where the episode ended before H steps
    weight: float = 1.0


def episode_action_sequence(episode) -> np.ndarray:
    """All normalized actions the episode executed, (T, 7), rebuilt from its chunk records."""
    if not episode.chunks:
        raise ValueError("run the episode with keep_obs=True to fine-tune on it")
    return np.concatenate([c.executed_norm for c in episode.chunks], axis=0)


def chunk_targets(episode, chunk_size: int) -> list[FTSample]:
    """For every re-planning point t: target = actions[t : t + H], padded after the episode end."""
    seq = episode_action_sequence(episode)
    out = []
    for c in episode.chunks:
        tgt = seq[c.t : c.t + chunk_size]
        pad = np.zeros(chunk_size, dtype=bool)
        if len(tgt) < chunk_size:
            pad[len(tgt) :] = True
            tgt = np.concatenate([tgt, np.zeros((chunk_size - len(tgt), ACTION_DIM), np.float32)])
        out.append(FTSample(obs=c.obs, instruction=episode.instruction, target=tgt.astype(np.float32), is_pad=pad))
    return out


def _pad_token_id(vla: VLA) -> int:
    for step in getattr(vla.preprocessor, "steps", []):
        tok = getattr(step, "input_tokenizer", None)
        if tok is not None and tok.pad_token_id is not None:
            return int(tok.pad_token_id)
    return 0


def collate(vla: VLA, samples: list[FTSample]) -> dict:
    if not samples:
        raise ValueError("Cannot collate an empty list of fine-tuning samples")
    for sample in samples:
        if np.shape(sample.target) != (vla.chunk_size, ACTION_DIM) or np.shape(sample.is_pad) != (vla.chunk_size,):
            raise ValueError(f"Fine-tuning targets must have shapes ({vla.chunk_size}, {ACTION_DIM}) and ({vla.chunk_size},)")
        if np.asarray(sample.is_pad).dtype != np.bool_ or not np.isfinite(sample.target).all():
            raise ValueError("Fine-tuning targets must be finite and is_pad must be boolean")
        if np.asarray(sample.is_pad).all():
            raise ValueError("A fine-tuning sample must contain at least one valid action")
    parts = [vla.make_batch(s.obs, s.instruction) for s in samples]
    batch = {}
    for k, v in parts[0].items():
        if not torch.is_tensor(v):
            continue
        xs = [p[k] for p in parts]
        if v.dim() == 2 and len({x.shape[1] for x in xs}) > 1:
            # instructions of different tasks tokenize to different lengths ("longest" padding is per call):
            # right-pad to the longest, as the tokenizer itself would for one batch
            n = max(x.shape[1] for x in xs)
            fill = 0 if "mask" in k else _pad_token_id(vla)
            xs = [torch.nn.functional.pad(x, (0, n - x.shape[1]), value=fill) for x in xs]
        batch[k] = torch.cat(xs, dim=0)
    batch[ACTION] = torch.as_tensor(np.stack([s.target for s in samples]), device=vla.device)
    batch["action_is_pad"] = torch.as_tensor(np.stack([s.is_pad for s in samples]), device=vla.device)
    return batch


def finetune(
    vla: VLA,
    samples: list[FTSample],
    params,
    steps: int = 300,
    batch_size: int = 4,
    lr: float = 1e-4,
    seed: int = 0,
    log_every: int = 25,
) -> list[float]:
    """AdamW on the trainable params; samples are drawn proportionally to ``FTSample.weight``."""
    if not samples:
        raise ValueError("no fine-tuning samples: did any episode succeed?")
    for name, value in (("steps", steps), ("batch_size", batch_size), ("log_every", log_every)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")
    params = list(params)  # AdamW consumes an iterator; clipping must see the same parameters.
    if not params or any(not p.requires_grad for p in params):
        raise ValueError("params must contain trainable parameters")
    if len({id(p) for p in params}) != len(params):
        raise ValueError("params must not contain duplicate parameters")
    w = np.array([s.weight for s in samples], dtype=np.float64)
    if not np.isfinite(w).all() or (w < 0).any() or not np.isfinite(w.sum()) or w.sum() <= 0:
        raise ValueError("sample weights must be finite, nonnegative, and have a positive sum")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = w / w.sum()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    use_scaler = vla.dtype == "fp16" and vla.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    losses, t0 = [], time.time()
    overflows = 0
    was_training = vla.policy.training
    vla.policy.train()
    try:
        while len(losses) < steps:
            opt.zero_grad(set_to_none=True)
            idx = rng.choice(len(samples), size=batch_size, p=w)
            batch = collate(vla, [samples[i] for i in idx])
            loss, _ = vla.policy.forward(batch)
            value = float(loss.detach())
            if not math.isfinite(value):
                raise FloatingPointError(f"Non-finite flow-matching loss after {len(losses)} updates: {value}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            # GradScaler handles FP16 overflows by skipping/retrying. Other dtypes must
            # fail before a non-finite gradient can corrupt the checkpoint.
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=not use_scaler)
            previous_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            # On FP16 overflow GradScaler skips optimizer.step(). The budget counts actual updates.
            if scaler.get_scale() < previous_scale:
                overflows += 1
                if overflows > 32:
                    raise FloatingPointError("Repeated FP16 gradient overflow prevented an optimizer update")
                continue
            overflows = 0
            losses.append(value)
            step = len(losses)
            if step % log_every == 0 or step == 1:
                print(f"step {step:4d}  loss {np.mean(losses[-log_every:]):.4f}  ({time.time() - t0:.0f}s)")
    finally:
        vla.policy.train(was_training)
    return losses
