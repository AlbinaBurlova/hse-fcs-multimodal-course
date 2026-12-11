"""SmolVLA wrapper: loading in FP16 for a T4, our own flow sampler, ablations, attention.

We do not use ``policy.select_action``: it hides the flow integration. Instead we re-implement
``VLAFlowMatching.sample_actions`` (lerobot 0.6.1) step by step, which lets us inject noise at a
chosen step, keep the intermediate x_t and record the action expert's attention.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from .flow import FlowSample, integrate

POLICY_REPO = "HuggingFaceVLA/smolvla_libero"
ACTION_DIM = 7
IMAGE_KEYS = ("observation.images.image", "observation.images.image2")  # agentview, wrist
CAMERA_NAMES = {"observation.images.image": "scene", "observation.images.image2": "wrist"}
OBS_STATE = "observation.state"
LANG_TOKENS = "observation.language.tokens"
LANG_MASK = "observation.language.attention_mask"
ACTION = "action"

# Small fp32 modules around the expert. They must stay fp32: SmolVLA casts the expert output to
# fp32 before action_out_proj and feeds fp32 noisy actions into action_in_proj.
FP32_MODULES = ("state_proj", "action_in_proj", "action_out_proj", "action_time_mlp_in", "action_time_mlp_out")


def _batchify(x):
    if isinstance(x, dict):
        return {k: _batchify(v) for k, v in x.items()}
    return np.asarray(x)[None]


@dataclass
class PrefixLayout:
    """Where each modality sits among the prefix tokens the action expert attends to."""

    segments: dict[str, tuple[int, int]] = field(default_factory=dict)  # name -> [start, end)
    image_grid: int = 0  # image tokens form a grid x grid square
    text_tokens: list[str] = field(default_factory=list)


class VLA:
    """SmolVLA + LeRobot processors, ready for LIBERO observations."""

    def __init__(self, policy, preprocessor, postprocessor, env_preprocessor, env_postprocessor, device, dtype):
        self.policy = policy
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.env_preprocessor = env_preprocessor
        self.env_postprocessor = env_postprocessor
        self.device = torch.device(device)
        self.dtype = dtype
        self._attn = None  # list collecting attention maps while recording
        self._n_img_tokens = None
        for p in policy.parameters():  # inference by default; finetune.add_lora unfreezes what it trains
            p.requires_grad_(False)
        self._patch_attention()

    # ------------------------------------------------------------------ config
    @property
    def model(self):
        return self.policy.model

    @property
    def config(self):
        return self.policy.config

    @property
    def chunk_size(self) -> int:
        return self.config.chunk_size

    @property
    def tokenizer(self):
        return self.model.vlm_with_expert.processor.tokenizer

    # ------------------------------------------------------------------ batches
    def make_batch(self, obs: dict, instruction: str) -> dict:
        """Raw LiberoEnv observation (no batch dim) + instruction -> policy-ready batch."""
        from lerobot.envs.utils import preprocess_observation

        batch = preprocess_observation(_batchify(obs))
        batch["task"] = [instruction]
        batch = self.env_preprocessor(batch)
        return self.preprocessor(batch)

    def unnormalize(self, chunk_norm: Tensor) -> np.ndarray:
        """(B, H, 7) normalized actions -> (B, H, 7) env actions (numpy, float32)."""
        b, h, d = chunk_norm.shape
        out = self.postprocessor(chunk_norm.reshape(b * h, d).float())
        out = self.env_postprocessor({ACTION: out})[ACTION]
        return out.reshape(b, h, d).cpu().numpy().astype(np.float32)

    # ------------------------------------------------------------------ flow
    def velocity_fn(self, batch: dict, grad: bool = False):
        """Run the VLM prefix once (KV cache) and return v(x, t) for the action expert.

        With ``grad=True`` the expert part keeps the autograd graph (for PPO-style updates).
        """
        with torch.no_grad():  # the VLM prefix is frozen in this lab
            return self._velocity_fn(batch, grad)

    def _velocity_fn(self, batch: dict, grad: bool = False):
        from lerobot.policies.common.vla_utils import make_att_2d_masks

        policy, m = self.policy, self.model
        if not m.config.use_cache:
            raise RuntimeError("This sampler relies on the prefix KV cache (config.use_cache=True).")
        images, img_masks = policy.prepare_images(batch)
        state = policy.prepare_state(batch)
        prefix_embs, prefix_pad, prefix_att = m.embed_prefix(
            images, img_masks, batch[LANG_TOKENS], batch[LANG_MASK], state=state
        )
        att2d = make_att_2d_masks(prefix_pad, prefix_att)
        pos = torch.cumsum(prefix_pad, dim=1) - 1
        _, kv = m.vlm_with_expert.forward(
            attention_mask=att2d,
            position_ids=pos,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        bsize = state.shape[0]

        def velocity(x: Tensor, t: float) -> Tensor:
            tt = torch.full((bsize,), float(t), dtype=torch.float32, device=x.device)
            with torch.set_grad_enabled(grad):
                return m.denoise_step(prefix_pad_masks=prefix_pad, past_key_values=kv, x_t=x, timestep=tt)

        return velocity

    def initial_noise(self, batch_size: int = 1, generator: torch.Generator | None = None) -> Tensor:
        shape = (batch_size, self.chunk_size, self.config.max_action_dim)
        return torch.randn(shape, generator=generator, device=self.device, dtype=torch.float32)

    def action_mask(self, n_exec: int | None = None) -> Tensor:
        """Bool mask (1, H, max_action_dim): real action dims, optionally only the executed steps."""
        n_exec = self.chunk_size if n_exec is None else n_exec
        if isinstance(n_exec, bool) or not isinstance(n_exec, Integral) or not 1 <= n_exec <= self.chunk_size:
            raise ValueError(f"n_exec must be an integer in [1, {self.chunk_size}], got {n_exec!r}")
        mask = torch.zeros(1, self.chunk_size, self.config.max_action_dim, dtype=torch.bool, device=self.device)
        mask[:, :n_exec, :ACTION_DIM] = True
        return mask

    @torch.no_grad()
    def sample_chunk(
        self,
        batch: dict,
        num_steps: int = 10,
        *,
        noise: Tensor | None = None,
        noise_step=None,
        sigma: float = 0.0,
        n_exec: int | None = None,
        step_fn=None,
        log_prob_fn=None,
        generator: torch.Generator | None = None,
        exploration_generator: torch.Generator | None = None,
        record_trajectory: bool = False,
    ) -> FlowSample:
        """Sample one action chunk; returns normalized actions padded to max_action_dim."""
        velocity = self._velocity_fn(batch)
        if noise is None:
            noise = self.initial_noise(batch[OBS_STATE].shape[0], generator)
        return integrate(
            velocity,
            noise,
            num_steps,
            noise_step=noise_step,
            sigma=sigma,
            noise_mask=self.action_mask(n_exec),
            step_fn=step_fn,
            log_prob_fn=log_prob_fn,
            generator=exploration_generator if exploration_generator is not None else generator,
            record_trajectory=record_trajectory,
        )

    # ------------------------------------------------------------------ attention
    def _patch_attention(self):
        """Wrap SmolVLM-with-expert eager attention so we can keep the softmax probabilities."""
        vwe = self.model.vlm_with_expert
        chunk = self.chunk_size
        vla = self

        def eager_attention_forward(attention_mask, batch_size, head_dim, query_states, key_states, value_states):
            # Same maths as SmolVLMWithExpertModel.eager_attention_forward (lerobot 0.6.1).
            n_heads, n_kv = vwe.num_attention_heads, vwe.num_key_value_heads
            groups = n_heads // n_kv
            seq = key_states.shape[1]
            k = key_states[:, :, :, None, :].expand(batch_size, seq, n_kv, groups, head_dim)
            k = k.reshape(batch_size, seq, n_kv * groups, head_dim)
            v = value_states[:, :, :, None, :].expand(batch_size, seq, n_kv, groups, head_dim)
            v = v.reshape(batch_size, seq, n_kv * groups, head_dim)
            q = query_states.to(torch.float32).transpose(1, 2)
            k = k.to(torch.float32).transpose(1, 2)
            w = torch.matmul(q, k.transpose(2, 3)) * head_dim**-0.5
            w = torch.where(attention_mask[:, None, :, :], w, torch.finfo(w.dtype).min)
            probs = nn.functional.softmax(w, dim=-1)
            if vla._attn is not None and q.shape[2] == chunk:
                # expert queries during denoising: average heads and the 50 action tokens
                vla._attn.append(probs.mean(dim=(1, 2)).detach().float().cpu())
            probs = probs.to(dtype=v.dtype)
            out = torch.matmul(probs, v.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
            return out.reshape(batch_size, -1, n_kv * groups * head_dim)

        vwe.eager_attention_forward = eager_attention_forward

    def prefix_layout(self, batch: dict) -> PrefixLayout:
        if self._n_img_tokens is None:
            images, _ = self.policy.prepare_images(batch)
            with torch.no_grad():
                self._n_img_tokens = self.model.vlm_with_expert.embed_image(images[0]).shape[1]
        special = bool(self.config.add_image_special_tokens)
        layout, pos = PrefixLayout(image_grid=int(round(self._n_img_tokens**0.5))), 0
        for key in IMAGE_KEYS:
            pos += 2 if special else 0
            layout.segments[CAMERA_NAMES[key]] = (pos, pos + self._n_img_tokens)
            pos += self._n_img_tokens + (1 if special else 0)
        n_lang = batch[LANG_TOKENS].shape[1]
        layout.segments["text"] = (pos, pos + n_lang)
        layout.segments["state"] = (pos + n_lang, pos + n_lang + 1)
        ids = batch[LANG_TOKENS][0][batch[LANG_MASK][0].bool()].tolist()
        layout.text_tokens = self.tokenizer.convert_ids_to_tokens(ids)
        return layout

    @contextmanager
    def record_attention(self):
        """Inside the block every denoising step appends a (B, n_keys) attention row per layer."""
        self._attn = []
        try:
            yield self._attn
        finally:
            self._attn = None

    def attention_to_prefix(self, rows: list[Tensor], layout: PrefixLayout) -> dict[str, np.ndarray]:
        """Average recorded rows over layers/steps and split them by modality (batch element 0)."""
        end = max(e for _, e in layout.segments.values())
        att = torch.stack([r[0, :end] for r in rows]).mean(0).numpy()
        out = {name: att[s:e] for name, (s, e) in layout.segments.items()}
        out["text"] = out["text"][: len(layout.text_tokens)]
        g = layout.image_grid
        for cam in CAMERA_NAMES.values():
            out[cam] = out[cam].reshape(g, g)
        return out

    def model_image(self, batch: dict, key: str = IMAGE_KEYS[0]) -> np.ndarray:
        """Show the actual vision-encoder input after resizing/padding, mapped back to display RGB."""
        present = [k for k in self.config.image_features if k in batch]
        images, _ = self.policy.prepare_images(batch)
        img = images[present.index(key)][0].detach().float().clamp(-1, 1)
        return ((img + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()


def ablate(batch: dict, drop: str | None) -> dict:
    """Hide one modality from the policy: 'scene', 'wrist', 'state' or 'text' (None = no-op).

    Cameras and text are removed through attention masks (the tokens become padding), the
    state is replaced by its dataset mean (0 after MEAN_STD normalisation).
    """
    if drop is None:
        return batch
    batch = dict(batch)
    if drop in ("scene", "wrist"):
        key = IMAGE_KEYS[0] if drop == "scene" else IMAGE_KEYS[1]
        bsize = batch[key].shape[0]
        batch[f"{key}_padding_mask"] = torch.zeros(bsize, dtype=torch.bool, device=batch[key].device)
    elif drop == "state":
        batch[OBS_STATE] = torch.zeros_like(batch[OBS_STATE])
    elif drop == "text":
        batch[LANG_MASK] = torch.zeros_like(batch[LANG_MASK])
    else:
        raise ValueError(f"unknown modality {drop!r}")
    return batch


def cast_policy(policy, dtype: str):
    """'fp16' (T4 default), 'fp32' or 'bf16' (Ampere+). Projections around the expert stay fp32."""
    torch_dtype = {"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}[dtype]
    policy.to(torch_dtype)
    for name in FP32_MODULES:
        getattr(policy.model, name).to(torch.float32)
    return policy


def load_vla(
    repo: str = POLICY_REPO,
    device: str | None = None,
    dtype: str = "fp16",
    num_steps: int = 10,
    suite: str = "libero_spatial",
    *,
    revision: str | None = None,
    vlm_revision: str | None = None,
) -> VLA:
    """Load one resolved snapshot of the policy and one of its VLM/tokenizer.

    Pass the immutable Hub revisions from ``lab_config.json`` for the course run.
    Config, policy weights and normalization statistics always come from the same
    snapshot, even when a caller explicitly chooses a moving branch.
    """
    from huggingface_hub import snapshot_download
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    if dtype not in {"fp16", "fp32", "bf16"}:
        raise ValueError("dtype must be 'fp16', 'fp32' or 'bf16'")
    if isinstance(num_steps, bool) or not isinstance(num_steps, Integral) or num_steps < 1:
        raise ValueError("num_steps must be a positive integer")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    # Restrict downloads to runtime files: do not pull alternative ONNX exports.
    patterns = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"]
    policy_path = str(Path(repo).resolve()) if Path(repo).is_dir() else snapshot_download(
        repo_id=repo, revision=revision, allow_patterns=patterns,
    )
    cfg = PreTrainedConfig.from_pretrained(policy_path)
    cfg.device = device
    cfg.num_steps = num_steps
    vlm_repo = cfg.vlm_model_name
    vlm_path = str(Path(vlm_repo).resolve()) if Path(vlm_repo).is_dir() else snapshot_download(
        repo_id=vlm_repo, revision=vlm_revision, allow_patterns=patterns,
    )
    cfg.vlm_model_name = vlm_path
    policy = SmolVLAPolicy.from_pretrained(policy_path, config=cfg)
    cast_policy(policy, dtype)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=policy_path,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "tokenizer_processor": {"tokenizer_name": vlm_path},
        },
    )
    env_pre, env_post = LiberoEnvConfig(task=suite).get_env_processors()
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"Loaded {repo}: {n_params / 1e6:.0f}M params, {dtype} on {device} in {time.time() - t0:.0f}s")
    vla = VLA(policy, pre, post, env_pre, env_post, device, dtype)
    vla.policy_repo, vla.vlm_repo = repo, vlm_repo
    vla.policy_revision = Path(policy_path).name if Path(policy_path).parent.name == "snapshots" else revision
    vla.vlm_revision = Path(vlm_path).name if Path(vlm_path).parent.name == "snapshots" else vlm_revision
    return vla
