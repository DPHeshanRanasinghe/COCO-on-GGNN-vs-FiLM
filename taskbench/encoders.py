"""Frozen vision-language encoder adapters and immutability verification helpers.

Zero import-time side effects: neither `torch`, `open_clip`, `numpy`, nor `PIL`
is imported until a function or encoder class is actually invoked.
"""

from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence


def _tensor_raw_bytes(tensor: Any) -> bytes:
    """Return deterministic raw bytes for any PyTorch tensor dtype (including bfloat16)."""
    import torch

    t = tensor.detach().cpu().contiguous()
    if t.numel() == 0:
        return b""
    return t.reshape(-1).view(torch.uint8).numpy().tobytes()


def compute_module_weights_sha256(module: Any) -> str:
    """Compute a deterministic SHA-256 digest over all parameters and buffers of `module`.

    Hashes sorted `(kind, name, shape, dtype, raw_bytes)` entries across
    `named_parameters()` and `named_buffers()` so any parameter or buffer
    mutation changes the digest deterministically.
    """
    import torch.nn as nn

    if not isinstance(module, nn.Module):
        raise TypeError(f"Expected torch.nn.Module, got {type(module).__name__}")

    entries: list[tuple[str, str, Any]] = []
    for name, param in module.named_parameters():
        entries.append(("param", name, param))
    for name, buf in module.named_buffers():
        entries.append(("buffer", name, buf))
    entries.sort(key=lambda item: (item[0], item[1]))

    h = hashlib.sha256()
    for kind, name, tensor in entries:
        raw = _tensor_raw_bytes(tensor)
        header = (
            f"{kind}:{name}:shape={tuple(tensor.shape)}:"
            f"dtype={tensor.dtype}:nbytes={len(raw)}\n"
        ).encode("utf-8")
        h.update(header)
        h.update(raw)
    return h.hexdigest()


def assert_module_frozen(module: Any) -> None:
    """Assert every parameter in `module` has `requires_grad == False` and `grad is None`."""
    import torch.nn as nn

    if not isinstance(module, nn.Module):
        raise TypeError(f"Expected torch.nn.Module, got {type(module).__name__}")

    for name, param in module.named_parameters():
        if param.requires_grad:
            raise RuntimeError(
                f"Module parameter {name!r} has requires_grad=True; encoder must stay frozen"
            )
        if param.grad is not None:
            raise RuntimeError(
                f"Module parameter {name!r} has non-None grad; encoder must stay frozen"
            )


class FrozenOpenCLIPEncoder:
    """Frozen OpenCLIP vision-language encoder adapter (default: MobileCLIP-S1 / datacompdr).

    Lazily imports `torch` and `open_clip` inside `__init__`, freezes all model
    parameters, computes `weights_sha256`, and validates embedding dimension.
    """

    def __init__(
        self,
        model_name: str = "MobileCLIP-S1",
        pretrained: str = "datacompdr",
        device: str = "cpu",
        expected_dim: int = 512,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if not isinstance(pretrained, str) or not pretrained.strip():
            raise ValueError("pretrained must be a non-empty string")
        if isinstance(expected_dim, bool) or not isinstance(expected_dim, int) or expected_dim <= 0:
            raise ValueError(f"expected_dim must be a positive int, got {expected_dim!r}")

        import torch

        try:
            import open_clip
        except ImportError as exc:
            raise ImportError(
                "open_clip is required for FrozenOpenCLIPEncoder. "
                "Install `open-clip-torch` using a torch version constraint file "
                "so the preinstalled PyTorch/CUDA build is not replaced."
            ) from exc

        target_device = torch.device(device)
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        tokenizer = open_clip.get_tokenizer(model_name)

        model.eval().to(target_device)
        for param in model.parameters():
            param.requires_grad = False
        assert_module_frozen(model)

        with torch.no_grad():
            probe_tokens = tokenizer(["probe"]).to(target_device)
            probe_feat = model.encode_text(probe_tokens)
        if probe_feat.ndim != 2 or probe_feat.size(1) != expected_dim:
            raise ValueError(
                f"Encoder {model_name!r} ({pretrained!r}) returned text feature shape "
                f"{tuple(probe_feat.shape)}, expected (*, {expected_dim})"
            )

        self.model_name = model_name
        self.pretrained = pretrained
        self.feature_dim = int(expected_dim)
        self.device = target_device
        self.model = model
        self.module = model
        self.preprocess = preprocess
        self.tokenizer = tokenizer
        self.weights_sha256 = compute_module_weights_sha256(model)

    def encode_text_prompts(self, prompts: Mapping[Any, str]) -> dict[Any, Any]:
        """Encode a mapping of `{task_id: prompt}` into L2-normalized `[D]` float32 tensors."""
        import torch
        from .models import l2_normalize

        if not isinstance(prompts, Mapping):
            raise ValueError("prompts must be a mapping")

        encoded: dict[Any, Any] = {}
        with torch.no_grad():
            for key, text in prompts.items():
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Prompt for key {key!r} must be a non-empty string")
                tokens = self.tokenizer([text]).to(self.device)
                feat = self.model.encode_text(tokens).to(dtype=torch.float32)
                feat = l2_normalize(feat).squeeze(0)
                encoded[key] = feat
        return encoded

    def encode_crops(self, crops: Sequence[Any]) -> Any:
        """Encode a sequence of PIL image crops into `[N, D]` L2-normalized float32 tensors."""
        import torch
        from .models import l2_normalize

        if len(crops) == 0:
            return torch.zeros((0, self.feature_dim), dtype=torch.float32, device=self.device)

        batch = torch.stack([self.preprocess(crop) for crop in crops], dim=0).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_image(batch).to(dtype=torch.float32)
            return l2_normalize(feats)


class DeterministicStubEncoder:
    """Pure PyTorch + PIL deterministic frozen encoder stub for offline CPU tests.

    Zero network downloads and zero `open_clip` dependency. Uses a real frozen
    `nn.Module` projection (`requires_grad=False`) so `compute_module_weights_sha256`
    and `assert_module_frozen` verify real PyTorch parameter immutability.
    """

    _GRID_SIZE = 8
    _INPUT_DIM = _GRID_SIZE * _GRID_SIZE * 3

    def __init__(
        self,
        *,
        feature_dim: int = 512,
        device: str = "cpu",
        seed: int = 0,
        model_name: str = "MobileCLIP-S1",
        pretrained: str = "stub_deterministic",
    ) -> None:
        if isinstance(feature_dim, bool) or not isinstance(feature_dim, int) or feature_dim <= 0:
            raise ValueError(f"feature_dim must be a positive int, got {feature_dim!r}")

        import torch
        import torch.nn as nn

        target_device = torch.device(device)

        # Fork global CPU RNG so constructing nn.Linear never perturbs caller RNG state.
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))

        with torch.random.fork_rng(devices=[]):
            proj = nn.Linear(self._INPUT_DIM, feature_dim, bias=True)
        with torch.no_grad():
            proj.weight.copy_(
                torch.randn(proj.weight.shape, generator=gen, dtype=torch.float32)
                * (1.0 / (self._INPUT_DIM ** 0.5))
            )
            proj.bias.copy_(
                torch.randn(proj.bias.shape, generator=gen, dtype=torch.float32) * 0.05
            )

        module = nn.Sequential(proj).eval().to(target_device)
        for param in module.parameters():
            param.requires_grad = False
        assert_module_frozen(module)

        self.model_name = model_name
        self.pretrained = pretrained
        self.feature_dim = int(feature_dim)
        self.device = target_device
        self.model = module
        self.module = module
        self.weights_sha256 = compute_module_weights_sha256(module)

    def encode_text_prompts(self, prompts: Mapping[Any, str]) -> dict[Any, Any]:
        """Deterministically hash each prompt into an L2-normalized `[D]` float32 tensor."""
        import torch
        from .models import l2_normalize

        if not isinstance(prompts, Mapping):
            raise ValueError("prompts must be a mapping")

        encoded: dict[Any, Any] = {}
        with torch.no_grad():
            for key, text in prompts.items():
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Prompt for key {key!r} must be a non-empty string")
                digest = hashlib.sha256(text.encode("utf-8")).digest()
                prompt_seed = int.from_bytes(digest[:8], byteorder="little", signed=False) % (2**63 - 1)
                gen = torch.Generator(device="cpu")
                gen.manual_seed(prompt_seed)
                vec = torch.randn(self.feature_dim, generator=gen, dtype=torch.float32)
                encoded[key] = l2_normalize(vec).to(self.device)
        return encoded

    def encode_crops(self, crops: Sequence[Any]) -> Any:
        """Deterministically project resized 8x8 RGB PIL crops through the frozen linear layer."""
        import torch
        from PIL import Image
        from .models import l2_normalize

        if len(crops) == 0:
            return torch.zeros((0, self.feature_dim), dtype=torch.float32, device=self.device)

        resample = getattr(Image, "Resampling", Image).BILINEAR
        rows = []
        for crop in crops:
            rgb = crop.convert("RGB").resize((self._GRID_SIZE, self._GRID_SIZE), resample)
            raw_bytes = rgb.tobytes()
            vec = torch.tensor(list(raw_bytes), dtype=torch.float32) / 255.0
            rows.append(vec)

        batch = torch.stack(rows, dim=0).to(self.device)
        with torch.no_grad():
            feats = self.module(batch).to(dtype=torch.float32)
            return l2_normalize(feats)
