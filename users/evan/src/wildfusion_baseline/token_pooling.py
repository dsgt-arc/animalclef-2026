from __future__ import annotations

from typing import Callable, Iterable, Tuple, cast

import torch

from .config import DINOV2_EXTRACTORS, DINOV2_REG4_EXTRACTORS, DINOV3_MODELS, LOCAL_EXTRACTORS
from .utils import canonical_extractor

TOKEN_SOURCE_OPTIONS = (
    "auto",
    "cls",
    "cls-meanpatch",
    "cls-reg",
    "cls-reg-meanpatch",
    "prefix",
    "prefix-meanpatch",
    "patch",
    "patch-reg",
    "reg",
    "all",
)
TOKEN_REDUCE_OPTIONS = ("auto", "avg", "max", "avgmax", "first")

_DEFAULT_REDUCE = {
    "cls": "first",
    "cls-meanpatch": "avg",
    "cls-reg": "avg",
    "cls-reg-meanpatch": "avg",
    "patch": "avg",
    "patch-reg": "avg",
    "reg": "avg",
    "prefix": "avg",
    "prefix-meanpatch": "avg",
    "all": "avg",
}


def resolve_token_pooling(token_source: str | None, token_reduce: str | None) -> Tuple[str, str]:
    source = (token_source or "auto").strip().lower()
    if source == "patch+reg":
        source = "patch-reg"
    reduce = (token_reduce or "auto").strip().lower()

    if source not in TOKEN_SOURCE_OPTIONS:
        valid = ", ".join(TOKEN_SOURCE_OPTIONS)
        raise ValueError(f"Unknown token source '{token_source}'. Valid options: {valid}.")
    if reduce not in TOKEN_REDUCE_OPTIONS:
        valid = ", ".join(TOKEN_REDUCE_OPTIONS)
        raise ValueError(f"Unknown token reduce '{token_reduce}'. Valid options: {valid}.")
    if source == "auto":
        if reduce != "auto":
            raise ValueError("token-reduce requires an explicit token-source (not 'auto').")
        return source, reduce
    if reduce == "auto":
        reduce = _DEFAULT_REDUCE.get(source, "avg")
    return source, reduce


def token_pooling_suffix(token_source: str | None, token_reduce: str | None) -> str:
    source, reduce = resolve_token_pooling(token_source, token_reduce)
    if source == "auto" and reduce == "auto":
        return ""
    return f"_tok-{source}-{reduce}"


def validate_token_pooling_for_extractor(
    extractor_name: str,
    token_source: str | None,
    token_reduce: str | None,
) -> Tuple[str, str]:
    source, reduce = resolve_token_pooling(token_source, token_reduce)
    if source == "auto":
        return source, reduce

    canonical = canonical_extractor(extractor_name)
    if canonical in LOCAL_EXTRACTORS:
        raise ValueError("Token pooling is only supported for global extractors.")

    supported = set(DINOV2_EXTRACTORS) | set(DINOV2_REG4_EXTRACTORS) | set(DINOV3_MODELS.keys())
    if canonical not in supported:
        raise ValueError(
            "Token pooling is only supported for DINOv2/DINOv3 extractors. "
            f"Received '{canonical}'."
        )

    needs_registers = {"reg", "patch-reg", "cls-reg", "cls-reg-meanpatch"}
    if source in needs_registers and canonical not in set(DINOV2_REG4_EXTRACTORS) | set(DINOV3_MODELS.keys()):
        raise ValueError(f"Extractor '{canonical}' does not include register tokens.")

    return source, reduce


def validate_token_pooling_for_extractors(
    extractor_names: Iterable[str],
    token_source: str | None,
    token_reduce: str | None,
) -> Tuple[str, str]:
    source, reduce = resolve_token_pooling(token_source, token_reduce)
    if source == "auto":
        return source, reduce

    had_global = False
    for extractor_name in extractor_names:
        canonical = canonical_extractor(extractor_name)
        if canonical in LOCAL_EXTRACTORS:
            continue
        had_global = True
        validate_token_pooling_for_extractor(canonical, source, reduce)

    if not had_global:
        raise ValueError("Token pooling requires at least one global extractor.")

    return source, reduce


def _num_reg_tokens(model: torch.nn.Module) -> int:
    num_reg = getattr(model, "num_reg_tokens", None)
    if num_reg is None:
        reg_token = getattr(model, "reg_token", None)
        if reg_token is not None:
            num_reg = reg_token.shape[1]
    return int(num_reg or 0)


def _num_prefix_tokens(model: torch.nn.Module) -> int:
    num_prefix = getattr(model, "num_prefix_tokens", None)
    if num_prefix is None:
        num_prefix = 0
        if getattr(model, "has_class_token", False) or getattr(model, "cls_token", None) is not None:
            num_prefix += 1
        num_prefix += _num_reg_tokens(model)
    return int(num_prefix or 0)


def _select_tokens(tokens: torch.Tensor, model: torch.nn.Module, source: str) -> torch.Tensor:
    num_reg = _num_reg_tokens(model)
    num_prefix = _num_prefix_tokens(model)
    num_cls = max(num_prefix - num_reg, 0)

    if source == "all":
        return tokens
    if source == "patch":
        return tokens[:, num_prefix:]
    if source == "patch-reg":
        if num_reg <= 0:
            raise ValueError("Model does not expose register tokens.")
        reg_tokens = tokens[:, num_cls : num_cls + num_reg]
        patch_tokens = tokens[:, num_prefix:]
        return torch.cat([reg_tokens, patch_tokens], dim=1)
    if source == "cls-meanpatch":
        if num_cls <= 0:
            raise ValueError("Model does not expose a class token.")
        patch_tokens = tokens[:, num_prefix:]
        if patch_tokens.shape[1] == 0:
            raise ValueError("Model does not expose patch tokens.")
        mean_patch = patch_tokens.mean(dim=1, keepdim=True)
        cls_token = tokens[:, :1]
        return torch.cat([cls_token, mean_patch], dim=1)
    if source == "cls-reg":
        if num_reg <= 0:
            raise ValueError("Model does not expose register tokens.")
        return tokens[:, :num_prefix]
    if source == "cls-reg-meanpatch":
        if num_reg <= 0:
            raise ValueError("Model does not expose register tokens.")
        patch_tokens = tokens[:, num_prefix:]
        if patch_tokens.shape[1] == 0:
            raise ValueError("Model does not expose patch tokens.")
        mean_patch = patch_tokens.mean(dim=1, keepdim=True)
        prefix_tokens = tokens[:, :num_prefix]
        return torch.cat([prefix_tokens, mean_patch], dim=1)
    if source == "prefix":
        if num_prefix <= 0:
            raise ValueError("Model does not expose prefix tokens.")
        return tokens[:, :num_prefix]
    if source == "prefix-meanpatch":
        if num_prefix <= 0:
            raise ValueError("Model does not expose prefix tokens.")
        patch_tokens = tokens[:, num_prefix:]
        if patch_tokens.shape[1] == 0:
            raise ValueError("Model does not expose patch tokens.")
        mean_patch = patch_tokens.mean(dim=1, keepdim=True)
        prefix_tokens = tokens[:, :num_prefix]
        return torch.cat([prefix_tokens, mean_patch], dim=1)
    if source == "cls":
        if num_cls <= 0:
            raise ValueError("Model does not expose a class token.")
        return tokens[:, :1]
    if source == "reg":
        if num_reg <= 0:
            raise ValueError("Model does not expose register tokens.")
        return tokens[:, num_cls : num_cls + num_reg]
    raise ValueError(f"Unknown token source '{source}'.")


def _reduce_tokens(tokens: torch.Tensor, reduce: str) -> torch.Tensor:
    if reduce == "first":
        return tokens[:, 0]
    if reduce == "avg":
        return tokens.mean(dim=1)
    if reduce == "max":
        return tokens.amax(dim=1)
    if reduce == "avgmax":
        return 0.5 * (tokens.mean(dim=1) + tokens.amax(dim=1))
    raise ValueError(f"Unknown token reduce '{reduce}'.")


class TokenPooler(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, token_source: str, token_reduce: str):
        super().__init__()
        self.model = model
        self.token_source = token_source
        self.token_reduce = token_reduce

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        if self.token_source == "auto" and self.token_reduce == "auto":
            return self.model(x)
        forward_features = getattr(self.model, "forward_features", None)
        if not callable(forward_features):
            raise ValueError("Token pooling requires a model with forward_features.")
        tokens = cast(Callable[[torch.Tensor], torch.Tensor], forward_features)(x)
        if isinstance(tokens, (tuple, list)):
            tokens = tokens[0]
        if not isinstance(tokens, torch.Tensor) or tokens.ndim != 3:
            raise ValueError("Token pooling expected a 3D token tensor from forward_features.")
        selected = _select_tokens(tokens, self.model, self.token_source)
        return _reduce_tokens(selected, self.token_reduce)


def apply_token_pooling(
    model: torch.nn.Module,
    extractor_name: str,
    token_source: str | None,
    token_reduce: str | None,
) -> Tuple[torch.nn.Module, str, str]:
    source, reduce = validate_token_pooling_for_extractor(extractor_name, token_source, token_reduce)
    if source == "auto" and reduce == "auto":
        return model, source, reduce
    return TokenPooler(model, source, reduce), source, reduce
