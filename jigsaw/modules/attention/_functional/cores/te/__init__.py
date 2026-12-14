"""TransformerEngine attention cores, picked by GPU architecture.

:mod:`.cudnn` (TE's fused kernels) on sm90+, :mod:`.flash` (``flash_attn``) on
sm80-89; see :func:`select_core`. Both implement the core contract in :mod:`..`.
Set ``JIGSAW_TE_CORE=cudnn|flash|cudnn_fp8|dpa_fp8`` to override the choice.
``cudnn_fp8`` (:mod:`.cudnn_fp8`) is the cuDNN core with FP8 attention GEMMs, serves
the ring, Ulysses and plain paths, and is only ever picked this way. ``dpa_fp8`` makes
the plain (non-ring, non-Ulysses) path call ``te.DotProductAttention`` under FP8
delayed scaling; see :func:`dpa_fp8_requested`, :func:`dpa_fp8_update_bwd_scales`,
:func:`dpa_fp8_reduce_amax` and :func:`dpa_fp8_amax_group`.
"""

from __future__ import annotations

import importlib.metadata
import os
import warnings
from types import ModuleType
from typing import Any

import torch
import torch.distributed as dist

from . import cudnn, cudnn_fp8, flash

#: Per-core availability: ``cudnn`` needs ``transformer_engine``, ``flash`` needs
#: ``flash_attn``.
CUDNN_CORE_AVAILABLE = cudnn.CUDNN_CORE_AVAILABLE
FLASH_CORE_AVAILABLE = flash.FLASH_CORE_AVAILABLE

#: Whether ``attn_backend="te"`` can run (either core importable).
TE_CORE_AVAILABLE = CUDNN_CORE_AVAILABLE or FLASH_CORE_AVAILABLE

_ENV_OVERRIDE = "JIGSAW_TE_CORE"
_DPA_FP8 = "dpa_fp8"
_ENV_UPDATE_BWD = "JIGSAW_TE_FP8_UPDATE_BWD_SCALES"
_ENV_REDUCE_AMAX = "JIGSAW_TE_FP8_REDUCE_AMAX"
_CORES: dict[str, ModuleType] = {
    "cudnn": cudnn,
    "flash": flash,
    "cudnn_fp8": cudnn_fp8,
}

#: First SM major version that gets the cuDNN core (9 = Hopper and newer).
_CUDNN_MIN_MAJOR = 9


def _available(core: ModuleType) -> bool:
    return bool(
        core.CUDNN_CORE_AVAILABLE  # type: ignore[attr-defined]
        if core is cudnn
        else core.FLASH_CORE_AVAILABLE  # type: ignore[attr-defined]
    )


#: SM major versions whose cuDNN serves FP8 fused attention: 9 (Hopper) and 10
#: (Blackwell data center). sm12x returns CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH.
_FP8_SM_MAJORS = (9, 10)


def _require_fp8(device: torch.device) -> None:
    """Raise unless the FP8 core can run: TE's FP8 path importable, sm90 or sm100."""
    if not cudnn_fp8.CUDNN_FP8_CORE_AVAILABLE:
        raise RuntimeError(
            f"{_ENV_OVERRIDE}=cudnn_fp8 needs a transformer_engine whose FP8 "
            "fused-attention API imports (see cudnn_fp8.TE_FP8_VERSION)."
        )
    if device.type == "cuda" and (
        torch.version.hip is not None
        or torch.cuda.get_device_capability(device)[0] not in _FP8_SM_MAJORS
    ):
        raise RuntimeError(
            f"{_ENV_OVERRIDE}=cudnn_fp8 needs an NVIDIA sm90 or sm100 GPU "
            "(cuDNN has no FP8 fused attention elsewhere)."
        )


def dpa_fp8_requested() -> bool:
    """Return whether ``JIGSAW_TE_CORE=dpa_fp8`` asks for TE's own FP8 attention.

    Returns
    -------
    bool
        Whether the plain TE path uses ``te.DotProductAttention`` under
        ``te.autocast`` with a delayed-scaling recipe.
    """
    return os.environ.get(_ENV_OVERRIDE) == _DPA_FP8


def dpa_fp8_update_bwd_scales() -> bool:
    """Return whether the FP8 attention refreshes TE's backward scales itself.

    ``te.DotProductAttention`` alone in an autocast region never updates them
    (TE issue #3778), so the default is on. Set ``JIGSAW_TE_FP8_UPDATE_BWD_SCALES=0``
    when TE Linear-family modules share the region and do it, or when the training
    loop calls ``FP8GlobalStateManager.reduce_and_update_fp8_tensors(forward=False)``
    once per step; a second update would roll the amax history twice.

    Returns
    -------
    bool
        ``False`` only if ``JIGSAW_TE_FP8_UPDATE_BWD_SCALES`` is ``0``.
    """
    return os.environ.get(_ENV_UPDATE_BWD, "1") != "0"


def dpa_fp8_reduce_amax() -> bool:
    """Return whether the FP8 attention max-reduces its amax over the channel group.

    See :func:`dpa_fp8_amax_group`. Each attention call then all-reduces in the
    forward and the backward over the channel group. Set
    ``JIGSAW_TE_FP8_REDUCE_AMAX=0`` to keep the scales local, with no collective.

    Returns
    -------
    bool
        ``False`` only if ``JIGSAW_TE_FP8_REDUCE_AMAX`` is ``0``.
    """
    return os.environ.get(_ENV_REDUCE_AMAX, "1") != "0"


def dpa_fp8_amax_group(channel_group: dist.ProcessGroup) -> dist.ProcessGroup | None:
    """Return the group the FP8 attention reduces its amax over, or ``None``.

    The channel ranks hold the heads of the same tokens, which the serial model
    quantizes with one scale. Spatial ranks and data-parallel replicas hold
    independent sequence shards or samples, and no FP8 tensor crosses ranks, so
    their scales stay local. Never the world group: TE reduces every registered
    amax buffer at each autocast exit, which would hang a forward that only some
    ranks run.

    Parameters
    ----------
    channel_group : dist.ProcessGroup
        Process group along the channel (head) dimension.

    Returns
    -------
    dist.ProcessGroup | None
        ``channel_group``, or ``None`` if it has one rank (nothing to reduce).
    """
    return channel_group if channel_group.size() > 1 else None


#: First TE release whose ``CustomRecipe`` reaches DPA's S quantizer
#: (``QuantizerRole(module_type="dpa", tensor_type="s")``); 2.11 has no roles.
_FIXED_S_MIN_TE = (2, 16)
#: E4M3's largest value: S's fixed scale, since the kernel quantizes values <= 1.
_E4M3_MAX = 448.0
_warned_fixed_s = False


def _te_version() -> tuple[int, int]:
    """Return the installed TE release as ``(major, minor)``; ``(0, 0)`` if unknown."""
    try:
        version = importlib.metadata.version("transformer_engine")
    except importlib.metadata.PackageNotFoundError:
        return (0, 0)
    parts = version.split("+")[0].split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return (0, 0)


def dpa_fp8_recipe(reduce_amax: bool) -> tuple[Any, bool]:
    """Return the FP8 recipe for ``dpa_fp8`` and whether S's scale is fixed.

    cuDNN quantizes the softmax relative to each row's maximum, so S lies in
    ``[0, 1]``; TE derives S's delayed scale from the amax of the normalized
    softmax instead, which saturates diffuse attention (long sequences, QK norm).
    From TE 2.16 a ``CustomRecipe`` gives S a fixed-scale quantizer at the E4M3
    maximum and every other tensor TE's delayed scaling. Older TE gets plain
    ``DelayedScaling`` and a one-time warning. ``CustomRecipe`` is experimental in
    TE, so its API may change between releases.

    Parameters
    ----------
    reduce_amax : bool
        Whether the delayed-scaling amaxes are max-reduced across ranks.

    Returns
    -------
    recipe : Recipe
        ``CustomRecipe`` or ``DelayedScaling``, with ``fp8_dpa=True``.
    fixed_s : bool
        Whether S's scale is fixed at the E4M3 maximum.
    """
    global _warned_fixed_s
    from transformer_engine.common.recipe import DelayedScaling, Format

    if _te_version() >= _FIXED_S_MIN_TE:
        import transformer_engine_torch as tex
        from transformer_engine.common.recipe import CustomRecipe
        from transformer_engine.pytorch.quantization import DelayedScalingRequest
        from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer

        delayed = DelayedScalingRequest(
            fp8_format=Format.HYBRID, reduce_amax=reduce_amax
        )

        def qfactory(role: Any) -> Any:
            if (
                role is not None
                and role.module_type == "dpa"
                and role.tensor_type == "s"
            ):
                device = torch.device("cuda", torch.cuda.current_device())
                return Float8Quantizer(
                    scale=torch.full((1,), _E4M3_MAX, device=device),
                    amax=torch.zeros(1, device=device),
                    fp8_dtype=tex.DType.kFloat8E4M3,
                )
            return delayed

        recipe = CustomRecipe(qfactory=qfactory, fp8_format=Format.HYBRID, fp8_dpa=True)
        return recipe, True

    if not _warned_fixed_s:
        _warned_fixed_s = True
        warnings.warn(
            f"{_ENV_OVERRIDE}=dpa_fp8 on transformer_engine {_te_version()} "
            f"(< {_FIXED_S_MIN_TE}): S's FP8 scale follows the softmax amax and "
            "saturates diffuse attention; prefer a newer TE or JIGSAW_TE_CORE=cudnn_fp8.",
            stacklevel=3,
        )
    recipe = DelayedScaling(
        fp8_format=Format.HYBRID, fp8_dpa=True, reduce_amax=reduce_amax
    )
    return recipe, False


def check_head_dim(head_dim: int, device: torch.device) -> None:
    """Check the TE core picked for ``device`` can serve ``head_dim``.

    ``dpa_fp8`` runs TE's cuDNN kernels through ``te.DotProductAttention``, so it
    gets the :mod:`.cudnn` limits.

    Parameters
    ----------
    head_dim : int
        Per-head embedding dimension.
    device : torch.device
        Device the attention runs on.

    Raises
    ------
    ValueError
        If the core cannot serve ``head_dim``, or ``JIGSAW_TE_CORE`` names no core.
    RuntimeError
        If no suitable core is importable.
    """
    core = cudnn if dpa_fp8_requested() else select_core(device)
    core.check_head_dim(head_dim, device)


def select_core(device: torch.device) -> ModuleType:
    """Pick the TE core for ``device``: :mod:`.cudnn` on sm90+, :mod:`.flash` below.

    Falls back to the other core if the preferred one is not importable. ROCm
    always gets :mod:`.flash`. ``JIGSAW_TE_CORE`` overrides the rule. Non-CUDA
    devices get :mod:`.cudnn`, whose kernel call then fails.

    Parameters
    ----------
    device : torch.device
        Device the attention runs on.

    Returns
    -------
    ModuleType
        The :mod:`.cudnn`, :mod:`.flash` or :mod:`.cudnn_fp8` core module.

    Raises
    ------
    ValueError
        If ``JIGSAW_TE_CORE`` names no core, or is ``dpa_fp8``, which has no core
        module: returning one would run that core instead of FP8.
    RuntimeError
        If no suitable core is importable.
    """
    override = os.environ.get(_ENV_OVERRIDE)
    if override == _DPA_FP8:
        raise ValueError(
            f"{_ENV_OVERRIDE}=dpa_fp8 only serves the plain attention path of "
            "DistributedAttention and Attention; the ring and Ulysses cores need "
            f"the softmax LSE, such as {_ENV_OVERRIDE}=cudnn_fp8."
        )
    if override is not None:
        if override not in _CORES:
            raise ValueError(
                f"{_ENV_OVERRIDE}={override!r}; expected one of "
                f"{sorted([*_CORES, _DPA_FP8])}."
            )
        if override == "cudnn_fp8":
            _require_fp8(device)
        return _CORES[override]

    if device.type != "cuda":
        return cudnn

    # On ROCm the capability is the gfx version (MI250/MI300 report 9), so the
    # Hopper rule does not apply, and the cuDNN arm's TE calls are unverified there.
    if torch.version.hip is not None:
        if _available(flash):
            return flash
        raise RuntimeError(
            "attn_backend=te on ROCm needs flash_attn; use attn_backend='sdpa', "
            f"or set {_ENV_OVERRIDE}=cudnn to try TE's fused core (untested)."
        )

    preferred = (
        cudnn
        if torch.cuda.get_device_capability(device)[0] >= _CUDNN_MIN_MAJOR
        else flash
    )
    if _available(preferred):
        return preferred
    other = flash if preferred is cudnn else cudnn
    if _available(other):
        return other
    raise RuntimeError(
        "attn_backend=te needs transformer_engine (cuDNN core) or flash_attn "
        "(flash core); neither is importable."
    )
