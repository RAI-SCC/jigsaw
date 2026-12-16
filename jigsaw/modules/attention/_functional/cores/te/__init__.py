"""TransformerEngine attention cores, picked by GPU architecture.

:mod:`.cudnn` (TE's fused kernels) on sm90+, :mod:`.flash` (``flash_attn``) on
sm80-89; see :func:`select_core`. Both implement the core contract in :mod:`..`.
Set ``JIGSAW_TE_CORE=cudnn|flash|cudnn_fp8|dpa_fp8`` to override the choice.
``cudnn_fp8`` (:mod:`.cudnn_fp8`) is the cuDNN core with FP8 attention GEMMs, serves
the ring, Ulysses and plain paths, and is only ever picked this way. ``dpa_fp8``
(:mod:`.dpa_fp8`, not a core module) makes the plain (non-ring, non-Ulysses) path call
``te.DotProductAttention`` under FP8 delayed scaling.
"""

from __future__ import annotations

import os
from types import ModuleType

import torch

from . import cudnn, cudnn_fp8, dpa_fp8, flash

#: Per-core availability: ``cudnn`` needs ``transformer_engine``, ``flash`` needs
#: ``flash_attn``.
CUDNN_CORE_AVAILABLE = cudnn.CUDNN_CORE_AVAILABLE
FLASH_CORE_AVAILABLE = flash.FLASH_CORE_AVAILABLE

#: Whether ``attn_backend="te"`` can run (either core importable).
TE_CORE_AVAILABLE = CUDNN_CORE_AVAILABLE or FLASH_CORE_AVAILABLE

_ENV_OVERRIDE = dpa_fp8._ENV_OVERRIDE
_DPA_FP8 = dpa_fp8._DPA_FP8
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
    core = cudnn if dpa_fp8.dpa_fp8_requested() else select_core(device)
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
