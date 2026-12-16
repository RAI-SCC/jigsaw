"""TransformerEngine's cuDNN fused-attention core (``te.cudnn``), for sm90+.

Calls ``fused_attn_fwd``/``fused_attn_bwd`` directly, since
``te.DotProductAttention`` does not expose the LSE the ring needs. Dropout is
replayed from cuDNN's opaque ``rng_state``. No FP8, bias, mask or GQA.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import Any

import torch

from ._checks import check_backward as _check_backward
from ._checks import check_inputs as _check_inputs
from ._layout import Layout
from ._layout import from_bshd as _from_bshd

try:
    import transformer_engine.pytorch  # noqa: F401  (loads the C++ extension)
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.constants import TE_DType
    from transformer_engine.pytorch.cpp_extensions.fused_attn import (
        AttnBiasType,
        AttnMaskType,
        FusedAttnBackend,
        QKVFormat,
        QKVLayout,
        SoftmaxType,
        fused_attn_bwd,
        fused_attn_fwd,
    )

    CUDNN_CORE_AVAILABLE = True
except Exception:  # pragma: no cover - TE not installed (no container)
    CUDNN_CORE_AVAILABLE = False

try:
    # TE >= 2.20 describes the problem with one params object and returns
    # ``(backend, reject_message)``; older TE takes 19 positional arguments.
    from transformer_engine.pytorch.attention.dot_product_attention.utils import (
        FusedAttentionParams as _FusedAttentionParams,
    )
except Exception:  # pragma: no cover - TE < 2.20 or not installed
    _FusedAttentionParams = None


_LAYOUT = "bshd_bshd_bshd"

#: cuDNN's fused kernels need a head dim that is a multiple of 8. Before TE 2.20,
#: TE's own table allows up to 256 on sm90 and up to 128 elsewhere (no fused
#: backward above 128, Blackwell included); TE >= 2.20 asks cuDNN instead.
_HEAD_DIM_MULTIPLE = 8


def check_head_dim(head_dim: int, device: torch.device) -> None:
    """Check cuDNN's fused kernels can serve ``head_dim`` on ``device``.

    Fails at module construction; :func:`_fused_attn_backend` remains the
    definitive check at the first call. On a CUDA device with TE >= 2.20 it asks
    TE for a forward and backward backend at a nominal shape, since TE then
    defers to cuDNN, whose limits depend on the GPU and the cuDNN release.

    Parameters
    ----------
    head_dim : int
        Per-head embedding dimension.
    device : torch.device
        Device the attention runs on.

    Raises
    ------
    ValueError
        If ``head_dim`` is not a multiple of 8 or exceeds this GPU's limit.
    """
    if (
        device.type == "cuda"
        and CUDNN_CORE_AVAILABLE
        and _FusedAttentionParams is not None
    ):
        if head_dim % _HEAD_DIM_MULTIPLE == 0:
            try:
                with torch.cuda.device(device):
                    _fused_attn_backend(
                        True, torch.bfloat16, 1, 128, 128, head_dim, 0.0
                    )
                return
            except RuntimeError as err:
                reason = f" ({err})"
        else:
            reason = ""
        raise ValueError(
            f"attn_backend='te' (cuDNN core) needs embed_dim // heads to be a "
            f"multiple of {_HEAD_DIM_MULTIPLE} that cuDNN serves on this GPU, got "
            f"{head_dim}{reason}."
        )
    sm90 = device.type != "cuda" or torch.cuda.get_device_capability(device)[0] == 9
    max_head_dim = 256 if sm90 else 128
    if head_dim % _HEAD_DIM_MULTIPLE != 0 or head_dim > max_head_dim:
        raise ValueError(
            f"attn_backend='te' (cuDNN core) needs embed_dim // heads to be a "
            f"multiple of {_HEAD_DIM_MULTIPLE} and at most {max_head_dim} on this "
            f"GPU, got {head_dim}."
        )


# --- transformer-engine ABI compatibility ---------------------------------
#
# The private ``fused_attn_fwd``/``bwd`` signatures change between TE releases,
# so every argument goes by keyword. Meaningful ones are required (missing ->
# error); ones restating a TE default are dropped if the installed TE lacks them.
#
# Parameter names TE has used for the same logical argument, best first.
_TE_ALIASES: dict[str, tuple[str, ...]] = {
    # the mandatory block
    "is_training": ("is_training",),
    "max_seqlen_q": ("max_seqlen_q",),
    "max_seqlen_kv": ("max_seqlen_kv",),
    "cu_seqlens_q": ("cu_seqlens_q",),
    "cu_seqlens_kv": ("cu_seqlens_kv",),
    "q": ("q",),
    "k": ("k",),
    "v": ("v",),
    "o": ("o",),
    "d_o": ("d_o", "do"),
    "fake_dtype": ("fake_dtype", "qkv_dtype"),
    "aux_ctx_tensors": ("aux_ctx_tensors",),
    "fused_attention_backend": ("fused_attention_backend",),
    # the semantic tail
    "attn_scale": ("attn_scale", "scale"),
    "dropout": ("dropout", "dropout_p"),
    "qkv_layout": ("qkv_layout",),
    "attn_bias_type": ("attn_bias_type",),
    "attn_mask_type": ("attn_mask_type",),
    "window_size": ("window_size",),
}


@functools.cache
def _te_params(fn: Callable) -> frozenset[str]:
    """Return the parameter names of ``fn``."""
    return frozenset(inspect.signature(fn).parameters)


def _te_call(
    fn: Callable,
    required: dict[str, Any],
    optional: dict[str, Any],
) -> Any:
    """Call a TE fused-attn entry point by keyword, across TE versions.

    ``required`` must exist in the installed signature (under one of its
    :data:`_TE_ALIASES`); ``optional`` is filtered to what it accepts. Raises
    :class:`RuntimeError` if the signature lacks a required argument or needs
    one not supplied.
    """
    accepted = _te_params(fn)

    kwargs: dict[str, Any] = {}
    for logical, value in required.items():
        for candidate in _TE_ALIASES[logical]:
            if candidate in accepted:
                kwargs[candidate] = value
                break
        else:
            raise RuntimeError(
                f"transformer-engine's {fn.__name__} has no parameter for "
                f"'{logical}' (tried {_TE_ALIASES[logical]}). The installed TE "
                f"is not compatible with this module; signature:\n"
                f"  {fn.__name__}{inspect.signature(fn)}"
            )
    kwargs.update({k: v for k, v in optional.items() if k in accepted})

    # Any mandatory parameter left unsupplied is a genuine incompatibility; say so
    # with the signature rather than letting Python raise a bare TypeError.
    missing = [
        name
        for name, p in inspect.signature(fn).parameters.items()
        if p.default is inspect.Parameter.empty and name not in kwargs
    ]
    if missing:
        raise RuntimeError(
            f"transformer-engine's {fn.__name__} requires {missing}, which this "
            f"core does not supply. The installed TE is not compatible with "
            f"this module; signature:\n  {fn.__name__}{inspect.signature(fn)}"
        )

    return fn(**kwargs)


def _to_bshd(t: torch.Tensor, layout: Layout) -> torch.Tensor:
    """Bring ``t`` into the contiguous ``bshd`` the fused kernels require."""
    return t.contiguous() if layout == "bshd" else t.transpose(1, 2).contiguous()


def _shape(
    q: torch.Tensor, k: torch.Tensor, layout: Layout
) -> tuple[int, int, int, int, int]:
    """``(batch, heads, seqlen_q, seqlen_kv, head_dim)`` for either layout."""
    if layout == "bshd":
        b, s_q, h, d = q.shape
        return b, h, s_q, k.shape[1], d
    b, h, s_q, d = q.shape
    return b, h, s_q, k.shape[2], d


def _full_cu_seqlens(batch: int, seqlen: int, device: torch.device) -> torch.Tensor:
    """``[0, s, 2s, ..., b*s]`` int32 offsets for an unpadded ``bshd`` batch."""
    return torch.arange(
        0, (batch + 1) * seqlen, seqlen, dtype=torch.int32, device=device
    )


def _as_te_dtype(dtype: torch.dtype | tex.DType) -> tex.DType:
    """Map a torch dtype to TE's ``tex.DType``; pass a ``tex.DType`` through."""
    return TE_DType[dtype] if isinstance(dtype, torch.dtype) else dtype


@functools.cache
def _fused_attn_backend(
    is_training: bool,
    dtype: torch.dtype | tex.DType,
    n_heads: int,
    seqlen_q: int,
    seqlen_kv: int,
    head_dim: int,
    dropout_p: float,
    *,
    batch: int = 1,
    o_dtype: torch.dtype | tex.DType | None = None,
    do_dtype: torch.dtype | tex.DType | None = None,
    dqkv_dtype: torch.dtype | tex.DType | None = None,
) -> tex.NVTE_Fused_Attn_Backend:
    """Ask cuDNN which fused-attention sub-backend serves this problem shape.

    Cached on its arguments: the ring calls it once per chunk per ring step, and
    the answer only depends on the (shape, dtype, dropout) problem description.
    ``dtype`` is the Q/K/V dtype: a torch dtype for the F16 kernels, a
    ``tex.DType`` (FP8 E4M3/E5M2) for :mod:`.cudnn_fp8`. ``o_dtype``, ``do_dtype``
    and ``dqkv_dtype`` default to it; only TE >= 2.20 reads them and ``batch``.
    Raises :class:`RuntimeError` if no sub-backend serves it.
    """
    te_dtype = _as_te_dtype(dtype)
    if _FusedAttentionParams is not None:
        backend, reason = tex.get_fused_attn_backend(
            _FusedAttentionParams(
                is_training=is_training,
                attn_mask_type=AttnMaskType["no_mask"],
                bias_type=AttnBiasType["no_bias"],
                softmax_type=SoftmaxType["vanilla"],
                dropout=dropout_p,
                qkv_dtype=te_dtype,
                o_dtype=_as_te_dtype(o_dtype) if o_dtype is not None else te_dtype,
                do_dtype=_as_te_dtype(do_dtype) if do_dtype is not None else te_dtype,
                dqkv_dtype=(
                    _as_te_dtype(dqkv_dtype) if dqkv_dtype is not None else te_dtype
                ),
                qkv_layout=QKVLayout[_LAYOUT],
                o_format=QKVFormat["bshd"],
                do_format=QKVFormat["bshd"],
                dqkv_layout=QKVLayout[_LAYOUT],
                batch_size=batch,
                num_attn_heads=n_heads,
                num_gqa_groups=n_heads,
                head_dim_qk=head_dim,
                head_dim_v=head_dim,
                max_seqlen_q=seqlen_q,
                max_seqlen_kv=seqlen_kv,
                num_tokens_q=batch * seqlen_q,
                num_tokens_kv=batch * seqlen_kv,
            )
        )
    else:
        reason = ""
        backend = tex.get_fused_attn_backend(
            is_training,
            te_dtype,
            te_dtype,
            QKVLayout[_LAYOUT],
            AttnBiasType["no_bias"],
            AttnMaskType["no_mask"],
            SoftmaxType["vanilla"],
            dropout_p,
            n_heads,
            n_heads,  # num_gqa_groups
            seqlen_q,
            seqlen_kv,
            head_dim,
            head_dim,
            -1,  # window_size left
            -1,  # window_size right
            False,  # return_max_logit
            False,  # cuda_graph
            False,  # deterministic
        )
    if backend == FusedAttnBackend["No_Backend"]:
        raise RuntimeError(
            "TransformerEngine has no fused-attention backend for this shape "
            f"(heads={n_heads}, seqlen_q={seqlen_q}, seqlen_kv={seqlen_kv}, "
            f"head_dim={head_dim}, dtype={dtype})" + (f": {reason}" if reason else ".")
        )
    return backend


def forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    dropout_p: float,
    seed: int | None = None,  # noqa: ARG001 - unused, interface parity (see ..math)
    *,
    layout: Layout = "bhsd",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """TE fused attention forward.

    Parameters
    ----------
    q, k, v : torch.Tensor
        Query, key and value in ``layout``.
    scale : float
        Softmax scale.
    dropout_p : float
        Dropout probability.
    seed : int, optional
        Unused; the kernel draws its own RNG state.
    layout : {"bhsd", "bshd"}, optional
        Layout of ``q``/``k``/``v`` and of the returned ``out``. Default ``"bhsd"``.

    Returns
    -------
    out : torch.Tensor
        Attention output in ``layout``.
    logsumexp : torch.Tensor
        Log-sum-exp, ``(b, h, s)``.
    rng_state : torch.Tensor or None
        Kernel dropout RNG state for :func:`backward`; ``None`` without dropout.

    Raises
    ------
    ValueError
        If the inputs are outside the kernel's limits, including a seq len of 1
        for both ``q`` and ``k``.
    """
    _check_inputs(q, k, v, layout)
    b, h, s_q, s_kv, d = _shape(q, k, layout)
    if s_q == 1 and s_kv == 1:
        raise ValueError(
            "attn_backend='te' (cuDNN core) needs seq len > 1 for q or k, got 1 "
            "for both."
        )
    q_b, k_b, v_b = (_to_bshd(t, layout) for t in (q, k, v))
    backend = _fused_attn_backend(True, q_b.dtype, h, s_q, s_kv, d, dropout_p, batch=b)
    cu_q = _full_cu_seqlens(b, s_q, q.device)
    cu_kv = _full_cu_seqlens(b, s_kv, q.device)

    out, aux, *_ = _te_call(
        fused_attn_fwd,
        required={
            "is_training": True,
            "max_seqlen_q": s_q,
            "max_seqlen_kv": s_kv,
            "cu_seqlens_q": cu_q,
            "cu_seqlens_kv": cu_kv,
            "q": q_b,
            "k": k_b,
            "v": v_b,
            "fake_dtype": q_b.dtype,
            "fused_attention_backend": backend,
            "attn_scale": scale,
            "dropout": dropout_p,
            "qkv_layout": _LAYOUT,
            "attn_bias_type": "no_bias",
            "attn_mask_type": "no_mask",
            "window_size": (-1, -1),
        },
        optional={
            "attn_bias": None,
            "cu_seqlens_q_padded": None,
            "cu_seqlens_kv_padded": None,
            "page_table_k": None,
            "page_table_v": None,
            "s_quantizer": None,
            "o_quantizer": None,
            "fast_zero_fill": True,
            # TE >= 2.16 defaults the output to sbhd; older TE follows qkv_layout.
            "o_format": "bshd",
            "softmax_type": "vanilla",
            "bottom_right_diagonal": None,
            "rng_gen": None,
            "softmax_offset": None,
            "return_max_logit": False,
            "cuda_graph": False,
        },
    )
    # cuDNN returns LSE as (b, h, s_q, 1); the ring wants (b, h, s_q).
    lse = aux[0].squeeze(-1)
    rng_state = aux[1] if dropout_p > 0.0 else None
    return _from_bshd(out, layout), lse, rng_state


def backward(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    logsumexp: torch.Tensor,
    scale: float,
    *_: object,
    dropout_p: float = 0.0,
    seed: int | None = None,  # noqa: ARG001 - unused, interface parity (see ..math)
    rng_state: torch.Tensor | None = None,
    layout: Layout = "bhsd",
    **__: object,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """TE fused attention backward from the saved (global) ``out`` / ``logsumexp``.

    With the ring's globally normalized ``out`` / ``logsumexp`` this yields the
    correct per-chunk ``dQ/dK/dV``.

    Parameters
    ----------
    grad_out : torch.Tensor
        Gradient of the output, in ``layout``.
    q, k, v : torch.Tensor
        Query, key and value, in ``layout``.
    out : torch.Tensor
        Saved (globally normalized) attention output, in ``layout``.
    logsumexp : torch.Tensor
        Saved (global) log-sum-exp, ``(b, h, s)``.
    scale : float
        Softmax scale.
    *_ : object
        Unused; interface parity with the other cores.
    dropout_p : float, optional
        Dropout probability. Default 0.
    seed : int, optional
        Unused; ``rng_state`` replays the mask.
    rng_state : torch.Tensor, optional
        Dropout RNG state from this chunk's :func:`forward`.
    layout : {"bhsd", "bshd"}, optional
        Layout of the tensors and of the returned gradients. Default ``"bhsd"``.
    **__ : object
        Unused; interface parity with the other cores.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        Gradients ``(dq, dk, dv)`` in ``layout``.
    """
    _check_backward(q, logsumexp, dropout_p, rng_state, layout)
    b, h, s_q, s_kv, d = _shape(q, k, layout)
    q_b, k_b, v_b, o_b, do_b = (_to_bshd(t, layout) for t in (q, k, v, out, grad_out))
    backend = _fused_attn_backend(True, q_b.dtype, h, s_q, s_kv, d, dropout_p, batch=b)
    cu_q = _full_cu_seqlens(b, s_q, q.device)
    cu_kv = _full_cu_seqlens(b, s_kv, q.device)
    # cuDNN's bwd needs the LSE as (b, h, s_q, 1) in fp32; 16-bit gives wrong grads.
    lse = logsumexp.to(torch.float32)
    if lse.dim() == 3:
        lse = lse.unsqueeze(-1)
    aux = [
        lse.contiguous(),
        rng_state
        if rng_state is not None
        else torch.zeros(2, dtype=torch.int64, device=q.device),
    ]

    dq, dk, dv, *_rest = _te_call(
        fused_attn_bwd,
        required={
            "max_seqlen_q": s_q,
            "max_seqlen_kv": s_kv,
            "cu_seqlens_q": cu_q,
            "cu_seqlens_kv": cu_kv,
            "q": q_b,
            "k": k_b,
            "v": v_b,
            "o": o_b,
            "d_o": do_b,
            "fake_dtype": q_b.dtype,
            "aux_ctx_tensors": aux,
            "fused_attention_backend": backend,
            "attn_scale": scale,
            "dropout": dropout_p,
            "qkv_layout": _LAYOUT,
            "attn_bias_type": "no_bias",
            "attn_mask_type": "no_mask",
            "window_size": (-1, -1),
        },
        optional={
            # TE < 2.16 wants the dQ/dK/dV dtype spelled out; 2.16 dropped it.
            "dqkv_dtype": TE_DType[q_b.dtype],
            "cu_seqlens_q_padded": None,
            "cu_seqlens_kv_padded": None,
            "s_quantizer": None,
            "dp_quantizer": None,
            "dqkv_quantizer": None,
            "fast_zero_fill": True,
            # TE >= 2.16 defaults these to sbhd; see the forward.
            "o_format": "bshd",
            "do_format": "bshd",
            "dqkv_layout": _LAYOUT,
            "softmax_type": "vanilla",
            "bottom_right_diagonal": None,
            "deterministic": False,
            "cuda_graph": False,
        },
    )
    return (
        _from_bshd(dq, layout),
        _from_bshd(dk, layout),
        _from_bshd(dv, layout),
    )
