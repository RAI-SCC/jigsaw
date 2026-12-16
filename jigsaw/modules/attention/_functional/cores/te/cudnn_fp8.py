"""TransformerEngine's cuDNN *FP8* fused-attention core (``te.cudnn_fp8``), sm90/sm100.

Same contract as :mod:`.cudnn` (so the ring, Ulysses and plain paths use it
unchanged) but the two attention GEMMs run on FP8 tensor cores. Select it with
``JIGSAW_TE_CORE=cudnn_fp8`` together with ``attn_backend="te"``; the optional
``JIGSAW_TE_FP8_FORMAT`` picks the QKV format (see below).

This mirrors what ``te.DotProductAttention`` does under ``te.autocast`` with a
``Float8CurrentScaling`` recipe (TE's table in ``FusedAttention``):

====================  ===================================  ============  ==========
direction             inputs                               intermediate  outputs
====================  ===================================  ============  ==========
forward               Q/K/V: E4M3, current scaling         S: E4M3 (DS)  O: F16
backward              Q/K/V (re-quantized), dO: E5M2 (CS)  dP: E5M2 (DS) dQ/dK/dV: F16
====================  ===================================  ============  ==========

* **Stateless per-call scaling for Q/K/V/O/dO/dQKV.** Current scaling derives the
  scale from the tensor it is quantizing, so the core needs no amax history
  shared across layers or ring steps. The backward re-quantizes the same bf16
  chunk it quantized in the forward, which gives the same FP8 values.
* **S and dP use delayed scaling**, which the cuDNN FP8 kernel requires: a
  module-level scale/amax pair per device.

  *S* is fixed at the E4M3 maximum. The kernel quantizes probabilities relative to
  the row maximum, so they lie in ``[0, 1]`` whatever the sequence length. A scale
  derived from the amax of the normalized softmax (what ``te.DotProductAttention``
  does) is about ``448 / max_prob`` and saturates for diffuse attention, which is
  the rule for long sequences: the error grew from 0.06 at 256 tokens to 0.5 at
  8192 (QK norm), measured against an fp32 reference on sm100.

  *dP* follows the largest amax of the last ``JIGSAW_TE_FP8_DP_HISTORY`` backward
  calls (default 16; ``1`` follows only the previous call), with one bit of
  headroom. The first backward on a device runs twice: the first pass only
  measures the amax, so no call quantizes with the initial scale of 1.
  The state is shared by every layer and ring step on the device.
* Inputs and outputs stay bf16/fp16: the quantization is internal, so the ring's
  LSE merge and dK/dV accumulation are unchanged.

Not supported: dropout, bias, mask, GQA (as for :mod:`.cudnn`), and FP8 on any GPU
but sm90 and sm100 (cuDNN rejects sm12x).

Bound to a TE release: see :data:`TE_FP8_VERSION`. The calls below follow the
FP8 path of ``te.pytorch.attention.dot_product_attention.backends`` of the TE
release the pin names and are not exercised in CI (no GPU / TE there); run
``tests/modules/attention/test_te_fp8_core.py`` in the container after changing
the TE version.
"""

from __future__ import annotations

import os
import warnings
from typing import Any

import torch

from . import cudnn
from ._checks import check_inputs as _check_inputs
from ._layout import Layout
from ._layout import from_bshd as _from_bshd

#: ``major.minor`` of the TE release this core is validated against; ``None``
#: until it has been run in the container (then a warning names the TE in use).
TE_FP8_VERSION: str | None = None

CUDNN_FP8_CORE_AVAILABLE = cudnn.CUDNN_CORE_AVAILABLE

if CUDNN_FP8_CORE_AVAILABLE:
    try:
        import transformer_engine as _te
        import transformer_engine_torch as tex
        from transformer_engine.pytorch.attention.dot_product_attention.utils import (
            combine_and_quantize,
        )
        from transformer_engine.pytorch.cpp_extensions.fused_attn import (
            fused_attn_bwd,
            fused_attn_fwd,
        )
        from transformer_engine.pytorch.tensor.float8_tensor import (
            Float8CurrentScalingQuantizer,
            Float8Quantizer,
        )
    except Exception:  # pragma: no cover - TE too old/new for the FP8 path
        CUDNN_FP8_CORE_AVAILABLE = False

check_head_dim = cudnn.check_head_dim

_LAYOUT = cudnn._LAYOUT
_E4M3_MAX = 448.0
_E5M2_MAX = 57344.0
#: Default window of backward calls whose dP amax is kept.
_DP_HISTORY = 16
_ENV_DP_HISTORY = "JIGSAW_TE_FP8_DP_HISTORY"
_ENV_FORMAT = "JIGSAW_TE_FP8_FORMAT"
#: TE's switch for O in 16 bit under FP8 current scaling (default ``1``).
_ENV_O_IN_F16 = "NVTE_DPA_FP8CS_O_in_F16"
_warned_version = False


def _check_version() -> None:
    """Fail on a TE other than the pinned one; warn once while nothing is pinned."""
    global _warned_version
    version = ".".join(_te.__version__.split(".")[:2])
    if TE_FP8_VERSION is not None:
        if version != TE_FP8_VERSION:
            raise RuntimeError(
                f"cudnn_fp8 core is validated against TE {TE_FP8_VERSION}.x, found "
                f"{_te.__version__}. Install the pinned release or update "
                f"TE_FP8_VERSION after re-running tests/modules/attention/test_te_fp8_core.py."
            )
    elif not _warned_version:
        _warned_version = True
        warnings.warn(
            f"cudnn_fp8 core has not been validated against any TE release "
            f"(running TE {_te.__version__}); check the output against the bf16 core.",
            stacklevel=3,
        )


def _dp_history() -> int:
    """Return the dP amax window from ``JIGSAW_TE_FP8_DP_HISTORY``."""
    raw = os.environ.get(_ENV_DP_HISTORY, str(_DP_HISTORY))
    try:
        n = int(raw)
    except ValueError:
        n = 0
    if n < 1:
        raise ValueError(f"{_ENV_DP_HISTORY}={raw!r}; expected an integer >= 1.")
    return n


class _State:
    """Delayed-scaling state of the S and dP quantizers for one device."""

    def __init__(self, device: torch.device, history: int | None = None) -> None:
        def t(v: float) -> torch.Tensor:
            return torch.full((1,), v, dtype=torch.float32, device=device)

        self.s_scale, self.s_amax = t(_E4M3_MAX), t(0.0)
        self.dp_scale, self.dp_amax = t(1.0), t(0.0)
        self.dp_history = torch.zeros(
            history or _dp_history(), dtype=torch.float32, device=device
        )
        #: ``False`` until the first backward has measured a dP amax.
        self.calibrated = False
        self.device = device

    def s_quantizer(self) -> Any:
        """Return S's E4M3 quantizer on this state's scale and amax."""
        q = Float8Quantizer(self.s_scale, self.s_amax, tex.DType.kFloat8E4M3)
        q.internal = True
        q.set_usage(rowwise=True, columnwise=False)
        return q

    def dp_quantizer(self) -> Any:
        """Return dP's E5M2 quantizer on this state's scale and amax."""
        q = Float8Quantizer(self.dp_scale, self.dp_amax, tex.DType.kFloat8E5M2)
        q.internal = True
        q.set_usage(rowwise=True, columnwise=False)
        return q

    def update_dp(self) -> None:
        """Set dP's scale from the largest amax in the window (no host sync).

        The kernel wrote the latest amax to ``dp_amax``; it enters the window and
        the scale keeps one bit of headroom below the window maximum. A window
        without any positive amax leaves the scale unchanged.
        """
        self.dp_history = torch.cat([self.dp_amax, self.dp_history[:-1]])
        peak = self.dp_history.max()
        new = _E5M2_MAX / (2.0 * peak.clamp(min=torch.finfo(torch.float32).tiny))
        self.dp_scale.copy_(torch.where(peak > 0, new, self.dp_scale))
        self.dp_amax.zero_()


_STATES: dict[torch.device, _State] = {}


def _state(device: torch.device) -> _State:
    """Return the S/dP state of ``device``, created on first use."""
    st = _STATES.get(device)
    if st is None:
        st = _STATES[device] = _State(device)
    return st


def _fp8_dtypes() -> tuple[Any, Any]:
    """``(qkv_dtype, grad_dtype)`` from ``JIGSAW_TE_FP8_FORMAT``.

    ``hybrid`` (default): E4M3 forward, E5M2 gradients (TE's default recipe).
    ``e4m3``: E4M3 for the gradients too.
    """
    fmt = os.environ.get(_ENV_FORMAT, "hybrid")
    if fmt == "hybrid":
        return tex.DType.kFloat8E4M3, tex.DType.kFloat8E5M2
    if fmt == "e4m3":
        return tex.DType.kFloat8E4M3, tex.DType.kFloat8E4M3
    raise ValueError(f"{_ENV_FORMAT}={fmt!r}; expected 'hybrid' or 'e4m3'.")


def _o_in_f16() -> bool:
    """Return whether O stays in 16 bit (``NVTE_DPA_FP8CS_O_in_F16``, default on)."""
    return os.environ.get(_ENV_O_IN_F16, "1") == "1"


def _cs_quantizer(dtype: Any, device: torch.device) -> Any:
    """Return a current-scaling quantizer to ``dtype`` that yields TE tensors."""
    q = Float8CurrentScalingQuantizer(dtype, device)
    q.internal = False
    q.set_usage(rowwise=True, columnwise=False)
    return q


def _dequant(t: Any, like: torch.Tensor) -> torch.Tensor:
    """Return a kernel output as a plain tensor of ``like``'s dtype and shape.

    TE returns either its own quantized tensor, which carries its scale, or a plain
    tensor already in the 16-bit output dtype. ``hasattr(t, "dequantize")`` cannot tell
    them apart: every ``torch.Tensor`` has PyTorch's own ``dequantize()``, which takes
    no ``dtype``.

    Raises
    ------
    TypeError
        If a plain tensor comes back in another dtype, e.g. raw FP8 data whose scale
        would be lost.
    """
    if type(t) is torch.Tensor:
        if t.dtype != like.dtype:
            raise TypeError(
                f"cudnn_fp8: TE returned a plain {t.dtype} tensor where "
                f"{like.dtype} was expected."
            )
    else:
        t = t.dequantize(dtype=like.dtype)
    out: torch.Tensor = t.view(like.shape)
    return out


def _check_no_dropout(dropout_p: float) -> None:
    """Raise :class:`ValueError` for a nonzero ``dropout_p``: the core has no dropout."""
    if dropout_p != 0.0:
        raise ValueError(
            f"attn_backend='te' (cuDNN FP8 core) does not support dropout, got "
            f"dropout_p={dropout_p}."
        )


def _backend(
    qkv_dtype: Any,
    model_dtype: torch.dtype,
    h: int,
    s_q: int,
    s_kv: int,
    d: int,
    dropout_p: float,
    b: int,
) -> Any:
    """:func:`.cudnn._fused_attn_backend` for TE's FP8 current-scaling dtypes.

    Q/K/V and dO are FP8, dQ/dK/dV are in model precision, and O is too unless
    ``NVTE_DPA_FP8CS_O_in_F16=0``.
    """
    _, grad_dtype = _fp8_dtypes()
    o_in_f16 = _o_in_f16()
    return cudnn._fused_attn_backend(
        True,
        qkv_dtype,
        h,
        s_q,
        s_kv,
        d,
        dropout_p,
        batch=b,
        o_dtype=model_dtype if o_in_f16 else qkv_dtype,
        do_dtype=grad_dtype,
        dqkv_dtype=model_dtype,
    )


def _quantize_qkv(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, device: torch.device
) -> tuple[Any, Any, Any, Any, Any]:
    """Quantize Q/K/V to FP8; return them, their layout and scale-inv format."""
    qkv_dtype, _ = _fp8_dtypes()
    quantizer = _cs_quantizer(qkv_dtype, device)
    if "used_in_backward" not in cudnn._te_params(combine_and_quantize):
        # TE <= 2.14 returns only the tensors: the layout is kept and there is
        # no scale-inv format (fused_attn_fwd/bwd take no such argument there).
        q8, k8, v8 = combine_and_quantize(_LAYOUT, q, k, v, quantizer)
        return q8, k8, v8, _LAYOUT, None
    q8, k8, v8, layout, scale_inv_format = combine_and_quantize(
        _LAYOUT, q, k, v, quantizer, used_in_backward=True
    )
    return q8, k8, v8, layout, scale_inv_format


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
    """FP8 fused attention forward; see :func:`.cudnn.forward` for the contract.

    Parameters
    ----------
    q, k, v : torch.Tensor
        Query, key and value in fp16/bf16 and ``layout``. They are quantized to FP8
        inside the call.
    scale : float
        Softmax scale.
    dropout_p : float
        Must be 0.
    seed : int, optional
        Unused.
    layout : {"bhsd", "bshd"}, optional
        Layout of the inputs and of the returned ``out``. Default ``"bhsd"``.

    Returns
    -------
    out : torch.Tensor
        Attention output in ``layout``, in the dtype of ``q``.
    logsumexp : torch.Tensor
        Log-sum-exp, ``(b, h, s)``, fp32.
    rng_state : None
        Always ``None``: there is no dropout.

    Raises
    ------
    ValueError
        If ``dropout_p`` is not 0, or the inputs are outside the kernel's limits,
        including a seq len of 1 for both ``q`` and ``k``.
    RuntimeError
        If the installed TE is not the pinned :data:`TE_FP8_VERSION`.
    """
    _check_version()
    _check_no_dropout(dropout_p)
    _check_inputs(q, k, v, layout)
    b, h, s_q, s_kv, d = cudnn._shape(q, k, layout)
    if s_q == 1 and s_kv == 1:
        raise ValueError(
            "attn_backend='te' (cuDNN FP8 core) needs seq len > 1 for q or k, got 1 "
            "for both."
        )
    q_b, k_b, v_b = (cudnn._to_bshd(t, layout) for t in (q, k, v))
    device = q.device
    st = _state(device)

    q8, k8, v8, qkv_layout, scale_inv_format = _quantize_qkv(q_b, k_b, v_b, device)
    qkv_dtype, _ = _fp8_dtypes()
    backend = _backend(qkv_dtype, q.dtype, h, s_q, s_kv, d, dropout_p, b)
    cu_q = cudnn._full_cu_seqlens(b, s_q, device)
    cu_kv = cudnn._full_cu_seqlens(b, s_kv, device)
    out, aux, *_ = cudnn._te_call(
        fused_attn_fwd,
        required={
            "is_training": True,
            "max_seqlen_q": s_q,
            "max_seqlen_kv": s_kv,
            "cu_seqlens_q": cu_q,
            "cu_seqlens_kv": cu_kv,
            "q": q8,
            "k": k8,
            "v": v8,
            "fake_dtype": q_b.dtype,
            "fused_attention_backend": backend,
            "attn_scale": scale,
            "dropout": dropout_p,
            "qkv_layout": qkv_layout,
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
            "s_quantizer": st.s_quantizer(),
            "o_quantizer": _cs_quantizer(qkv_dtype, device),
            "fast_zero_fill": True,
            "o_format": "bshd",
            "qkv_scale_inv_format": scale_inv_format,
            "softmax_type": "vanilla",
            "bottom_right_diagonal": None,
            "rng_gen": None,
            "softmax_offset": None,
            "return_max_logit": False,
            "cuda_graph": False,
        },
    )
    out = _dequant(out, q_b)
    # cuDNN returns the stats as (b, h, s_q, 1); the ring wants (b, h, s_q).
    lse = aux[0].squeeze(-1)
    return _from_bshd(out, layout), lse, None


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
    rng_state: torch.Tensor | None = None,  # noqa: ARG001 - no dropout to replay
    layout: Layout = "bhsd",
    **__: object,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP8 fused attention backward from the saved (global) ``out`` / ``logsumexp``.

    Same contract as :func:`.cudnn.backward`: with the ring's globally
    normalized ``out`` / ``logsumexp`` this yields the per-chunk dQ/dK/dV.
    ``q``/``k``/``v`` are re-quantized, and ``out`` stays in 16 bit (TE's default
    ``NVTE_DPA_FP8CS_O_in_F16=1``; with ``0`` it is quantized like Q/K/V).

    Parameters
    ----------
    grad_out : torch.Tensor
        Gradient of the output, in ``layout``.
    q, k, v : torch.Tensor
        Query, key and value in fp16/bf16 and ``layout``.
    out : torch.Tensor
        Saved (globally normalized) attention output, in ``layout``.
    logsumexp : torch.Tensor
        Saved (global) log-sum-exp, ``(b, h, s)``.
    scale : float
        Softmax scale.
    *_ : object
        Unused; interface parity with the other cores.
    dropout_p : float, optional
        Must be 0.
    seed : int, optional
        Unused.
    rng_state : torch.Tensor, optional
        Unused: there is no dropout.
    layout : {"bhsd", "bshd"}, optional
        Layout of the tensors and of the returned gradients. Default ``"bhsd"``.
    **__ : object
        Unused; interface parity with the other cores.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        Gradients ``(dq, dk, dv)`` in ``layout``.

    Raises
    ------
    ValueError
        If ``dropout_p`` is not 0.
    RuntimeError
        If the installed TE is not the pinned :data:`TE_FP8_VERSION`.
    """
    _check_version()
    _check_no_dropout(dropout_p)
    b, h, s_q, s_kv, d = cudnn._shape(q, k, layout)
    q_b, k_b, v_b, o_b, do_b = (
        cudnn._to_bshd(t, layout) for t in (q, k, v, out, grad_out)
    )
    device = q.device
    st = _state(device)
    qkv_dtype, grad_dtype = _fp8_dtypes()

    q8, k8, v8, qkv_layout, scale_inv_format = _quantize_qkv(q_b, k_b, v_b, device)
    do8 = _cs_quantizer(grad_dtype, device)(do_b)
    if not _o_in_f16():
        o_arg: Any = _cs_quantizer(qkv_dtype, device)(o_b)
    else:
        o_arg = o_b

    backend = _backend(qkv_dtype, q.dtype, h, s_q, s_kv, d, dropout_p, b)
    cu_q = cudnn._full_cu_seqlens(b, s_q, device)
    cu_kv = cudnn._full_cu_seqlens(b, s_kv, device)
    # cuDNN's bwd needs the LSE as (b, h, s_q, 1) in fp32.
    lse = logsumexp.to(torch.float32)
    if lse.dim() == 3:
        lse = lse.unsqueeze(-1)
    aux = [lse.contiguous(), torch.zeros(2, dtype=torch.int64, device=device)]

    # The first backward on a device runs twice: the first pass only measures dP's
    # amax, because quantizing with the initial scale of 1 flushes a small dP to zero.
    for _pass in range(1 if st.calibrated else 2):
        dq, dk, dv, *_rest = cudnn._te_call(
            fused_attn_bwd,
            required={
                "max_seqlen_q": s_q,
                "max_seqlen_kv": s_kv,
                "cu_seqlens_q": cu_q,
                "cu_seqlens_kv": cu_kv,
                "q": q8,
                "k": k8,
                "v": v8,
                "o": o_arg,
                "d_o": do8,
                "fake_dtype": q_b.dtype,
                "aux_ctx_tensors": aux,
                "fused_attention_backend": backend,
                "attn_scale": scale,
                "dropout": dropout_p,
                "qkv_layout": qkv_layout,
                "attn_bias_type": "no_bias",
                "attn_mask_type": "no_mask",
                "window_size": (-1, -1),
            },
            optional={
                "dqkv_dtype": cudnn.TE_DType[q_b.dtype],
                "cu_seqlens_q_padded": None,
                "cu_seqlens_kv_padded": None,
                "s_quantizer": st.s_quantizer(),
                "dp_quantizer": st.dp_quantizer(),
                "dqkv_quantizer": _cs_quantizer(grad_dtype, device),
                "fast_zero_fill": True,
                "o_format": "bshd",
                "do_format": "bshd",
                "dqkv_layout": _LAYOUT,
                "qkv_scale_inv_format": scale_inv_format,
                "do_scale_inv_format": None,
                "softmax_type": "vanilla",
                "bottom_right_diagonal": None,
                "deterministic": False,
                "cuda_graph": False,
            },
        )
        st.update_dp()
    st.calibrated = True
    return (
        _from_bshd(_dequant(dq, q_b), layout),
        _from_bshd(_dequant(dk, k_b), layout),
        _from_bshd(_dequant(dv, v_b), layout),
    )
