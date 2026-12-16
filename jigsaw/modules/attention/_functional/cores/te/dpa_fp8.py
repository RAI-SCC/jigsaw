"""FP8 attention through TE's own ``te.DotProductAttention`` (``JIGSAW_TE_CORE=dpa_fp8``).

Not a core like :mod:`.cudnn` or :mod:`.cudnn_fp8`: the module is stateful (TE keeps
each layer's FP8 scales) and returns no softmax LSE, so it serves only the plain
attention path of ``DistributedAttention`` and ``Attention``, which own the module and
call :func:`run_attention`. This file holds the settings (:func:`dpa_fp8_requested`,
:func:`dpa_fp8_update_bwd_scales`, :func:`dpa_fp8_reduce_amax`,
:func:`dpa_fp8_amax_group`), the recipe (:func:`dpa_fp8_recipe`) and the call itself,
including ``torch.vmap`` support and the once-per-backward refresh of TE's backward
scales.

:class:`_FixedSQuantizerFactory` is pickled by TE into every FP8 attention module's
extra state, so its import path is part of the checkpoint format: moving or renaming
it breaks loading older checkpoints unless an alias stays at the old path.
"""

from __future__ import annotations

import importlib.metadata
import os
import warnings
from collections.abc import Callable
from typing import Any, cast

import torch
import torch.distributed as dist

#: The variable that picks the TE core; ``dpa_fp8`` is one of its values.
_ENV_OVERRIDE = "JIGSAW_TE_CORE"
_DPA_FP8 = "dpa_fp8"
_ENV_UPDATE_BWD = "JIGSAW_TE_FP8_UPDATE_BWD_SCALES"
_ENV_REDUCE_AMAX = "JIGSAW_TE_FP8_REDUCE_AMAX"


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
#: ``dpa_fp8_recipe`` results by ``reduce_amax``, shared by every layer.
_recipes: dict[bool, tuple[Any, bool]] = {}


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


class _FixedSQuantizerFactory:
    """``CustomRecipe`` quantizer factory: S at a fixed E4M3-max scale, the rest delayed.

    A module-level class, not a closure: TE pickles the recipe into each module's
    extra state, so ``state_dict`` and checkpoints need it to be picklable. The
    pickle stores this class by import path, which therefore must not change.

    Parameters
    ----------
    delayed : DelayedScalingRequest
        Request returned for every tensor other than S.
    """

    def __init__(self, delayed: Any) -> None:
        self.delayed = delayed

    def __call__(self, role: Any) -> Any:
        """Return the quantizer, or quantizer request, for ``role``.

        Parameters
        ----------
        role : QuantizerRole or None
            Tensor the quantizer is for.

        Returns
        -------
        Float8Quantizer or DelayedScalingRequest
            A fixed-scale E4M3 quantizer for DPA's S, ``delayed`` otherwise.
        """
        if role is not None and role.module_type == "dpa" and role.tensor_type == "s":
            import transformer_engine_torch as tex
            from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer

            device = torch.device("cuda", torch.cuda.current_device())
            return Float8Quantizer(
                scale=torch.full((1,), _E4M3_MAX, device=device),
                amax=torch.zeros(1, device=device),
                fp8_dtype=tex.DType.kFloat8E4M3,
            )
        return self.delayed


def dpa_fp8_recipe(reduce_amax: bool) -> tuple[Any, bool]:
    """Return the FP8 recipe for ``dpa_fp8`` and whether S's scale is fixed.

    Every call with the same ``reduce_amax`` returns the same recipe object: TE
    keys its autocast state on the recipe, and one recipe per layer costs host
    time on every call.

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
    if reduce_amax not in _recipes:
        _recipes[reduce_amax] = _build_dpa_fp8_recipe(reduce_amax)
    return _recipes[reduce_amax]


def _build_dpa_fp8_recipe(reduce_amax: bool) -> tuple[Any, bool]:
    """Build the recipe :func:`dpa_fp8_recipe` returns.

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
        from transformer_engine.common.recipe import CustomRecipe
        from transformer_engine.pytorch.quantization import DelayedScalingRequest

        delayed = DelayedScalingRequest(
            fp8_format=Format.HYBRID, reduce_amax=reduce_amax
        )
        recipe = CustomRecipe(
            qfactory=_FixedSQuantizerFactory(delayed),
            fp8_format=Format.HYBRID,
            fp8_dpa=True,
        )
        return recipe, True

    if not _warned_fixed_s:
        _warned_fixed_s = True
        warnings.warn(
            f"{_ENV_OVERRIDE}=dpa_fp8 on transformer_engine {_te_version()} "
            f"(< {_FIXED_S_MIN_TE}): S's FP8 scale follows the softmax amax and "
            "saturates diffuse attention; prefer a newer TE or JIGSAW_TE_CORE=cudnn_fp8.",
            stacklevel=3,
        )
    delayed_recipe = DelayedScaling(
        fp8_format=Format.HYBRID, fp8_dpa=True, reduce_amax=reduce_amax
    )
    return delayed_recipe, False


def _update_te_bwd_scales() -> None:
    """Run TE's backward delayed-scaling update (amax reduction and scale refresh).

    TE only triggers it from the backward of its Linear-family modules, so a
    ``te.DotProductAttention`` that is the only TE module in its autocast region
    keeps its backward scales at 1.0 and loses small gradients (TE issue #3778).
    The update covers every FP8 module in TE's global state, so it must run once
    per step: see :func:`dpa_fp8_update_bwd_scales` and
    :func:`_queue_te_bwd_scale_update`.
    """
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager

    FP8GlobalStateManager.reduce_and_update_fp8_tensors(forward=False)


#: Backward pass (autograd graph task id) whose scale update is already queued.
_bwd_update_task: int | None = None


def _queue_te_bwd_scale_update() -> None:
    """Queue :func:`_update_te_bwd_scales` to run once, when this backward pass ends.

    Every FP8 attention backward calls this; only the first call of a backward pass
    queues the update. Running it per call would update every module's scales and
    push its amax history once per attention layer instead of once per step.
    Keyed on the graph task id, so a backward that raises does not block the next.
    Relies on two private PyTorch APIs (``torch._C._current_graph_task_id`` and the
    execution engine's ``queue_callback``), covered by a test.
    """
    global _bwd_update_task
    task = torch._C._current_graph_task_id()
    if task == _bwd_update_task:
        return
    _bwd_update_task = task

    def run() -> None:
        global _bwd_update_task
        _bwd_update_task = None
        _update_te_bwd_scales()

    torch.autograd.Variable._execution_engine.queue_callback(run)


def _bwd_scale_update_hook(_grad: torch.Tensor) -> None:
    """Gradient hook on the FP8 attention output: queue the backward scale update."""
    _queue_te_bwd_scale_update()


def _functorch_wrapped(*tensors: torch.Tensor) -> bool:
    """Whether any tensor is wrapped by a ``torch.func`` transform (e.g. ``vmap``)."""
    return any(torch._C._functorch.is_functorch_wrapped_tensor(t) for t in tensors)


class _TEDotProductAttentionFP8(torch.autograd.Function):
    """One autograd node around a ``te.DotProductAttention`` call.

    Only used under ``torch.func`` transforms, since the extra node costs host time.
    TE's module reads tensor storage, which ``torch.vmap`` (torch-blue's weight
    samples) forbids; :meth:`vmap` folds the vmapped axis into the batch instead.
    The forward builds TE's own graph on detached inputs and the backward runs
    it with :func:`torch.autograd.grad`, then queues the once-per-backward scale refresh.
    """

    @staticmethod
    def forward(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn: Callable[..., torch.Tensor],
        stash: list,
        need_grad: bool,
        update_bwd: bool,
    ) -> torch.Tensor:
        """Run ``attn(q, k, v)``; with ``need_grad``, keep its graph in ``stash``.

        Parameters
        ----------
        q, k, v : torch.Tensor
            Query/key/value tensors in ``bshd`` format.
        attn : Callable[..., torch.Tensor]
            The FP8 ``te.DotProductAttention`` call.
        stash : list
            Fresh per call; receives the inputs and output of TE's graph.
        need_grad : bool
            Whether the caller records gradients.
        update_bwd : bool
            Whether the backward refreshes TE's backward scales itself.

        Returns
        -------
        torch.Tensor
            Attention output, ``[batch, seq, heads * head_dim]``.
        """
        if not need_grad:
            return attn(q, k, v)
        with torch.enable_grad():
            leaves = [t.detach().requires_grad_() for t in (q, k, v)]
            out = attn(*leaves)
        stash.append((leaves, out))
        return out.detach()

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple, output: torch.Tensor) -> None:
        """Keep TE's graph for :meth:`backward`."""
        stash = inputs[4]
        ctx.update_bwd = inputs[6]
        if stash:
            ctx.leaves, ctx.out = stash.pop()

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        """dq/dk/dv from TE's own backward."""
        dq, dk, dv = torch.autograd.grad(ctx.out, ctx.leaves, grad_out)
        if ctx.update_bwd:
            _queue_te_bwd_scale_update()
        return dq, dk, dv, None, None, None, None

    @staticmethod
    def vmap(
        info: Any,
        in_dims: tuple[int | None, ...],
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn: Callable[..., torch.Tensor],
        stash: list,
        need_grad: bool,
        update_bwd: bool,
    ) -> tuple[torch.Tensor, int]:
        """Fold the vmapped (samples) axis into the batch, run one call, unfold."""
        q, k, v = (
            t.movedim(d, 0) if d is not None else t.expand(info.batch_size, *t.shape)
            for t, d in zip((q, k, v), in_dims[:3], strict=True)
        )
        samples = q.shape[0]
        out = _TEDotProductAttentionFP8.apply(
            q.flatten(0, 1),
            k.flatten(0, 1),
            v.flatten(0, 1),
            attn,
            stash,
            need_grad,
            update_bwd,
        )
        return out.unflatten(0, (samples, -1)), 0


def run_attention(
    attn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    update_bwd_scales: bool,
) -> torch.Tensor:
    """Run the FP8 ``te.DotProductAttention`` call ``attn`` on ``q``, ``k``, ``v``.

    Called directly, with a gradient hook that queues the backward-scale refresh.
    Under a ``torch.func`` transform the call goes through
    :class:`_TEDotProductAttentionFP8`, which TE needs for ``torch.vmap``.

    Parameters
    ----------
    attn : Callable
        ``te.DotProductAttention`` under ``te.autocast`` with the layer's recipe.
    q, k, v : torch.Tensor
        Query/key/value tensors in ``bshd`` format.
    update_bwd_scales : bool
        Whether to refresh TE's backward scales once per backward
        (:func:`dpa_fp8_update_bwd_scales`).

    Returns
    -------
    torch.Tensor
        Attention output, ``[batch, seq, heads * head_dim]``.
    """
    if _functorch_wrapped(q, k, v):
        out = _TEDotProductAttentionFP8.apply(
            q, k, v, attn, [], torch.is_grad_enabled(), update_bwd_scales
        )
        return cast(torch.Tensor, out)
    out = attn(q, k, v)
    if update_bwd_scales and out.requires_grad:
        out.register_hook(_bwd_scale_update_hook)
    return out
