"""FP8 attention through ``te.DotProductAttention`` (``JIGSAW_TE_CORE=dpa_fp8``).

The selection and rejection tests run anywhere. The GPU tests need
``transformer_engine`` and a GPU whose cuDNN serves FP8 fused attention (sm90 and
sm100, not sm12x); they skip otherwise. They compare against the ``sdpa`` backend, so
the tolerances are those of 8-bit attention inputs.
"""

import pytest
import torch
import torch.distributed as dist

import jigsaw
from jigsaw.modules.attention import _attention as attention
from jigsaw.modules.attention._functional.cores import te as te_cores
from jigsaw.modules.attention._functional.cores.te import dpa_fp8
from tests.parity import all_ranks_ok, assert_close

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def solo_group():
    """A 1-rank process group for the current rank (no cross-rank coupling)."""
    if not dist.is_initialized():
        pytest.skip("needs an initialized process group")
    me = dist.get_rank()
    mine = None
    for r in range(dist.get_world_size()):
        group = dist.new_group(ranks=[r])
        if r == me:
            mine = group
    return mine


def _build_attn(attn_backend, device, group, **overrides):
    """Non-ring ``DistributedAttention`` wired to a 1-rank ``group``."""
    kwargs = dict(
        in_dim=256,
        embed_dim=256,
        out_dim=256,
        heads=2,
        dropout_p=0.0,
        local_rank=0,
        device=device,
        spatial_group=group,
        channel_group=group,
        ring=False,
        attn_backend=attn_backend,
    )
    kwargs.update(overrides)
    return attention.DistributedAttention(**kwargs)


class TestSelection:
    def test_requested_only_by_env(self, monkeypatch):
        monkeypatch.delenv("JIGSAW_TE_CORE", raising=False)
        assert not dpa_fp8.dpa_fp8_requested()
        monkeypatch.setenv("JIGSAW_TE_CORE", "cudnn")
        assert not dpa_fp8.dpa_fp8_requested()
        monkeypatch.setenv("JIGSAW_TE_CORE", "dpa_fp8")
        assert dpa_fp8.dpa_fp8_requested()

    def test_update_bwd_scales_switch(self, monkeypatch):
        monkeypatch.delenv("JIGSAW_TE_FP8_UPDATE_BWD_SCALES", raising=False)
        assert dpa_fp8.dpa_fp8_update_bwd_scales()
        monkeypatch.setenv("JIGSAW_TE_FP8_UPDATE_BWD_SCALES", "1")
        assert dpa_fp8.dpa_fp8_update_bwd_scales()
        monkeypatch.setenv("JIGSAW_TE_FP8_UPDATE_BWD_SCALES", "0")
        assert not dpa_fp8.dpa_fp8_update_bwd_scales()

    def test_reduce_amax_switch(self, monkeypatch):
        monkeypatch.delenv("JIGSAW_TE_FP8_REDUCE_AMAX", raising=False)
        assert dpa_fp8.dpa_fp8_reduce_amax()
        monkeypatch.setenv("JIGSAW_TE_FP8_REDUCE_AMAX", "0")
        assert not dpa_fp8.dpa_fp8_reduce_amax()

    @pytest.mark.parametrize(
        "installed,expected",
        [
            ("2.16.0+4220403e", (2, 16)),
            ("2.11.0", (2, 11)),
            ("3.0", (3, 0)),
            ("dev", (0, 0)),
        ],
    )
    def test_te_version_parsing(self, monkeypatch, installed, expected):
        monkeypatch.setattr(dpa_fp8.importlib.metadata, "version", lambda _: installed)
        assert dpa_fp8._te_version() == expected

    def test_te_version_without_te(self, monkeypatch):
        def missing(_):
            raise dpa_fp8.importlib.metadata.PackageNotFoundError

        monkeypatch.setattr(dpa_fp8.importlib.metadata, "version", missing)
        assert dpa_fp8._te_version() == (0, 0)

    def test_select_core_refuses_dpa_fp8(self, monkeypatch):
        """No core module runs dpa_fp8; returning one would silently run it in bf16."""
        monkeypatch.setenv("JIGSAW_TE_CORE", "dpa_fp8")
        with pytest.raises(ValueError, match="dpa_fp8 only serves the plain"):
            te_cores.select_core(CPU)

    def test_head_dim_check_uses_cudnn_limits(self, monkeypatch):
        monkeypatch.setenv("JIGSAW_TE_CORE", "dpa_fp8")
        te_cores.check_head_dim(64, CPU)
        with pytest.raises(ValueError, match="cuDNN core"):
            te_cores.check_head_dim(60, CPU)

    def test_ring_config_refuses_dpa_fp8(self, monkeypatch):
        """A TE ring config would run the bf16 cuDNN core under dpa_fp8."""
        from jigsaw.modules.attention import _config as attention_config

        monkeypatch.setenv("JIGSAW_TE_CORE", "dpa_fp8")
        monkeypatch.setattr(te_cores, "TE_CORE_AVAILABLE", True)
        for select in (
            attention_config._select_attn_core_forward_fn,
            attention_config._select_attn_core_backward_fn,
        ):
            with pytest.raises(ValueError, match="dpa_fp8 only serves the plain"):
                select(CPU, attention_config.AttnBackend.TE)

    def test_unknown_override_lists_every_core(self, monkeypatch):
        monkeypatch.setenv("JIGSAW_TE_CORE", "nonsense")
        with pytest.raises(ValueError, match="dpa_fp8") as err:
            te_cores.select_core(CPU)
        for name in ("cudnn", "flash", "cudnn_fp8", "dpa_fp8"):
            assert name in str(err.value)

    def test_default_selection_never_picks_dpa_fp8(self, monkeypatch):
        monkeypatch.delenv("JIGSAW_TE_CORE", raising=False)
        assert not dpa_fp8.dpa_fp8_requested()

    def test_bwd_scale_update_queues_once_per_backward(self, monkeypatch):
        """The private autograd APIs the queue relies on still work (CPU, no TE).

        ``torch._C._current_graph_task_id`` and the execution engine's
        ``queue_callback`` are not public; a PyTorch upgrade that drops them must
        fail here rather than in training.
        """
        calls = []
        monkeypatch.setattr(dpa_fp8, "_update_te_bwd_scales", lambda: calls.append(1))
        for step in range(2):
            x = torch.randn(4, requires_grad=True)
            a, b = x * 2, x * 3
            a.register_hook(dpa_fp8._bwd_scale_update_hook)
            b.register_hook(dpa_fp8._bwd_scale_update_hook)
            (a + b).sum().backward()
            assert len(calls) == step + 1, f"step {step}: {len(calls)} updates"
            assert dpa_fp8._bwd_update_task is None

    def test_functorch_wrapped_detects_vmap(self):
        """``run_attention`` picks its path with ``_functorch_wrapped``."""
        x = torch.randn(3, 2)
        assert not dpa_fp8._functorch_wrapped(x)
        seen = []
        torch.vmap(lambda t: seen.append(dpa_fp8._functorch_wrapped(t)) or t)(x)
        assert seen == [True]


class TestRejections:
    """``dpa_fp8`` serves the plain path only: ring and Ulysses need the softmax LSE."""

    @pytest.fixture(autouse=True)
    def _dpa_fp8(self, monkeypatch):
        monkeypatch.setenv("JIGSAW_TE_CORE", "dpa_fp8")
        monkeypatch.setattr(attention, "JIGSAW_TE_AVAILABLE", True)

    @pytest.mark.parametrize("mode", ["ring", "ulysses"])
    def test_sequence_parallel_raises(self, device, solo_group, mode):
        with pytest.raises(ValueError, match="dpa_fp8 only serves the plain"):
            _build_attn("te", device, solo_group, **{mode: True})

    def test_other_backends_ignore_the_env(self, device, solo_group):
        model = _build_attn("sdpa", device, solo_group)
        assert not model.te and not hasattr(model, "_te_dpa")


@pytest.fixture(scope="module")
def _fp8_dpa_supported():
    """Skip unless TE's FP8 fused attention runs on this GPU.

    Probes TE directly (no jigsaw code), so a skip means the GPU or the TE build
    cannot serve FP8 attention, never that jigsaw is broken.
    """
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import DelayedScaling

    try:
        dpa = te.DotProductAttention(
            2, 128, qkv_format="bshd", attn_mask_type="no_mask"
        )
        q = torch.randn(
            1, 128, 2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        with te.autocast(
            enabled=True, recipe=DelayedScaling(fp8_dpa=True, reduce_amax=False)
        ):
            out = dpa(q, q, q)
        out.float().sum().backward()
        torch.cuda.synchronize()
    except Exception as err:
        pytest.skip(f"FP8 fused attention not available here: {type(err).__name__}")


def _rel_norm(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float().norm() / b.float().norm()).item()


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.mark.te_required
@pytest.mark.gpu_required
@pytest.mark.usefixtures("_fp8_dpa_supported")
class TestDpaFp8OnGpu:
    @pytest.fixture(autouse=True)
    def _dpa_fp8(self, monkeypatch):
        # One independent attention per rank (solo groups): no amax reduction.
        monkeypatch.setenv("JIGSAW_TE_CORE", "dpa_fp8")
        monkeypatch.delenv("JIGSAW_TE_FP8_REDUCE_AMAX", raising=False)

    def _pair(self, device, group):
        """An FP8 module and an ``sdpa`` module with identical weights."""
        torch.manual_seed(0)
        fp8 = _build_attn("te", device, group)
        ref = _build_attn("sdpa", device, group)
        state = {k: v for k, v in fp8.state_dict().items() if "_te_dpa" not in k}
        ref.load_state_dict(state)
        return fp8, ref

    def test_wiring(self, device, solo_group):
        model = _build_attn("te", device, solo_group)
        assert (
            model.attn_core.__func__ is attention.DistributedAttention._te_dpa_fp8_core
        )
        assert model._te_fp8_recipe.fp8_dpa is True
        # A layer on one rank has nothing to reduce; TE would read None as world.
        assert model._te_fp8_reduce_amax is False
        assert model._te_amax_group is None
        assert not getattr(model._te_fp8_recipe, "fp8_mha", False)
        fixed = dpa_fp8._te_version() >= dpa_fp8._FIXED_S_MIN_TE
        assert model._te_fp8_fixed_s is fixed
        assert model._te_fp8_recipe.custom() is fixed

    @pytest.mark.skipif(
        dpa_fp8._te_version() < dpa_fp8._FIXED_S_MIN_TE,
        reason="S's scale can only be fixed through CustomRecipe on TE >= 2.16",
    )
    def test_s_scale_stays_at_e4m3_max(self, device, solo_group):
        """TE must use our fixed S quantizer, not derive S's scale from the amax."""
        from transformer_engine.pytorch.attention.dot_product_attention.utils import (
            META_S,
        )

        model = _build_attn("te", device, solo_group).to(torch.bfloat16)
        for step in range(3):
            torch.manual_seed(step)
            model(torch.randn(2, 256, 256, device=device, dtype=torch.bfloat16))
        s_quantizer = model._te_dpa.quantizers["scaling_fwd"][META_S]
        assert s_quantizer.scale.item() == 448.0

    def test_attention_runs_fp8(self, device, solo_group):
        """The non-distributed ``Attention`` runs the same FP8 core, not bf16 cuDNN."""
        dist_model = _build_attn("te", device, solo_group)
        model = attention.Attention(
            in_dim=256,
            embed_dim=256,
            out_dim=256,
            heads=2,
            device=device,
            attn_backend="te",
        )
        assert (
            model.attn_core.__func__ is attention.DistributedAttention._te_dpa_fp8_core
        )
        assert not hasattr(model, "te_core")

        with torch.no_grad():
            model.qkv.weight.copy_(dist_model.qkv.weight)
            model.head_concat.weight.copy_(dist_model.head_concat.weight)
            model.head_concat.bias.copy_(dist_model.head_concat.bias)
        dist_model, model = dist_model.to(torch.bfloat16), model.to(torch.bfloat16)
        x = torch.randn(2, 256, 256, device=device, dtype=torch.bfloat16)
        # Both start from fresh FP8 state, so the first call matches.
        assert_close(
            "Attention vs DistributedAttention (dpa_fp8)",
            model(x),
            dist_model(x),
            atol=1e-3,
            rtol=1e-2,
            device=device,
            group=solo_group,
        )

    def test_state_dict_round_trip_after_forward(self, device, solo_group, monkeypatch):
        """TE pickles the recipe into the extra state once FP8 has run.

        The state must survive ``torch.save`` and load into a fresh module, which
        then continues exactly like the original (same weights and FP8 scales).
        TE >= 2.21 loads that pickle only with ``NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1``;
        this checkpoint is the test's own.
        """
        import io

        monkeypatch.setenv("NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE", "1")

        model = _build_attn("te", device, solo_group).to(torch.bfloat16)
        for step in range(2):
            torch.manual_seed(step)
            x = torch.randn(2, 256, 256, device=device, dtype=torch.bfloat16)
            model(x.requires_grad_()).sum().backward()
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        state = torch.load(buffer, weights_only=False)

        torch.manual_seed(123)
        fresh = _build_attn("te", device, solo_group).to(torch.bfloat16)
        fresh.load_state_dict(state)
        x = torch.randn(2, 256, 256, device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            assert_close(
                "dpa_fp8 module restored from state_dict",
                fresh(x),
                model(x),
                atol=1e-3,
                rtol=1e-2,
                device=device,
                group=solo_group,
            )

    def test_attn_mask_raises(self, device, solo_group):
        model = _build_attn("te", device, solo_group)
        q = torch.randn(1, 16, 2, 128, device=device, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="attn_mask"):
            model._te_dpa_fp8_core(
                q, q, q, attn_mask=torch.zeros(16, 16, device=device)
            )

    def test_forward_backward_matches_sdpa(self, device, solo_group):
        fp8, ref = self._pair(device, solo_group)
        x = torch.randn(2, 256, 256, device=device, dtype=torch.bfloat16)
        g = torch.randn_like(x)
        grads = []
        outs = []
        for model in (fp8, ref):
            model = model.to(torch.bfloat16)
            xi = x.clone().requires_grad_()
            out = model(xi)
            out.backward(g)
            outs.append(out.detach())
            grads.append(xi.grad)
        assert torch.isfinite(outs[0]).all() and torch.isfinite(grads[0]).all()
        assert _rel(outs[0], outs[1]) < 0.1
        assert _rel(grads[0], grads[1]) < 0.25

    @pytest.mark.xfail(
        dpa_fp8._te_version() < dpa_fp8._FIXED_S_MIN_TE,
        reason="TE < 2.16 derives S's scale from the softmax amax: diffuse inputs saturate",
        strict=True,
    )
    def test_repeated_calls_stay_close(self, device, solo_group):
        """The amax history updates between calls; later calls must not drift off.

        The random inputs give diffuse attention, where an amax-derived S scale
        saturates from the second call on; a fixed S scale keeps every call close.
        """
        fp8, ref = self._pair(device, solo_group)
        fp8, ref = fp8.to(torch.bfloat16), ref.to(torch.bfloat16)
        for step in range(4):
            torch.manual_seed(step)
            x = torch.randn(2, 256, 256, device=device, dtype=torch.bfloat16)
            assert _rel(fp8(x), ref(x)) < 0.1, f"step {step}"

    def test_small_cotangent_keeps_input_grad(self, device, solo_group):
        """TE issue #3778: with a tiny cotangent the backward scales must update.

        Step 0 runs with TE's initial backward scale (1.0) and may lose the whole
        gradient; from step 1 on the input gradient must track ``sdpa``.
        """
        fp8, ref = self._pair(device, solo_group)
        assert fp8._te_update_bwd_scales
        fp8, ref = fp8.to(torch.bfloat16), ref.to(torch.bfloat16)
        for step in range(4):
            torch.manual_seed(step)
            x = torch.randn(2, 256, 256, device=device, dtype=torch.bfloat16)
            x1, x2 = x.clone().requires_grad_(), x.clone().requires_grad_()
            y1, y2 = fp8(x1), ref(x2)
            g = torch.randn_like(y1) * 1e-5
            y1.backward(g)
            y2.backward(g)
            if step > 0:
                assert 0.9 < _rel_norm(x1.grad, x2.grad) < 1.1, f"step {step}"

    def test_bwd_scale_update_once_per_backward(self, device, solo_group, monkeypatch):
        """Three FP8 layers in one graph: one backward-scale update per backward."""
        calls = []
        monkeypatch.setattr(dpa_fp8, "_update_te_bwd_scales", lambda: calls.append(1))
        torch.manual_seed(0)
        layers = [
            _build_attn("te", device, solo_group).to(torch.bfloat16) for _ in range(3)
        ]
        for step in range(2):
            x = torch.randn(2, 256, 256, device=device, dtype=torch.bfloat16)
            for layer in layers:
                x = layer(x)
            x.sum().backward()
            assert len(calls) == step + 1, f"step {step}: {len(calls)} updates"

    def test_layers_share_one_recipe(self, device, solo_group):
        """One recipe object for every layer: a recipe per layer costs host time."""
        a, b = (_build_attn("te", device, solo_group) for _ in range(2))
        assert a._te_fp8_recipe is b._te_fp8_recipe

    def test_vmap_matches_sdpa(self, device, solo_group, monkeypatch):
        """Under ``torch.vmap`` the core folds the samples into the batch.

        Forward and backward against ``sdpa`` on the same samples, and still one
        backward-scale update per backward.
        """
        calls = []
        update = dpa_fp8._update_te_bwd_scales
        monkeypatch.setattr(
            dpa_fp8, "_update_te_bwd_scales", lambda: (calls.append(1), update())
        )
        fp8, ref = self._pair(device, solo_group)
        fp8, ref = fp8.to(torch.bfloat16), ref.to(torch.bfloat16)
        x = torch.randn(3, 2, 256, 256, device=device, dtype=torch.bfloat16)
        g = torch.randn_like(x)
        outs, grads = [], []
        for model in (fp8, ref):
            xi = x.clone().requires_grad_()
            out = torch.vmap(model)(xi)
            out.backward(g)
            outs.append(out.detach())
            grads.append(xi.grad)
        assert len(calls) == 1, f"{len(calls)} backward-scale updates"
        assert _rel(outs[0], outs[1]) < 0.1
        assert _rel(grads[0], grads[1]) < 0.25

    def test_reduce_amax_off_is_wired(self, device, solo_group, monkeypatch):
        monkeypatch.setenv("JIGSAW_TE_FP8_REDUCE_AMAX", "0")
        model = _build_attn("te", device, solo_group)
        assert model._te_fp8_reduce_amax is False
        assert model._te_amax_group is None

    def test_update_bwd_scales_off_is_wired(self, device, solo_group, monkeypatch):
        monkeypatch.setenv("JIGSAW_TE_FP8_UPDATE_BWD_SCALES", "0")
        assert not _build_attn("te", device, solo_group)._te_update_bwd_scales

    def test_no_grad_forward(self, device, solo_group):
        fp8, _ = self._pair(device, solo_group)
        fp8 = fp8.to(torch.bfloat16)
        x = torch.randn(2, 256, 256, device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            out = fp8(x)
        assert not out.requires_grad and torch.isfinite(out).all()


@pytest.mark.dist(4)
class TestAmaxGroup:
    """``dpa_fp8_amax_group`` is the channel group, never the world group."""

    def test_channel_group(self, device):
        mesh = jigsaw.make_process_mesh({"row": 2, "col": 2}, device_type=device.type)
        ok = dpa_fp8.dpa_fp8_amax_group(mesh["col"]) is mesh["col"]
        assert all_ranks_ok(ok, device, dist.group.WORLD), "not the channel group"

    def test_single_channel_rank_reduces_nothing(self, device):
        """Spatial ranks and replicas keep their scales local."""
        mesh = jigsaw.make_process_mesh(
            {"dp": 2, "row": 2, "col": 1},
            model_parallel_axes=("row", "col"),
            device_type=device.type,
        )
        ok = dpa_fp8.dpa_fp8_amax_group(mesh["col"]) is None
        assert all_ranks_ok(ok, device, dist.group.WORLD), "a 1-rank group reduces"


def _same_on_all_ranks(t: torch.Tensor, group: dist.ProcessGroup) -> bool:
    """Whether ``t`` is bitwise equal on every rank of ``group``."""
    parts = [torch.empty_like(t) for _ in range(group.size())]
    dist.all_gather(parts, t.contiguous(), group=group)
    return all(torch.equal(p, parts[0]) for p in parts)


@pytest.mark.dist(4)
@pytest.mark.te_required
@pytest.mark.gpu_required
@pytest.mark.usefixtures("_fp8_dpa_supported")
class TestAmaxReductionOnGpu:
    """TE's amax all-reduce runs over the channel group and no wider.

    Every rank scales its input and cotangent by a different factor, so every
    rank records a different local amax. With the reduction the channel ranks
    must end up with identical scales while the two spatial rows keep different
    ones; without it the channel ranks must differ too, which shows the probe
    can see a missing reduction.
    """

    @pytest.mark.parametrize("reduce", [True, False], ids=["reduce", "local"])
    def test_scales_shared_over_channel_group_only(self, device, monkeypatch, reduce):
        from transformer_engine.pytorch.attention.dot_product_attention.utils import (
            META_DO,
            META_QKV,
        )

        monkeypatch.setenv("JIGSAW_TE_CORE", "dpa_fp8")
        monkeypatch.setenv("JIGSAW_TE_FP8_REDUCE_AMAX", "1" if reduce else "0")
        mesh = jigsaw.make_process_mesh({"row": 2, "col": 2}, device_type=device.type)
        world = dist.group.WORLD
        torch.manual_seed(mesh["col"].rank())
        model = attention.DistributedAttention(
            in_dim=256,
            embed_dim=256,
            out_dim=256,
            heads=4,
            dropout_p=0.0,
            local_rank=mesh["col"].rank(),
            device=device,
            spatial_group=mesh["row"],
            channel_group=mesh["col"],
            ring=False,
            attn_backend="te",
        ).to(torch.bfloat16)
        wired = model._te_fp8_reduce_amax is reduce and (
            model._te_amax_group is (mesh["col"] if reduce else None)
        )
        assert all_ranks_ok(wired, device, world), "amax group not wired"

        factor = 1.0 + dist.get_rank()
        torch.manual_seed(0)
        x = torch.randn(2, 128, 128, device=device, dtype=torch.bfloat16) * factor
        out = model(x.requires_grad_())
        out.backward(torch.randn_like(out) * factor)

        quantizers = model._te_dpa.quantizers
        scales = torch.stack(
            [
                quantizers["scaling_fwd"][META_QKV].scale.reshape(()),
                quantizers["scaling_bwd"][META_DO].scale.reshape(()),
            ]
        ).float()
        updated = bool((scales != 1.0).all())
        assert all_ranks_ok(updated, device, world), (
            f"forward or backward scale never updated: {scales.tolist()}"
        )
        channel_same = _same_on_all_ranks(scales, mesh["col"])
        rows_same = _same_on_all_ranks(scales, mesh["row"])
        if reduce:
            ok, what = channel_same and not rows_same, "shared over channel only"
        else:
            ok, what = not channel_same, "local to each rank"
        assert all_ranks_ok(ok, device, world), (
            f"scales not {what}: channel_same={channel_same}, rows_same={rows_same}"
        )
