"""The FP8 cuDNN attention core (``JIGSAW_TE_CORE=cudnn_fp8``).

Selection and dP-state tests run anywhere. The numerical tests need
``transformer_engine`` and a GPU whose cuDNN serves FP8 fused attention (sm90 and
sm100); they skip otherwise, but an error raised by the core itself fails them. They
compare the core against the fp32 ``math`` core, and ``DistributedAttention`` against
a serial fp32 ``sdpa`` ``Attention``, so the tolerances are those of 8-bit inputs,
not of a bug-free fp32 kernel. Re-run them whenever the TE release
(``cudnn_fp8.TE_FP8_VERSION``) changes.
"""

import pytest
import torch
import torch.distributed as dist

from jigsaw.modules.attention import _attention as attention
from jigsaw.modules.attention._functional.cores import math as math_core
from jigsaw.modules.attention._functional.cores import te as te_cores
from tests.parity import all_ranks_ok

fp8 = te_cores.cudnn_fp8


@pytest.fixture(scope="module")
def _fp8_gpu():
    """Skip unless TE's FP8 attention API imports and the GPU is sm90 or sm100.

    Decided from the import and the GPU generation alone, never by calling the
    core: an error inside the core must fail the test, not turn into a skip.
    """
    if not fp8.CUDNN_FP8_CORE_AVAILABLE:
        pytest.skip("transformer_engine's FP8 fused-attention API does not import")
    major = torch.cuda.get_device_capability()[0]
    if torch.version.hip is not None or major not in te_cores._FP8_SM_MAJORS:
        pytest.skip(f"cuDNN has no FP8 fused attention on sm{major}x")


needs_fp8 = pytest.mark.usefixtures("_fp8_gpu")


class TestSelection:
    def test_env_selects_fp8_core(self, monkeypatch):
        monkeypatch.setenv("JIGSAW_TE_CORE", "cudnn_fp8")
        monkeypatch.setattr(fp8, "CUDNN_FP8_CORE_AVAILABLE", True)
        assert te_cores.select_core(torch.device("cpu")) is fp8

    def test_unavailable_te_raises(self, monkeypatch):
        monkeypatch.setenv("JIGSAW_TE_CORE", "cudnn_fp8")
        monkeypatch.setattr(fp8, "CUDNN_FP8_CORE_AVAILABLE", False)
        with pytest.raises(RuntimeError, match="FP8"):
            te_cores.select_core(torch.device("cpu"))

    def test_below_sm90_raises(self, monkeypatch):
        monkeypatch.setenv("JIGSAW_TE_CORE", "cudnn_fp8")
        monkeypatch.setattr(fp8, "CUDNN_FP8_CORE_AVAILABLE", True)
        monkeypatch.setattr(torch.version, "hip", None)
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda device=None: (8, 0)
        )
        with pytest.raises(RuntimeError, match="sm90"):
            te_cores.select_core(torch.device("cuda"))

    @pytest.mark.parametrize(
        "major,ok", [(8, False), (9, True), (10, True), (12, False)]
    )
    def test_supported_architectures(self, monkeypatch, major, ok):
        monkeypatch.setenv("JIGSAW_TE_CORE", "cudnn_fp8")
        monkeypatch.setattr(fp8, "CUDNN_FP8_CORE_AVAILABLE", True)
        monkeypatch.setattr(torch.version, "hip", None)
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda device=None: (major, 0)
        )
        if ok:
            assert te_cores.select_core(torch.device("cuda")) is fp8
        else:
            with pytest.raises(RuntimeError, match="sm90 or sm100"):
                te_cores.select_core(torch.device("cuda"))

    def test_default_selection_never_picks_fp8(self, monkeypatch):
        monkeypatch.delenv("JIGSAW_TE_CORE", raising=False)
        assert te_cores.select_core(torch.device("cpu")) is not fp8


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.mark.te_required
@pytest.mark.gpu_required
@needs_fp8
class TestNumerics:
    B, H, S, D = 2, 4, 256, 128

    def _inputs(self):
        torch.manual_seed(0)
        mk = lambda: torch.randn(  # noqa: E731
            self.B, self.H, self.S, self.D, device="cuda", dtype=torch.bfloat16
        )
        return mk(), mk(), mk()

    def test_forward_matches_math(self):
        q, k, v = self._inputs()
        scale = self.D**-0.5
        out, lse, rng = fp8.forward(q, k, v, scale, 0.0)
        ref_out, ref_lse, _ = math_core.forward(
            q.float(), k.float(), v.float(), scale, 0.0
        )
        assert rng is None and out.dtype == q.dtype and out.shape == q.shape
        assert lse.shape == ref_lse.shape
        assert _rel(out, ref_out) < 0.1
        # the ring merges chunks with this LSE: it must be the true log-sum-exp
        assert (lse.float() - ref_lse.float()).abs().max().item() < 0.1

    def test_backward_matches_math(self):
        q, k, v = self._inputs()
        scale = self.D**-0.5
        g = torch.randn_like(q)
        out, lse, _ = fp8.forward(q, k, v, scale, 0.0)
        dq, dk, dv = fp8.backward(g, q, k, v, out, lse, scale)
        ref = math_core.backward(
            g.float(), q.float(), k.float(), v.float(), out.float(), lse.float(), scale
        )
        for got, want in zip((dq, dk, dv), ref[:3], strict=True):
            assert got.shape == q.shape and got.dtype == q.dtype
            assert _rel(got, want) < 0.25

    def test_bshd_layout(self):
        q, k, v = (t.transpose(1, 2).contiguous() for t in self._inputs())
        scale = self.D**-0.5
        out, lse, _ = fp8.forward(q, k, v, scale, 0.0, layout="bshd")
        assert out.shape == q.shape and lse.shape == (self.B, self.H, self.S)


class TestDequant:
    """TE's outputs: plain 16-bit tensors pass through, quantized ones dequantize."""

    def test_plain_tensor_passes_through(self):
        like = torch.zeros(2, 3, dtype=torch.bfloat16)
        t = torch.ones(6, dtype=torch.bfloat16)
        out = fp8._dequant(t, like)
        assert out.shape == like.shape and out.dtype == like.dtype

    def test_plain_tensor_in_another_dtype_raises(self):
        like = torch.zeros(2, 3, dtype=torch.bfloat16)
        with pytest.raises(TypeError, match="plain"):
            fp8._dequant(torch.ones(6, dtype=torch.float32), like)

    def test_quantized_output_is_dequantized_to_the_target_dtype(self):
        class _Quantized:
            def dequantize(self, *, dtype):
                self.asked = dtype
                return torch.ones(6, dtype=dtype)

        like = torch.zeros(2, 3, dtype=torch.bfloat16)
        q = _Quantized()
        out = fp8._dequant(q, like)
        assert q.asked is torch.bfloat16 and out.shape == like.shape


class TestDpState:
    """dP's delayed scale: window max with one bit of headroom, no TE needed."""

    CPU = torch.device("cpu")

    def _record(self, st, amax):
        st.dp_amax.fill_(amax)
        st.update_dp()

    def test_initial_scales(self):
        st = fp8._State(self.CPU, history=4)
        assert st.s_scale.item() == 448.0 and st.dp_scale.item() == 1.0
        assert not st.calibrated

    def test_scale_follows_amax_with_headroom(self):
        st = fp8._State(self.CPU, history=4)
        self._record(st, 2.0)
        assert st.dp_scale.item() == pytest.approx(57344.0 / (2 * 2.0))
        assert st.dp_amax.item() == 0.0  # consumed

    def test_window_keeps_the_largest_amax(self):
        st = fp8._State(self.CPU, history=2)
        self._record(st, 4.0)
        self._record(st, 1.0)
        assert st.dp_scale.item() == pytest.approx(57344.0 / (2 * 4.0))
        self._record(st, 1.0)  # the 4.0 has left the window
        assert st.dp_scale.item() == pytest.approx(57344.0 / (2 * 1.0))

    def test_history_of_one_follows_the_last_call(self):
        st = fp8._State(self.CPU, history=1)
        self._record(st, 4.0)
        self._record(st, 1.0)
        assert st.dp_scale.item() == pytest.approx(57344.0 / 2.0)

    def test_zero_amax_keeps_the_scale(self):
        st = fp8._State(self.CPU, history=3)
        self._record(st, 2.0)
        before = st.dp_scale.item()
        for _ in range(5):
            self._record(st, 0.0)
        assert st.dp_scale.item() == before

    def test_history_env(self, monkeypatch):
        monkeypatch.delenv("JIGSAW_TE_FP8_DP_HISTORY", raising=False)
        assert fp8._dp_history() == 16
        monkeypatch.setenv("JIGSAW_TE_FP8_DP_HISTORY", "1")
        assert fp8._dp_history() == 1
        for bad in ("0", "-3", "many"):
            monkeypatch.setenv("JIGSAW_TE_FP8_DP_HISTORY", bad)
            with pytest.raises(ValueError, match="JIGSAW_TE_FP8_DP_HISTORY"):
                fp8._dp_history()


@pytest.mark.te_required
@pytest.mark.gpu_required
@needs_fp8
class TestFp8Regressions:
    B, H, S, D = 2, 4, 2048, 128

    def _qkv(self, q_scale: float = 1.0):
        torch.manual_seed(0)
        mk = lambda: torch.randn(  # noqa: E731
            self.B, self.H, self.S, self.D, device="cuda", dtype=torch.bfloat16
        )
        return mk() * q_scale, mk(), mk()

    def test_diffuse_attention_forward(self):
        """S is fixed at 448: diffuse attention over long sequences stays accurate.

        With a scale derived from the softmax amax the error was 0.2 to 0.8 from the
        second call on; the fixed scale keeps it at the 8-bit level on every call.
        """
        q, k, v = self._qkv(q_scale=0.5)  # near-uniform attention
        scale = self.D**-0.5
        ref, _, _ = math_core.forward(q.float(), k.float(), v.float(), scale, 0.0)
        for call in range(4):
            out, _, _ = fp8.forward(q, k, v, scale, 0.0)
            assert _rel(out, ref) < 0.1, f"call {call}"

    def test_first_backward_with_a_small_gradient(self):
        """The first backward measures dP first, so a tiny gradient is not flushed."""
        fp8._STATES.clear()
        q, k, v = self._qkv()
        scale = self.D**-0.5
        g = torch.randn_like(q) * 1e-6
        out, lse, _ = fp8.forward(q, k, v, scale, 0.0)
        ref = math_core.backward(
            g.float(), q.float(), k.float(), v.float(), out.float(), lse.float(), scale
        )
        dq, dk, dv = fp8.backward(g, q, k, v, out, lse, scale)
        assert fp8._state(q.device).calibrated
        for name, got, want in zip(
            "dq dk dv".split(), (dq, dk, dv), ref[:3], strict=True
        ):
            assert _rel(got, want) < 0.3, name


@pytest.mark.dist(4)
@pytest.mark.te_required
@pytest.mark.gpu_required
@needs_fp8
class TestDistributedPlain:
    """``DistributedAttention`` on the plain path (no ring, no Ulysses) with the core.

    The columns split the heads and each row attends within its own sequence chunk,
    so the serial reference runs one fp32 ``sdpa`` attention per row chunk. Every rank
    quantizes its own heads with its own current scale; nothing is reduced.
    """

    B, S, HEADS, HEAD_DIM = 2, 512, 4, 128
    DIM = HEADS * HEAD_DIM

    @pytest.fixture(autouse=True)
    def _cudnn_fp8(self, monkeypatch):
        monkeypatch.setenv("JIGSAW_TE_CORE", "cudnn_fp8")

    @pytest.mark.parametrize(
        "mesh_name",
        ["process_mesh_dict_2x2", "process_mesh_dict_4x1"],
        ids=["channel+spatial", "spatial"],
    )
    def test_forward_backward_match_serial(self, device, request, mesh_name):
        mesh = request.getfixturevalue(mesh_name)
        row, col = mesh["row"], mesh["col"]
        world = dist.group.WORLD

        # Identical serial weights and data on every rank, rounded to bf16 so the
        # reference and the bf16 distributed module start from the same values.
        torch.manual_seed(1)
        serial = attention.Attention(
            self.DIM, self.DIM, self.DIM, self.HEADS, device, dropout_p=0.0
        )
        with torch.no_grad():
            for p in serial.parameters():
                p.copy_(p.to(torch.bfloat16))
        x = torch.randn(self.B, self.S, self.DIM, device=device)
        x = x.to(torch.bfloat16).float()
        g = torch.randn_like(x).to(torch.bfloat16).float()

        dist_model = attention.Attention.convert_to_jigsaw(
            serial, mesh, device, ring=False, attn_backend="te"
        ).to(torch.bfloat16)
        wired = getattr(dist_model, "te_core", None) is fp8
        assert all_ranks_ok(wired, device, world), "cudnn_fp8 core not selected"

        x_ref = x.clone().requires_grad_()
        out_ref = torch.cat(
            [serial(chunk) for chunk in x_ref.chunk(row.size(), dim=1)], dim=1
        )
        out_ref.backward(g)

        s_len, c_len = self.S // row.size(), self.DIM // col.size()
        seq = slice(row.rank() * s_len, (row.rank() + 1) * s_len)
        chan = slice(col.rank() * c_len, (col.rank() + 1) * c_len)
        x_local = x[:, seq, chan].to(torch.bfloat16).requires_grad_()
        out = dist_model(x_local)
        out.backward(g[:, seq, chan].to(torch.bfloat16))

        out_err = _rel(out, out_ref[:, seq, chan])
        grad_err = _rel(x_local.grad, x_ref.grad[:, seq, chan])
        ok = out_err < 0.1 and grad_err < 0.25
        assert all_ranks_ok(ok, device, world), (
            f"rank {dist.get_rank()}: output rel err {out_err:.3g} (< 0.1), "
            f"input grad rel err {grad_err:.3g} (< 0.25)"
        )
