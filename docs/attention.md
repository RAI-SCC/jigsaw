# Attention and sequence parallelism

`DistributedAttention` has two independent switches: the **attention core**
(`attn_backend`) and the **sequence-parallel scheme** (`ring` or `ulysses`).

## Attention core

`attn_backend` selects the kernel that computes attention on each rank:

- `sdpa` (default): PyTorch's `scaled_dot_product_attention`; flash kernels on CUDA,
  the math kernel on CPU.
- `math`: an unfused reference implementation.
- `te`: TransformerEngine's fused cuDNN core on Hopper and newer, the `flash_attn` core
  on older GPUs and on ROCm. Needs `transformer_engine` or `flash_attn`, e.g. inside an
  NGC PyTorch container (see [containers/README.md](../containers/README.md)); with
  neither importable it warns and falls back to `sdpa`. `JIGSAW_TE_CORE=cudnn|flash`
  overrides the choice of core (`cudnn` on ROCm is untested). `JIGSAW_TE_CORE=dpa_fp8`
  runs the plain path (no ring, no Ulysses) on `te.DotProductAttention` under FP8
  delayed scaling, with per-layer scales kept by TE; it runs on sm90 and sm100 (cuDNN
  has no FP8 fused attention on sm12x). On TE >= 2.16 the softmax S is quantized
  with a fixed scale at the E4M3 maximum, through TE's (experimental) `CustomRecipe`:
  TE's own S scale follows the normalized-softmax amax and saturates diffuse attention
  (long sequences, QK norm), up to 0.5-0.8 relative error. Older TE keeps TE's S
  scale and warns once. TE refreshes the backward scales only from its
  Linear-family modules (TE issue #3778), so the attention does it itself after each
  backward; set `JIGSAW_TE_FP8_UPDATE_BWD_SCALES=0` if TE Linear layers in the same
  autocast region, or the training loop, already call
  `FP8GlobalStateManager.reduce_and_update_fp8_tensors(forward=False)` once per step.
  The amax is max-reduced over the channel group, whose ranks hold the heads of the
  same tokens (one small all-reduce per attention call in the forward and backward);
  spatial ranks, data-parallel replicas and the non-distributed `Attention` keep their
  scales local. Set `JIGSAW_TE_FP8_REDUCE_AMAX=0` to keep every scale local.
  For ring and Ulysses attention use `JIGSAW_TE_CORE=cudnn_fp8` instead: the cuDNN
  core with FP8 attention GEMMs, which returns the softmax LSE the ring merges with.
  Q/K/V/O/dO/dQKV use current scaling (no state), S is fixed at the E4M3 maximum, and
  dP follows the largest amax of the last 16 backward calls
  (`JIGSAW_TE_FP8_DP_HISTORY`); `JIGSAW_TE_FP8_FORMAT=e4m3` makes the gradients E4M3
  too. Both FP8 paths need an sm90 or sm100 GPU.

## Sequence parallelism: ring vs. Ulysses

Both schemes parallelize attention over `spatial_group` and work with any
`attn_backend`; they are mutually exclusive.

- `ring=True`: chunks circulate around `spatial_group` (the input `x`, or K/V, see
  below), with a per-step online-softmax merge. Works for any head count.
- `ulysses=True`: a single all-to-all trades the local sequence shard for a
  head shard, runs one dense attention over the full sequence, then an
  all-to-all brings it back. Needs `heads // channel_group.size()` divisible
  by `spatial_group.size()`. Set `ulysses_intra_size > 0` to run the
  *hierarchical* scheme instead: Ulysses within intra groups of that many
  consecutive spatial ranks, nested in an outer ring across them. It needs
  `heads // channel_group.size()` divisible by `ulysses_intra_size`, and at least
  two intra groups. With one group per node, the all-to-all stays on the fast
  intra-node fabric.

```{figure} figures/parallelism.png
:alt: QKV projection under context parallelism, Megatron-LM tensor parallelism, both combined, and Jigsaw's domain plus tensor parallelism.
:width: 90%

The QKV projection under context parallelism (CP), Megatron-LM tensor parallelism
(TP), both combined, and Jigsaw. Jigsaw also shards the input's features over the TP
ranks, so no rank holds the full feature dimension of its tile.
```

Ring attention splits the sequence over the mesh rows; the mesh columns split the
heads, with or without `ring`. With split heads (or `qk_norm`) the ring has to
circulate the projected keys and values instead of the input `x`, which is only a
slice of the features. Without a `config` this is chosen for you; an explicit
`RingAttentionConfig` must set `send_in_forward=SendForward.KV` and
`save_for_backward=SaveBackward.KV` (the default), or the module raises a
`ValueError`. [`examples/vit.py`](../examples/vit.py) shows the explicit version.

`RingAttentionConfig.send_op` picks the topology of the ring exchange. The default,
`RING`, works for any ring size. `BROADCAST` has one rank broadcast its chunk per
step. The `HYBRID` and `HYBRID_BROADCAST` ops split the ring into intra groups of
`intra_size` consecutive ranks (default 4) joined by an outer ring, and need the ring
size to be a multiple of `intra_size`.

`RingAttentionConfig.comm` picks the transport of the ring's sends, as a `CommOp`:
`"auto"` (default; all-to-all on CUDA, `batch_isend_irecv` on CPU), `"all_to_all"`
(CUDA only), `"isend"` or `"batch_isend_irecv"`. `outer_comm` sets the outer ring of
the hybrid ops and the backward dK/dV relay separately, e.g.
`send_op="hybrid", outer_comm="isend"` keeps all-to-all within the intra groups and
point-to-point sends between them.

The ring and hierarchical Ulysses can overlap their K/V communication with the
attention core on a dedicated CUDA stream: `overlap_comm` on `RingAttentionConfig` for the plain
ring, `ulysses_inter_overlap` for the hierarchical scheme's outer ring.
CUDA only; inert elsewhere. See `RingAttentionConfig.__init__` and
`DistributedAttention.__init__` for the full parameter reference.
