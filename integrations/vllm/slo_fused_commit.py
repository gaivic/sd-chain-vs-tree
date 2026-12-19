# SPDX-License-Identifier: Apache-2.0
# Adapted from vLLM triton_tree_attention.py. Batches KV commit across layers.
import torch
import triton
import triton.language as tl


@triton.jit
def fused_kernel(
    meta,
    bt_stride_r,
    qsl_ptr,
    seq_lens_ptr,
    path_ptr,
    path_stride_r,
    path_len_ptr,
    KV_HEADS: tl.constexpr,
    BLOCK_SIZE_KV_PAGE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_P: tl.constexpr,
):
    b = tl.program_id(0)
    step = tl.program_id(1)
    layer = tl.program_id(2) // KV_HEADS
    h_kv = tl.program_id(2) % KV_HEADS
    k_tree_ptr = tl.load(meta + layer * 15 + 0).to(tl.pointer_type(tl.bfloat16))
    v_tree_ptr = tl.load(meta + layer * 15 + 1).to(tl.pointer_type(tl.bfloat16))
    k_cache_ptr = tl.load(meta + layer * 15 + 2).to(tl.pointer_type(tl.bfloat16))
    v_cache_ptr = tl.load(meta + layer * 15 + 3).to(tl.pointer_type(tl.bfloat16))
    kt_stride_t = tl.load(meta + layer * 15 + 4)
    kt_stride_h = tl.load(meta + layer * 15 + 5)
    vt_stride_t = tl.load(meta + layer * 15 + 6)
    vt_stride_h = tl.load(meta + layer * 15 + 7)
    kc_stride_b = tl.load(meta + layer * 15 + 8)
    kc_stride_s = tl.load(meta + layer * 15 + 9)
    kc_stride_h = tl.load(meta + layer * 15 + 10)
    vc_stride_b = tl.load(meta + layer * 15 + 11)
    vc_stride_s = tl.load(meta + layer * 15 + 12)
    vc_stride_h = tl.load(meta + layer * 15 + 13)
    block_table_ptr = tl.load(meta + layer * 15 + 14).to(tl.pointer_type(tl.int32))
    acc_len = tl.load(path_len_ptr + b).to(tl.int32)
    if step >= acc_len:
        return

    bos = tl.load(qsl_ptr + b).to(tl.int32)
    eos = tl.load(qsl_ptr + b + 1).to(tl.int32)
    qlen = eos - bos
    if qlen <= 0:
        return
    seq_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    prefix_len = tl.maximum(seq_len - qlen, 0)

    node_u = tl.load(path_ptr + b * path_stride_r + step).to(tl.int32)
    if node_u < 0 or node_u >= qlen:
        return
    src_tok = (bos + node_u).to(tl.int64)
    dst_pos = prefix_len + step
    blk_idx = dst_pos // BLOCK_SIZE_KV_PAGE
    blk_off = (dst_pos % BLOCK_SIZE_KV_PAGE).to(tl.int64)
    phys_blk = tl.load(block_table_ptr + b * bt_stride_r + blk_idx).to(tl.int64)
    if phys_blk < 0:
        return

    d_offs = tl.arange(0, HEAD_DIM_P)
    d_mask = d_offs < HEAD_DIM

    k_val = tl.load(
        k_tree_ptr + src_tok * kt_stride_t + h_kv * kt_stride_h + d_offs,
        mask=d_mask,
        other=0.0,
    )
    v_val = tl.load(
        v_tree_ptr + src_tok * vt_stride_t + h_kv * vt_stride_h + d_offs,
        mask=d_mask,
        other=0.0,
    )
    tl.store(
        k_cache_ptr
        + phys_blk * kc_stride_b
        + blk_off * kc_stride_s
        + h_kv * kc_stride_h
        + d_offs,
        k_val.to(k_cache_ptr.dtype.element_ty),
        mask=d_mask,
    )
    tl.store(
        v_cache_ptr
        + phys_blk * vc_stride_b
        + blk_off * vc_stride_s
        + h_kv * vc_stride_h
        + d_offs,
        v_val.to(v_cache_ptr.dtype.element_ty),
        mask=d_mask,
    )


_cache = {}


def fused_commit(bindings, qsl, seq, path, lens):
    # BF16 uniform-layout experiment only; fail closed on unsupported layouts.
    kt, vt, kc, vc, bt = bindings[0]
    assert kt.dtype == vt.dtype == kc.dtype == vc.dtype == torch.bfloat16
    assert bt.dtype == torch.int32
    shape = (kt.shape[1:], kc.shape[1:], bt.stride(0))
    rows = []
    for k, v, kc1, vc1, bt1 in bindings:
        assert (k.shape[1:], kc1.shape[1:], bt1.stride(0)) == shape
        assert k.dtype == v.dtype == kc1.dtype == vc1.dtype == torch.bfloat16
        assert bt1.dtype == torch.int32
        rows.append(
            (
                k.data_ptr(),
                v.data_ptr(),
                kc1.data_ptr(),
                vc1.data_ptr(),
                *k.stride()[:2],
                *v.stride()[:2],
                *kc1.stride()[:3],
                *vc1.stride()[:3],
                bt1.data_ptr(),
            )
        )
    key = tuple(rows)
    if key not in _cache:
        _cache[key] = torch.tensor(rows, device=kt.device, dtype=torch.int64)
    fused_kernel[(path.shape[0], path.shape[1], len(bindings) * kt.shape[1])](
        _cache[key],
        bt.stride(0),
        qsl,
        seq,
        path,
        path.stride(0),
        lens,
        KV_HEADS=kt.shape[1],
        BLOCK_SIZE_KV_PAGE=kc.shape[1],
        HEAD_DIM=kt.shape[2],
        HEAD_DIM_P=max(16, triton.next_power_of_2(kt.shape[2])),
    )
