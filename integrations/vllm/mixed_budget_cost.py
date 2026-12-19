"""GPU batched target-cost feasibility, NOT an adaptive serving benchmark.
Real Qwen3-4B weights/full 36 layers+LM head; synthetic KV and tree values.
Uses observed prefix lengths and offline Oracle allocations; no acceptance measured here.
"""

import argparse, json, random, time, statistics, importlib.util
from pathlib import Path
from analyze_oracle import allocate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--checkout", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.execute:
        print(__doc__)
        return
    if a.output.exists():
        raise ValueError("new output required")
    import torch
    from transformers import AutoModelForCausalLM
    from vllm.v1.attention.ops.triton_tree_attention import (
        triton_dual_plane_tree_attention,
    )
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    spec = importlib.util.spec_from_file_location(
        "tree_ref", a.checkout / "tests/v1/spec_decode/test_tree_spec_decode.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.set_num_threads(8)
    torch.manual_seed(4776)
    torch.backends.cuda.matmul.allow_tf32 = False
    source = {
        label: json.loads((a.source / (label + ".json")).read_text())
        for label in ["pctree8", "pctree16", "pctree24", "pctree32"]
    }
    maps = {
        label: {(r["prompt_index"], r["offset"]): r for r in f["rows"]}
        for label, f in source.items()
    }
    path = source["pctree8"]["config"]["model"]
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .to("cuda")
    )
    cfg = model.config
    assert (
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
    ) == (36, 2560, 32, 8, 128)
    report = dict(
        status="running",
        kind="batched_target_cost_microbenchmark",
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        weights=path,
        scope="Real weights; all target decoder layers and LM head; synthetic KV/tree tokens. No drafter, construction, scheduler, rejection sampler or KV commit.",
        timing="CUDA graph replay CUDA events; 3 paired interleaved rounds per group; 15 forwards per timing; 3 synthetic groups/C.",
        limitations=[
            "Concurrency here means actual simultaneous GPU verification batch, not client arrival/load or full serving.",
            "Oracle and rewards come from prior C1 measurements; acceptance is NOT remeasured at these batches.",
            "Synthetic KV values/tree topology; observed prefix lengths; cost experiment only.",
            "Manual target forward uses HF projections/norms/MLP and vLLM tree attention, not the serving model runner.",
            "Real serving mixed-size scheduling and padding have not been implemented.",
            "No end-to-end speedup or bandwidth bottleneck claim.",
        ],
        rows=[],
        checks=[],
    )

    def save():
        a.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = a.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2))
        tmp.replace(a.output)

    with torch.inference_mode():
        for C in [1, 4, 8, 16, 32]:
            for group in range(3):
                offset = [0, 16, 32][group]
                keys = sorted(k for k in maps["pctree8"] if k[1] == offset)
                random.Random(4776 + group).shuffle(keys)
                keys = keys[:C]
                assert len(keys) == C
                rewards = [
                    {n: maps[f"pctree{n}"][k]["accepted"] for n in [8, 16, 24, 32]}
                    for k in keys
                ]
                best = allocate(
                    [[(n, r[n], n) for n in [8, 16, 24, 32]] for r in rewards], 16 * C
                )
                strategies = {
                    "uniform8": [8] * C,
                    "uniform16": [16] * C,
                    "uniform24": [24] * C,
                    "uniform32": [32] * C,
                    "oracle16": best["allocation"],
                }
                lengths = [len(maps["pctree8"][k]["prefix_token_ids"]) for k in keys]
                page = 16
                blocks = (max(lengths) + page - 1) // page
                total_blocks = C * blocks
                # Distinct per-layer synthetic caches. All strategies share these same caches.
                caches = [
                    (
                        torch.randn(
                            total_blocks,
                            page,
                            8,
                            128,
                            device="cuda",
                            dtype=torch.bfloat16,
                        ),
                        torch.randn(
                            total_blocks,
                            page,
                            8,
                            128,
                            device="cuda",
                            dtype=torch.bfloat16,
                        ),
                    )
                    for _ in model.model.layers
                ]
                bt = torch.arange(
                    total_blocks, device="cuda", dtype=torch.int32
                ).reshape(C, blocks)
                specs = {}
                for label, ns in strategies.items():
                    counts = [0]
                    for n in ns:
                        counts.append(counts[-1] + n)
                    positions = []
                    masks = []
                    tokens = []
                    for b, n in enumerate(ns):
                        rng = random.Random(9000 + keys[b][0] * 99 + offset)
                        depth = [0]
                        am = [1]
                        for j in range(1, 32):
                            parent = rng.choice([v for v in range(j) if depth[v] < 7])
                            depth.append(depth[parent] + 1)
                            am.append(am[parent] | (1 << j))
                        positions.extend(lengths[b] + x for x in depth[:n])
                        masks.append(am[:n] + [0] * (32 - n))
                        toks = maps["pctree8"][keys[b]]["output_token_ids"]
                        tokens.extend((toks * 4)[:n])
                    specs[label] = dict(
                        ns=ns,
                        N=sum(ns),
                        qsl=torch.tensor(counts, device="cuda", dtype=torch.int32),
                        sl=torch.tensor(
                            [l + n for l, n in zip(lengths, ns)],
                            device="cuda",
                            dtype=torch.int32,
                        ),
                        am=torch.tensor(masks, device="cuda", dtype=torch.int64),
                        pos=torch.tensor([positions], device="cuda"),
                        ids=torch.tensor(tokens, device="cuda"),
                    )

                def forward(s):
                    h = model.model.embed_tokens(s["ids"])
                    cos, sin = model.model.rotary_emb(h, s["pos"])
                    N = s["N"]
                    for layer, (kc, vc) in zip(model.model.layers, caches):
                        residual = h
                        x = layer.input_layernorm(h)
                        att = layer.self_attn
                        q = att.q_norm(att.q_proj(x).view(1, N, 32, 128)).transpose(
                            1, 2
                        )
                        k = att.k_norm(att.k_proj(x).view(1, N, 8, 128)).transpose(1, 2)
                        v = att.v_proj(x).view(N, 8, 128)
                        q, k = apply_rotary_pos_emb(q, k, cos, sin)
                        q = q.squeeze(0).transpose(0, 1).contiguous()
                        k = k.squeeze(0).transpose(0, 1).contiguous()
                        out = torch.empty_like(q)
                        triton_dual_plane_tree_attention(
                            q,
                            k,
                            v,
                            kc,
                            vc,
                            out,
                            bt,
                            s["qsl"],
                            s["sl"],
                            s["am"],
                            max(s["ns"]),
                            128**-0.5,
                        )
                        h = residual + att.o_proj(out.reshape(N, 4096))
                        h = h + layer.mlp(layer.post_attention_layernorm(h))
                    return model.lm_head(model.model.norm(h))

                # Validate genuinely ragged attention against independent dense reference.
                if group == 0:
                    for label in ["uniform16", "oracle16"]:
                        s = specs[label]
                        N = s["N"]
                        q = torch.randn(N, 32, 128, device="cuda", dtype=torch.bfloat16)
                        k = torch.randn(N, 8, 128, device="cuda", dtype=torch.bfloat16)
                        v = torch.randn_like(k)
                        out = torch.empty_like(q)
                        kc, vc = caches[0]
                        triton_dual_plane_tree_attention(
                            q,
                            k,
                            v,
                            kc,
                            vc,
                            out,
                            bt,
                            s["qsl"],
                            s["sl"],
                            s["am"],
                            max(s["ns"]),
                            128**-0.5,
                        )
                        ref = mod._dense_tree_attention_ref(
                            q, k, v, kc, vc, bt, s["qsl"], s["sl"], s["am"], 128**-0.5
                        )
                        torch.testing.assert_close(out, ref, atol=0.025, rtol=0.025)
                        report["checks"].append(
                            dict(
                                C=C,
                                label=label,
                                nodes=s["ns"],
                                max_abs_error=(out.float() - ref.float())
                                .abs()
                                .max()
                                .item(),
                            )
                        )
                # Keep only one graph resident. Interleave arms between paired timing rounds.
                for repeat in range(3):
                    labels = list(strategies)
                    random.Random(7000 + C * 100 + group * 10 + repeat).shuffle(labels)
                    for label in labels:
                        s = specs[label]
                        stream = torch.cuda.Stream()
                        stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(stream):
                            for _ in range(2):
                                out = forward(s)
                        torch.cuda.current_stream().wait_stream(stream)
                        torch.cuda.synchronize()
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            out = forward(s)
                        for _ in range(3):
                            graph.replay()
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record()
                        for _ in range(15):
                            graph.replay()
                        end.record()
                        end.synchronize()
                        ms = start.elapsed_time(end) / 15
                        accepted = sum(r[n] for r, n in zip(rewards, s["ns"]))
                        row = dict(
                            C=C,
                            group=group,
                            offset=offset,
                            repeat=repeat,
                            label=label,
                            nodes=s["ns"],
                            total_nodes=s["N"],
                            prefix_lengths=lengths,
                            gpu_ms=ms,
                            c1_accepted_proxy=accepted,
                            c1_progress_proxy_per_s=(accepted + C) / (ms / 1000),
                        )
                        report["rows"].append(row)
                        save()
                        print(
                            "COST",
                            C,
                            group,
                            repeat,
                            label,
                            s["N"],
                            round(ms, 3),
                            flush=True,
                        )
                        del graph, out
                        torch.cuda.empty_cache()
                del specs, caches
                torch.cuda.empty_cache()
    report["status"] = "complete"
    report["finished_unix"] = time.time()
    save()
    print("MIXED_COST_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
