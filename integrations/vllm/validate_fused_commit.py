"""Run the six GPU parity and replay checks on a patched checkout."""

from pathlib import Path
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    if output.exists():
        parser.error("Use a new output path")
    import json, time, torch
    from slo_fused_commit import fused_commit
    from vllm.v1.attention.ops.triton_tree_attention import commit_accepted_tree_kv

    rows = []
    torch.manual_seed(611)
    for c in [1, 4, 16]:
        for n in [8, 32]:
            q = torch.arange(c + 1, device="cuda", dtype=torch.int32) * n
            seq = torch.arange(c, device="cuda", dtype=torch.int32) * 3 + n + 29
            path = torch.arange(n, device="cuda", dtype=torch.int32).repeat(c, 1)
            path[:, 1::2] = -1
            lens = torch.arange(c, device="cuda", dtype=torch.int32) % (n + 1)
            lens[0] = n
            bt = torch.arange(c * 8, device="cuda", dtype=torch.int32).reshape(c, 8)
            bindings = []
            refs = []
            for l in range(36):
                k = torch.randn(c * n, 8, 128, device="cuda", dtype=torch.bfloat16)
                v = torch.randn_like(k)
                kc = torch.randn(c * 8, 16, 8, 128, device="cuda", dtype=torch.bfloat16)
                vc = torch.randn_like(kc)
                refs.append((k, v, kc.clone(), vc.clone(), bt))
                bindings.append((k, v, kc, vc, bt))
            for k, v, kc, vc, b in refs:
                commit_accepted_tree_kv(k, v, kc, vc, b, q, seq, path, lens)
            fused_commit(bindings, q, seq, path, lens)
            torch.cuda.synchronize()
            assert all(
                torch.equal(a[2], b[2]) and torch.equal(a[3], b[3])
                for a, b in zip(refs, bindings)
            )
            # Replay must read changed path lengths from the same device pointers.
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fused_commit(bindings, q, seq, path, lens)
            lens.fill_(min(3, n))
            path.copy_(torch.arange(n, device="cuda", dtype=torch.int32).repeat(c, 1))
            for k, v, kc, vc, b in refs:
                commit_accepted_tree_kv(k, v, kc, vc, b, q, seq, path, lens)
            g.replay()
            torch.cuda.synchronize()
            assert all(
                torch.equal(a[2], b[2]) and torch.equal(a[3], b[3])
                for a, b in zip(refs, bindings)
            )

            def original():
                for k, v, kc, vc, b in bindings:
                    commit_accepted_tree_kv(k, v, kc, vc, b, q, seq, path, lens)

            def fused():
                fused_commit(bindings, q, seq, path, lens)

            timing = {}
            for label, fn in [
                ("original", original),
                ("fused", fused),
                ("graph", g.replay),
            ]:
                samples = []
                for rep in range(5):
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    for _ in range(100):
                        fn()
                    torch.cuda.synchronize()
                    samples.append((time.perf_counter() - t) * 10)
                timing[label] = samples
            rows.append(dict(c=c, n=n, correct=True, ms_per_commit=timing))
            print(rows[-1], flush=True)
    with output.open("x") as stream:
        json.dump(rows, stream, indent=2)


if __name__ == "__main__":
    main()
