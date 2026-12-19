# Pinned vLLM PCTree builder integration

See the [H100 NVL study and reproduction instructions](../../experiments/nvl/README.md) and the earlier [CPU builder checks](../../docs/pctree-local.md). The generated manifest describes the builder patch alone.

The optional [KV commit patch](fused-commit.patch) and [Triton kernel](slo_fused_commit.py) implement the follow-up intervention. The kernel adapts the accepted-path commit in the pinned Apache-2.0 vLLM fork. See [upstream license](upstream/LICENSE).

Upstream: https://github.com/KeyanHu-git/vllm

Commit: `895e7863aac1997fd2f9354efe7083f80dfd2609` (experimental PR #73224).

`upstream/config.py` and `upstream/tree_builder.py` are unmodified source
snapshots under Apache-2.0; see `upstream/LICENSE` and their SPDX headers.
`pctree.patch` contains this project's changes. Retain these notices when
redistributing the patch or source. No upstream authors endorse this project.

Regenerate the patch and hash manifest:

```bash
python integrations/vllm/prepare_patch.py --generate
```

Check/apply against a full checkout of the pinned PR:

```bash
python integrations/vllm/prepare_patch.py --check /path/to/pinned-vllm
python integrations/vllm/prepare_patch.py --apply /path/to/pinned-vllm
```

The script refuses unknown source contents before making any changes.
Re-running on the same patched sources is harmless. It patches two files;
it does not install vLLM, start a server, or use a GPU.

CPU-only contract checks extract the actual builder functions via AST and test
them against the independent reference. They do not import the vLLM runtime
and do not validate GPU kernels or serving.

For future GPU smoke, `gpu_smoke.py` defaults to plan-only. `--execute` is
required to load models and use a GPU. No GPU execution has been performed.
