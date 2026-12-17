"""Generate/apply a narrow PCTree builder patch to a pinned experimental PR.

No vLLM import, model download, GPU, service launch, or remote mutation.
Run with --check PATH before --apply PATH. All input hashes are checked first.
"""
import argparse
import ast
import difflib
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = "895e7863aac1997fd2f9354efe7083f80dfd2609"
REL = "vllm/v1/worker/gpu/spec_decode/dspark/"

STEP_SPECS = '''def markov_tree_step_specs(
    beam_widths: Sequence[int],
    *,
    max_parents: int | None = None,
) -> tuple[tuple[int, int, int, int, int], ...]:
    """PCTree: k children per parent, k frontier nodes at every depth.

    This research fork interprets uniform beam_widths as fixed k.
    max_parents is intentionally not used: final verification budget N must
    not change the paper's candidate expansion. Root is excluded from the pool.
    """
    if not beam_widths or any(type(w) is not int or not 1 <= w <= 5 for w in beam_widths):
        raise ValueError("PCTree fork requires integer k in 1..5")
    k = beam_widths[0]
    if any(w != k for w in beam_widths):
        raise ValueError("PCTree fork requires uniform beam widths")
    specs = []
    pool_off = 0
    depth = len(beam_widths) + 1
    for step_idx in range(depth):
        n_par = 1 if step_idx == 0 else k
        next_beam = k if step_idx + 1 < depth else 0
        specs.append((step_idx, n_par, k, pool_off, next_beam))
        pool_off += n_par * k
    return tuple(specs)
'''


def replace_function(source, name, replacement):
    nodes = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(nodes) != 1:
        raise ValueError(f"expected one {name}")
    n = nodes[0]
    lines = source.splitlines(keepends=True)
    return ''.join(lines[:n.lineno - 1]) + replacement + ''.join(lines[n.end_lineno:])


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"upstream seam changed: {old}")
    return source.replace(old, new)


def patched_sources():
    originals = {name: (HERE / 'upstream' / name).read_text()
                 for name in ('config.py', 'tree_builder.py')}
    config = replace_function(originals['config.py'], 'markov_tree_step_specs', STEP_SPECS)
    config = replace_once(config,
        'tuple(3 if i < 2 else 2 for i in range(k_pred - 1))',
        'tuple(4 for _ in range(k_pred - 1))')
    builder = replace_once(originals['tree_builder.py'],
        'top_logits, topi = torch.topk(row_fp32, k, dim=-1)',
        'topi = torch.argsort(row_fp32, dim=-1, descending=True, stable=True)[..., :k]\n'
        '    top_logits = torch.gather(row_fp32, -1, topi)')
    builder = replace_once(builder,
        'sel_v, sel_i = torch.topk(cand_lp, next_beam, dim=-1)',
        'sel_i = torch.argsort(cand_lp, dim=-1, descending=True, stable=True)[:, :next_beam]\n'
        '                sel_v = torch.gather(cand_lp, 1, sel_i)')
    patched = {'config.py': config, 'tree_builder.py': builder}
    for name, content in patched.items():
        compile(content, name, 'exec')
    return originals, patched


def sha(content):
    return hashlib.sha256(content.encode()).hexdigest()


def artifacts():
    originals, patched = patched_sources()
    patch = ''.join(''.join(difflib.unified_diff(originals[n].splitlines(keepends=True),
                                               patched[n].splitlines(keepends=True),
                                               fromfile='a/' + REL + n, tofile='b/' + REL + n))
                    for n in originals)
    manifest = {'repository': 'https://github.com/KeyanHu-git/vllm', 'commit': PIN,
                'pr': 'https://github.com/vllm-project/vllm/pull/73224',
                'gpu_validated': False,
                'files': {REL + n: {'original_sha256': sha(originals[n]),
                                    'patched_sha256': sha(patched[n])} for n in originals}}
    return patch, manifest


def check_checkout(root, apply=False):
    root = Path(root).resolve()
    originals, patched = patched_sources()
    states = {}
    for name in originals:
        target = root / REL / name
        current = target.read_text()
        if current == originals[name]:
            states[name] = 'original'
        elif current == patched[name]:
            states[name] = 'patched'
        else:
            raise ValueError(f"source mismatch; refusing to overwrite {target}")
    # Validate every target before changing any file. No arbitrary-version patching.
    if apply:
        for name in originals:
            if states[name] == 'original':
                (root / REL / name).write_text(patched[name])
    return states


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--generate', action='store_true')
    group.add_argument('--check', type=Path)
    group.add_argument('--apply', type=Path)
    args = p.parse_args()
    if args.generate:
        patch, manifest = artifacts()
        (HERE / 'pctree.patch').write_text(patch)
        (HERE / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        print('Generated patch and manifest; GPU has not been tested.')
    else:
        print(json.dumps(check_checkout(args.check or args.apply, apply=args.apply is not None), indent=2))


if __name__ == '__main__':
    main()
