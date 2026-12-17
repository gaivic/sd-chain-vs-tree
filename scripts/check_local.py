"""Run local CPU checks and write a scoped validation record. No GPU or network."""
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'))
result = unittest.TextTestRunner(verbosity=2).run(suite)
report = {
    'scope': 'local_cpu_only_no_real_dspark_weights_no_vllm_runtime',
    'python': platform.python_version(),
    'dependencies': {},
    'tests_run': result.testsRun,
    'failures': len(result.failures), 'errors': len(result.errors),
    'skipped': len(result.skipped), 'successful': result.wasSuccessful(),
    'gpu_used': False, 'real_weight_integration_validated': False,
    'vllm_serving_validated': False,
}
for name in ('torch', 'transformers'):
    try:
        report['dependencies'][name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        report['dependencies'][name] = None
path = ROOT / 'docs' / 'pctree-local-validation.json'
path.write_text(json.dumps(report, indent=2) + '\n')
print(f'Validation record: {path}')
sys.exit(0 if result.wasSuccessful() else 1)
