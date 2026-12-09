"""Freeze inference sources, prompts, selected configs, and coordinators for GPU runs."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import file_hash, object_hash
from src.run import code_hash

ROOT = Path(__file__).resolve().parents[1]


def preserve(path, destination):
    if destination.exists():
        if destination.read_bytes() != path.read_bytes():
            raise ValueError(f'Frozen file differs; use a distinct configuration name: {destination}')
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configs', type=Path, nargs='+', required=True)
    args = parser.parse_args()
    source_hash = code_hash(ROOT)
    snapshot = ROOT / 'runs/source_snapshots' / source_hash
    for folder in ('src', 'prompts'):
        for path in (ROOT / folder).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
                preserve(path, snapshot / path.relative_to(ROOT))
    configurations = []
    for config in args.configs:
        path = config.resolve()
        relative = path.relative_to(ROOT)
        if relative.parts[0] != 'configs' or path.suffix != '.yaml':
            raise ValueError('Configs must be project YAML files under configs/')
        preserve(path, snapshot / relative)
        configurations.append({'path': relative.as_posix(), 'sha256': file_hash(path)})
    for name in ('experiment_suite.py', 'run_two_gpu.py'):
        preserve(ROOT / 'scripts' / name, snapshot / 'scripts' / name)
    if code_hash(snapshot) != source_hash or code_hash(ROOT) != source_hash:
        raise ValueError('Sources changed during freezing; wait for writers before launching')
    plan_hash = object_hash(configurations)
    metadata = {'source_sha256': source_hash, 'configurations': configurations}
    plan_file = snapshot / 'plans' / f'{plan_hash}.json'
    if not plan_file.exists():
        plan_file.parent.mkdir(parents=True, exist_ok=True)
        plan_file.write_text(json.dumps({**metadata, 'created_at_utc': datetime.now(timezone.utc).isoformat()}, indent=2)+'\n')
    print(json.dumps({'source_sha256': source_hash, 'snapshot_root': str(snapshot),
                      'plan_path': str(plan_file), 'configurations': configurations}, indent=2))


if __name__ == '__main__':
    main()
