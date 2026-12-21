"""Non-mutating C-folder audit before staging Git commits."""
from pathlib import Path
import json
import subprocess

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent
required = [
    'src/download_data.py', 'src/build_connectome.py',
    'src/make_random_control.py', 'src/brain_model.py',
    'src/ppo_policy.py', 'train_c_ppo.py', 'evaluate_c_ppo.py',
    'c8_train_checkpoints.py', 'c10_final_test.py',
    'demo/check_c5_readout.py', 'results/c9_validation_all.csv',
    'results/c10_test.csv', 'results/c10_summary.json',
]
print('C method folder:', HERE)
missing = [p for p in required if not (HERE / p).is_file()]
print('Source/documents:', 'COMPLETE' if not missing else 'MISSING')
for p in missing:
    print('  MISSING', p)
for name in ['flywire_graph.json', 'flywire_random_control.json']:
    path = HERE / 'output' / name
    if path.is_file():
        try:
            g = json.loads(path.read_text(encoding='utf-8'))
            print(f'{name}: nodes={len(g["nodes"])} edges={len(g["edges"])} bytes={path.stat().st_size}')
        except Exception as e:
            print(f'{name}: INVALID JSON ({e})')
    else:
        print(f'{name}: NOT PRESENT (reproduce with src scripts)')
try:
    result = subprocess.run(['git', '-C', str(REPO), 'ls-files', '--cached', '--', 'C Konektom RL'],
                            capture_output=True, text=True, check=True)
    tracked = result.stdout.splitlines()
    dangerous = [p for p in tracked if any(x in p for x in
                ('/ppo_runs/', '/data/flywire/', '/__pycache__/', '/.venv/'))]
    print('Currently tracked C files:', len(tracked))
    print('Tracked generated/big files:', len(dangerous))
    for p in dangerous[:30]:
        print('  CHECK TRACKED', p)
except Exception as e:
    print('Git index could not be checked:', e)
print('No files were modified or deleted.')
