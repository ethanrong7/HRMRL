"""Summarize a local copy without loading checkpoints."""
import json, statistics
from pathlib import Path
base = Path('backup')
logs = base / 'logs'
def lines(name):
    file = logs / name
    return file.read_text().splitlines() if file.exists() else []
def last_train_event(path):
    for line in reversed(path.read_bytes().splitlines()):
        try:
            item = json.loads(line)
            if item['event'] == 'train':
                return item
        except (KeyError, ValueError):
            continue
    return {}
gpu = [x.split(',') for x in lines('gpu.csv')[-24:] if x.count(',') == 5]
tasks = [p for p in sorted((base/'runs').glob('*/*/train.jsonl')) if 'antmaze-large-' not in str(p)]
progress = []
for path in tasks:
    if not path.with_name('completion.json').is_file():
        e = last_train_event(path)
        progress.append(f"{path.parent.parent.name.split('-navigate')[0]} {path.parent.name} {e.get('step',0)//1000}k {e.get('updates_per_second',0):.0f}/s")
if gpu:
    progress.append(f"GPU {statistics.mean(float(r[1]) for r in gpu):.0f}% {gpu[-1][3].strip()}MiB")
checkpoints = len(list(base.glob('runs/*/*/checkpoints/*.pkl')))
scores = [x for x in lines('scoring.log') if ' UTC Scored ' in x]
if scores:
    progress.append('last ' + ' '.join(scores[-1].split()[-4:]))
driver = lines('driver.log')
print(f"{sum('UTC GPU complete' in x for x in driver)}/6 {checkpoints} weights {len(scores)} eval", *progress, (driver or lines('install.log') or [''])[-1][:105] if not gpu else '')
