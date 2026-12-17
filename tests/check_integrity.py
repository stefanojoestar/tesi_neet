
from pathlib import Path
import ast
import hashlib
import csv

root = Path(__file__).resolve().parents[1]
excluded = {'.venv', '.git', '__pycache__'}

# Verifica del manifest
with (root / 'SOURCE_MANIFEST.csv').open(
    encoding='utf-8', newline=''
) as f:
    for row in csv.DictReader(f):
        p = root / row['path']
        assert p.is_file(), f"File mancante: {p}"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == row['sha256'], p

# Verifica sintattica dei file Python del repository
count = 0

for p in root.rglob('*.py'):
    if excluded.intersection(p.relative_to(root).parts):
        continue

    ast.parse(p.read_text(encoding='utf-8-sig'), filename=str(p))
    count += 1

print(f'File Python verificati: {count}')
print('Manifest e sintassi verificati')
