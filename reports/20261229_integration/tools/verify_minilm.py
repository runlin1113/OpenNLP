"""Verify the local MiniLM snapshot against release_manifest.json hashes."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main(snapshot_dir):
    root = Path(snapshot_dir)
    manifest = json.loads((ROOT / 'reports/release/release_manifest.json').read_text(encoding='utf8'))
    rows, ok = [], 0
    for item in manifest['minilm']['verified_files']:
        p = root / item['file']
        got = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
        match = got == item['sha256']
        ok += int(match)
        rows.append(dict(file=item['file'], size=item['size'], sha256=got, match=match))
    result = dict(snapshot=str(root), model=manifest['minilm']['model'],
                  revision=manifest['minilm']['revision'], files=len(rows), passed=ok, details=rows)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if ok == len(rows) else 1


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1]))
