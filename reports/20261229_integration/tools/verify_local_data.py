"""Verify local RETECO v1.1 Track-1 files against the repository metadata."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main(data_root):
    data = Path(data_root)
    meta = json.loads((ROOT / 'data/metadata/reteco_v11/data_validation.json').read_text(encoding='utf8'))
    ok = bad = missing = 0
    problems = []
    for dom in meta['domains']:
        for name, expected in dom['file_sha256'].items():
            p = data / dom['domain'] / name
            if not p.is_file():
                missing += 1; problems.append(f"{dom['domain']}/{name}: missing"); continue
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            if digest == expected:
                ok += 1
            else:
                bad += 1; problems.append(f"{dom['domain']}/{name}: sha256 mismatch")
    result = dict(data_root=str(data), domains=len(meta['domains']), total=ok + bad + missing,
                  passed=ok, failed=bad, missing=missing, problems=problems)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if bad == 0 and missing == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1]))
