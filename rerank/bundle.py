"""Check the paper tables and bundle the small release alongside a provenance manifest."""
import csv
import hashlib
import re
import zipfile
from pathlib import Path
from .inputs import ROOT, OUT, RESULTS, R, OLD, DOMAINS, TRACK, source, ce_path

HERE = ROOT/'rerank'


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def check_tables():
    doc = (HERE/'README.md').read_text(encoding='utf8')
    for link in re.findall(r'\]\(([^)]+)\)', doc):
        if not (HERE/link).exists():
            raise FileNotFoundError(link)
    dev, val, paired = [], [], []
    for file, dest in [('dev_summary',dev),('train_val_summary',val),('dev_pairs',paired)]:
        with (OUT/(file+'.csv')).open() as f:
            dest.extend(csv.DictReader(f))
    tables = [[s.strip().strip('*') for s in line.split('|')[1:-1]]
              for line in doc.splitlines() if line.startswith('|')][2:]
    def get(data,name):
        return next(r for r in data if r.get('method',r.get('control'))==name)
    def check(row,expected):
        if row[1:]!=expected:
            raise ValueError((row,expected))
    for row,k in zip(tables[:11],['OfficialBM25','ClassBM25','GloVe','Original','Source','B1','R1','R2','R3','FixedLocal','Main'],strict=True):
        r=get(dev,k)
        check(row,[f'{float(r[col]):.6f}' for col in ['ndcg','mrr100','recall100']]+[r['hit10']])
    for row,k in zip(tables[13:22],['Source','R3','Core','NoContext','NoPeers','NoReuse','NoForm','AddYear','Main'],strict=True):
        check(row[:3],[f"{float(get(data,k)['ndcg']):.6f}" for data in [val,dev]])
    for row,k in zip(tables[24:27],['Source','R3','NoContext'],strict=True):
        r=get(paired,k)
        check(row,[f"{float(r['delta'])*100:+.2f}",f"[{float(r['low'])*100:.2f}, {float(r['high'])*100:.2f}]",
                   r['domains_up']+' / 13',' / '.join(r[x] for x in ['wins','ties','losses']),f"{float(r['holm']):.5f}"])
    import json
    a=json.loads((OUT/'audit.json').read_text())
    for row,k in zip(tables[29:],['R3','NoContext','Main'],strict=True):
        h=a[k+'_gold_high10']
        total=a[k+'_gold10']
        check(row,[f"{a[k+'_high10']:,}",str(h),str(total-h),str(total)])
    print('Tables and links checked')


def package():
    manifest = OUT/'SHA256SUMS.txt'
    files = {p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    files.update(p for p in OUT.iterdir() if p.suffix in ['.json','.csv'])
    files.update((OUT/'official').glob('*'))
    files.update((OUT/'runs/Main').glob('*/run_1a_dev.trec'))
    files.update([ROOT/'baseline/score.py',ROOT/'baseline/vendor/score_runs.py',
                  ROOT/'handoff/reviews/20261212_ReasonIR补交验收.md',
                  RESULTS/'20261220_parallel_runlin/reports/parallel_experiments.md',
                  RESULTS/'20261219_temporal_incremental_runlin/reports/final_report.md',
                  OLD.parent/'code/build_features.py'])
    sources = {RESULTS/'20261219_temporal_incremental_runlin/audit/split_manifest.csv'}
    for split in ['train','dev']:
        sources.update([ce_path(split), OLD/'cache'/f'features_{split}.jsonl.gz', OUT/f'{split}.npz'])
        for d in DOMAINS:
            sources.update([source(split,d),TRACK/d/f'examples_{split}.jsonl',
                            TRACK/d/f'qrels_{split}.txt',TRACK/d/'documents.jsonl'])
    sources.update((R/'model_snapshot').glob('*'))
    sources.update((OUT/'runs').glob('*/*/*.trec'))
    entries = {p:digest(p) for p in sorted(files|sources)}
    manifest.write_text(''.join(f'{v}  {p.relative_to(ROOT).as_posix()}\n' for p,v in entries.items()),encoding='utf8')
    check_tables()
    bundle = ROOT/'RETECO_20261223.zip'
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(files|{manifest}):
            z.write(p,p.relative_to(ROOT))
    with zipfile.ZipFile(bundle) as z:
        if z.testzip() is not None:
            raise ValueError('bad archive')
        for p in files:
            if hashlib.sha256(z.read(p.relative_to(ROOT).as_posix())).hexdigest()!=entries[p]:
                raise ValueError(p)
        print('Verified bundle',len(z.namelist()),'entries,',bundle.stat().st_size,'bytes,',len(entries),'hashes')


if __name__=='__main__':
    package()
