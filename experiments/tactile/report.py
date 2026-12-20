"""Standalone learning curves and paired comparisons."""
import csv, json, statistics, sys
from pathlib import Path

def generate(folder):
    cfg = json.loads((folder/'config.json').read_text())
    with (folder/'results.csv').open() as f:
        rows = list(csv.DictReader(f))
    sizes = sorted(cfg['sizes'])
    models = list(dict.fromkeys(r['model'] for r in rows))
    seeds = range(cfg['seeds'])
    index = {(r['model'],int(r['size']),int(r['seed'])):r for r in rows}
    if len(models)!=7 or len(index)!=len(rows) or len(rows)!=7*len(sizes)*len(seeds):
        raise ValueError('Missing or duplicate runs')
    summary = []
    for n in sizes:
        for m in models:
            def values(model, metric):
                return [float(index[model,n,i][metric]) for i in seeds]
            scores = values(m,'macro_auroc')
            delta = [a-b for a,b in zip(scores,values('bio_random','macro_auroc'))]
            summary.append(dict(size=n,model=m,macro=statistics.mean(scores),
                pooled=statistics.mean(values(m,'auroc')),accuracy=statistics.mean(values(m,'accuracy')),
                delta=statistics.mean(delta),wins=sum(x>0 for x in delta),seeds=len(seeds)))
    with (folder/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=summary[0])
        w.writeheader()
        w.writerows(summary)
    html=Path(__file__).with_name('dashboard.html').read_text(encoding='utf-8')
    (folder/'report.html').write_text(html.replace('STUDY_ROWS',json.dumps(summary,allow_nan=False)),encoding='utf-8')
    print('Open', (folder/'report.html').resolve())

if __name__=='__main__':
    generate(Path(sys.argv[1]))
