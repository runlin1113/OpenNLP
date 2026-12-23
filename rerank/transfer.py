"""Diagnostic only: exclude every query from the target domain when fitting trees."""
import json
import numpy as np
from .inputs import OUT, DOMAINS
from .learn import train_data, select, matrix, pack, predict, train
from .system import save_run


def transfer():
    cfg = json.loads((OUT/'selected.json').read_text())
    names = select(cfg['groups'])
    keys, cols, y, _ = train_data()
    x = matrix(cols,names)
    data = {}
    for sp in ('train','dev'):
        k, ids, cols = pack(sp)
        data[sp] = (k,ids,matrix(cols,names),np.zeros(ids.shape))
    for d in DOMAINS:
        mask = keys[:,0]!=d
        for seed in cfg['seeds']:
            model = train(x[mask],y[mask],names,'lambdarank',cfg['rounds'],seed)
            for k,ids,features,p in data.values():
                target = k[:,0]==d
                p[target] += predict(model,features[target])/len(cfg['seeds'])
        print(d,mask.sum(),flush=True)
    for sp,(k,ids,_,p) in data.items():
        save_run(k,ids,p,'Transfer',sp)


if __name__ == '__main__':
    transfer()
