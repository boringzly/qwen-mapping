"""Recompute both complete satellite controls and compare them with the frozen GPU Qwen reference."""
from collections import defaultdict,Counter
from scripts import map_aligned as m
from scripts.registered_score import maps_for,map_index,reference
from scripts.overnight import FOCUS
from scripts.map_data import key,DIGEST,training,validation,target,SAT_SHA,write,ROOT,LABELS
from scripts.extension_scores import paired_masks,FIELDS
from scripts.night import parse,checksum,require
from qwen_rs.diagnostics import edge_counts
from scripts.map_specialist import score_land
import torch
import numpy as np


def audit():
    require(__debug__ and not torch.cuda.is_available(),"Use the CPU image without -O")
    torch.set_num_threads(2)
    out=m.OUT
    tr=training('land')
    base,val=validation('land',tr)
    scfg=m.plan()
    assert parse(out/'plan.json')==scfg
    index,controls=map_index()
    state=torch.load(out/'epoch.pt',map_location='cpu',weights_only=True)
    assert state['plan']==scfg and state['epoch']==m.EPOCHS and state['index']==checksum(out/'index.json')
    for k in m.ARMS:
        net=m.decoder()
        net.load_state_dict(state['models'][k],strict=True)
        assert all(torch.isfinite(t).all() for t in net.parameters()) and sum(t.numel() for t in net.parameters())==145484
        assert next(iter(state['opts'][k]['state'].values()))['step'].item()==9104
    feat=parse(out/'index.json')
    for i in range(0,len(tr),2):
        p=out/'features'/f'{i}.npy'
        assert feat[str(i)]==checksum(p) and parse(p.with_suffix('.json'))==dict(keys=[key(r) for r in tr[i:i+2]],sha=feat[str(i)])
    print('checked features',len(feat),len(tr))
    pairs=[('tiles','rgb'),('tiles','rgb_vae'),('rgb','rgb_vae')]
    return compare_maps(out,base,val,controls,lambda tile:maps_for(tile,index),pairs)


def compare_maps(out,base,val,controls,read_maps,pairs):
    require(__debug__ and not torch.cuda.is_available(),"Use the CPU image without -O")
    ref,gpu,truth=reference()
    names=['tiles',*controls]
    gs={'tiles':gpu}
    stats={}
    for k in controls:
        stats[k]=defaultdict(Counter)
        gs[k]=defaultdict(lambda:defaultdict(Counter))
    mat={k:np.zeros((11,11),dtype=np.int64) for k in controls}
    ids={g:str(i) for i,g in enumerate(sorted({r['group'] for r in val}))}
    obs=defaultdict(Counter)
    items=defaultdict(list)
    for r in val:
        items[key(r)].append(r)
    assert len(items)==500 and len(ids)==79
    for tile,rs in items.items():
        a,b=rs
        assert a['mask']==b['mask'] and a['group']==b['group'] and a['foreground']!=b['foreground']
        pred=read_maps(tile)
        assert set(pred)==set(controls)
        y=target(base,a)
        valid=y!=255
        for k,p in pred.items():
            assert p.dtype==np.uint8 and p.shape==y.shape==(512,512) and p.max()<=10
            mat[k]+=np.bincount(y[valid].astype(int)*11+p[valid],minlength=121).reshape(11,11)
        for r in rs:
            label=r['foreground']
            group=ids[r['group']]
            g=y==label
            empty=not g.any()
            for k,p in pred.items():
                mask=p==label
                c=edge_counts(torch.from_numpy(mask),torch.from_numpy(g),torch.from_numpy(valid))
                c.update(tp=int((g&mask).sum()),fp=int((~g&mask&valid).sum()),fn=int((g&~mask).sum()),n=1,empty=int(empty),
                        empty_fp=int((mask&valid).sum()) if empty else 0)
                stats[k][label].update(c)
                gs[k][group][LABELS[label]].update(c)
            obs[f'segment/default/{label}@{group}'].update(n=1,empty=int(empty),empty_pixels=int(valid.sum()) if empty else 0,
                   gold=int(g.sum()),edges=c['gold_edges'])
    assert {k:tuple(c[f] for f in ('n','empty','empty_pixels','gold','edges')) for k,c in obs.items()}==truth
    result={}
    for k,v in stats.items():
        summary=score_land(v)
        assert summary==controls[k]
        gs[k]={group:{name:[c[f] for f in FIELDS] for name,c in z.items()} for group,z in gs[k].items()}
        dense=mat[k]
        dense_iou=np.diag(dense)/np.maximum(1,dense.sum(0)+dense.sum(1)-np.diag(dense))
        result[k]=dict(summary,counts={LABELS[i]:dict(c) for i,c in v.items()},matrix=dense.tolist(),dense=dense_iou.tolist())
        print(k,'seven/edge ten/edge',summary['seven'],summary['ten'],'dense7/10',dense_iou[1:8].mean(),dense_iou[1:].mean())
        print('dense',np.round(dense_iou*100,2))
    effects=paired_masks(gs,FOCUS,names=names,contrasts=pairs)
    print('effects',effects)
    for k in controls:
        print(k,'road',result[k]['counts']['道路'])
        print(k,'class_deltas',[(n, round((result[k]['classes'][n][0]-ref['classes'][n]['iou'])*100,2)) for n in LABELS[1:]])
    return dict(train=DIGEST,val=SAT_SHA,weights=checksum(out/'epoch.pt'),scores=checksum(out/'scores.json'),
         effects=effects,rows=result,seven=list(FOCUS),labels=list(LABELS),unique=len(items),groups=len(ids),n=len(val))


if __name__=="__main__":
    summary=audit()
    write(ROOT/'aligned-audit.json',summary)
    print(checksum(ROOT/'aligned-audit.json'))
