"""Earlier-year schedule selector for matched timing archive; research only."""
import hashlib,json,zipfile,sys
from pathlib import Path
import numpy as np
import pandas as pd
ARMS=['unified','current_style','historical','baseline76','round_pace140','round_finish190']
SHA='8e6b45ec8b72b03c52eb63d7c626a8bf214c232ecaf6f877fcdf200ec30a5688'
def audit(path):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==SHA
    with zipfile.ZipFile(path) as z:d=pd.read_csv(z.open('paired_forecasts.csv'))
    assert len(d)==7568 and d.bout_id.nunique()==1456 and not d.duplicated(['bout_id','market']).any()
    assert (d.actual==d.actual_old).all() and (d.scheduled==900+600*d.five_round).all()
    assert d.groupby('bout_id').scheduled.nunique().eq(1).all()
    d['year']=d.date.str[:4].astype(int)
    y=d.actual.to_numpy();p=d[ARMS].to_numpy()
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    q=np.clip(p,1e-7,1-1e-7)
    losses=pd.DataFrame(-y[:,None]*np.log(q)-(1-y[:,None])*np.log1p(-q),columns=ARMS)
    losses=losses.assign(bout_id=d.bout_id,year=d.year,scheduled=d.scheduled).groupby(['year','scheduled','bout_id'])[ARMS].mean().reset_index()
    selections=[];records=[]
    for yr in (2025,2026):
        tr=losses[losses.year<yr];te=d[d.year==yr].copy();glob=tr[ARMS].mean();g=glob.idxmin()
        reg={};detail={}
        for s in (900,1500):
            t=tr[tr.scheduled==s];n=len(t);avg=t[ARMS].mean()
            shrunk=(n*avg+50*glob)/(n+50)
            reg[s]=shrunk.idxmin() if n>=30 else g
            detail[str(s)]={'prior_bouts':n,'raw_loss':avg.to_dict(),'shrunk_loss':shrunk.to_dict(),'selected':reg[s]}
        te['global_selector']=te[g];te['schedule_selector']=[row[reg[row.scheduled]] for _,row in te.iterrows()]
        selections.append({'year':yr,'global':g,'global_loss':glob.to_dict(),'schedules':detail});records.append(te)
    d=pd.concat(records,ignore_index=True);arms=ARMS+['global_selector','schedule_selector']
    def score(t,k):
        y=t.actual.to_numpy();p=t[k].to_numpy();q=np.clip(p,1e-7,1-1e-7)
        hit=int(((p>=.5)==y).sum());return {'n':len(t),'wins':hit,'losses':len(t)-hit,'log_loss':float((-y*np.log(q)-(1-y)*np.log1p(-q)).mean()),'brier':float(((p-y)**2).mean())}
    groups={'all':d,'3R':d[d.scheduled==900],'5R':d[d.scheduled==1500],**{str(y):g for y,g in d.groupby('year')}}
    scores={k:{a:score(t,a) for a in arms} for k,t in groups.items()}
    paired={}
    for k in ('all','3R','5R'):
        t=groups[k];y=t.actual.to_numpy();p=t.schedule_selector.to_numpy();b=t.unified.to_numpy();q=np.clip(p,1e-7,1-1e-7);r=np.clip(b,1e-7,1-1e-7)
        v=pd.DataFrame({'date':t.date.to_numpy(),'event':t.event.to_numpy(),'hit':((p>=.5)==y).astype(float)-((b>=.5)==y).astype(float),'ll':-y*np.log(q)-(1-y)*np.log1p(-q)+y*np.log(r)+(1-y)*np.log1p(-r),'n':1}).groupby(['date','event']).sum().to_numpy()
        rng=np.random.default_rng(113026);a=v[rng.integers(len(v),size=(10000,len(v)))].sum(1);z=a[:,:2]/a[:,2,None];delta=v.sum(0)
        paired[k]={'events':len(v),'accuracy_delta':float(delta[0]/delta[2]),'accuracy_ci95':np.quantile(z[:,0],[.025,.975]).tolist(),'log_loss_delta':float(delta[1]/delta[2]),'log_loss_ci95':np.quantile(z[:,1],[.025,.975]).tolist()}
    return {'schema':'WSHLX_TIMING_SCHEDULE_SELECTOR_V1','source_archive_sha256':SHA,'train_policy':'Earlier-year matched out-of-fold loss, averaged per bout; 50 pseudo-bout shrinkage; minimum 30 prior schedule bouts; ties prefer Unified; one chosen model per schedule per year.','selections':selections,'test_fights':int(d.bout_id.nunique()),'scores':scores,'paired_vs_unified':paired,'prospective_fights':0,'promotion':False,'limitations':'Previously inspected historical cohort; selection rules devised after earlier subgroup analysis; not a pristine validation set; only common archived markets. No price or profit inference.'}
if __name__=='__main__':
    print(json.dumps(audit(sys.argv[1]),indent=2,allow_nan=False))
