"""Strictly historical six-state conditional rates; frozen annual evaluation.
No model fitting, no production mutation.
"""
import numpy as np
import pandas as pd
from wshlx_ufc.historical_rates import DEFAULT_SPLITS,DEFAULT_CATEGORICAL_SPLITS,DEFAULT_INTERACTIONS
STATES=("WIN_KO_TKO","WIN_SUB","WIN_DEC","LOSS_KO_TKO","LOSS_SUB","LOSS_DEC")
FIELDS=("win_ko","win_sub","win_dec","loss_ko","loss_sub","loss_dec","log_prior_bucket_n","missing_bucket")
ALPHA=20.
def buckets(f):
    z={s.name:s.bucket(f[s.column]) for s in DEFAULT_SPLITS}
    for c in DEFAULT_CATEGORICAL_SPLITS:
        z[c]=f[c].astype("string")
    for a,b in DEFAULT_INTERACTIONS:
        z[a+"__x__"+b]=z[a]+" | "+z[b]
    assert len(z)==57
    return pd.DataFrame(z,index=f.index)
def states(f):
    return (3*(1-f.win.to_numpy(int))+f.fight_method.map({"KO_TKO":0,"SUB":1,"DEC":2}).to_numpy(int))
def encoded(b,y,dates,*,years=range(2022,2027)):
    # Require sorted chronological rows; day-level aggregates avoid same-day updates.
    b=b.reset_index(drop=True);d=pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
    assert d.is_monotonic_increasing and not d.isna().any()
    y=np.asarray(y,int);assert len(y)==len(b)==len(d) and ((y>=0)&(y<6)).all()
    hot=np.eye(6,dtype=np.float64)[y];cs=list(range(6))
    target=pd.DataFrame(hot,columns=cs)
    day=target.assign(day=d).groupby("day",sort=True)[cs].sum()
    global_prior=(day.cumsum()-day+1).div((day.cumsum()-day).sum(axis=1)+6,axis=0)
    prior=global_prior.reindex(d).to_numpy()
    eval_mask=d.dt.year.isin(years).to_numpy()
    eval_indices=np.flatnonzero(eval_mask)
    train_out=np.empty((len(b),len(b.columns)*8),float)
    test_out=np.empty((len(eval_indices),len(b.columns)*8),float)
    for j,name in enumerate(b):
        vals=b[name];missing=vals.isna().to_numpy()
        tmp=target.assign(bucket=vals,day=d)
        agg=tmp.groupby(["bucket","day"],sort=True,observed=True)[cs].sum()
        past=agg.groupby(level=0,sort=False).cumsum()-agg
        ix=pd.MultiIndex.from_arrays([vals,d])
        counts=past.reindex(ix).fillna(0).to_numpy()
        n=counts.sum(1)
        train_out[:,j*8:j*8+8]=np.c_[(counts+ALPHA*prior)/(n[:,None]+ALPHA),np.log1p(n),missing]
        for yr in years:
            tr=d.dt.year.to_numpy()<yr;te=d.dt.year.to_numpy()==yr
            if not te.any():continue
            gp=(hot[tr].sum(0)+1)/(tr.sum()+6)
            tab=tmp.loc[tr].groupby("bucket",observed=True)[cs].sum()
            cnt=tab.reindex(vals[te]).fillna(0).to_numpy();nn=cnt.sum(1)
            where=np.searchsorted(eval_indices,np.flatnonzero(te))
            test_out[where,j*8:j*8+8]=np.c_[(cnt+ALPHA*gp)/(nn[:,None]+ALPHA),np.log1p(nn),missing[te]]
    for a in (train_out,test_out):
        assert np.isfinite(a).all()
        assert np.allclose(a.reshape(len(a),-1,8)[:,:,:6].sum(2),1)
    return train_out,test_out,eval_indices
def synthetic():
    d=pd.to_datetime(["2020-01-01","2020-01-01","2020-01-02","2022-01-01","2022-01-02"])
    b=pd.DataFrame({"x":pd.Series(["a","a","a","a",None],dtype="string")})
    y=np.array([0,3,1,2,5])
    a,t,i=encoded(b,y,d,years=(2022,))
    assert np.allclose(a[:2,:6],1/6) and np.all(a[:2,6]==0)
    assert np.isclose(a[2,6],np.log1p(2)) and np.isclose(t[0,6],np.log1p(3))
    assert t[1,6]==0 and t[1,7]==1
    z=y.copy();z[3:]=[5,0];aa,tt,_=encoded(b,z,d,years=(2022,))
    np.testing.assert_array_equal(a[:4],aa[:4]);np.testing.assert_array_equal(t,tt)
    z=y.copy();z[0]=2;aa,_,_=encoded(b,z,d,years=(2022,))
    np.testing.assert_array_equal(a[:2],aa[:2]);assert not np.array_equal(a[2],aa[2])
    perm=[1,0,2,3,4];aa,tt,_=encoded(b.iloc[perm],y[perm],d[perm],years=(2022,))
    np.testing.assert_array_equal(a[perm],aa);np.testing.assert_array_equal(t,tt)
    return True
