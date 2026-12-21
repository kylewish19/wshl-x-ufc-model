"""Research-only factorized joint outcome/timing model.
Direct six-state symmetric head, prior conditional finish-bin distributions.
No target-fight timing input; no odds; same total probability mass as risk model.
"""
import numpy as np
from wshlx_ufc.competing_risk_timing import mirror, logistic
SWAP=np.array([3,4,5,0,1,2])
def design(x,s):
    if s not in (900,1500):raise ValueError("Invalid schedule")
    return np.r_[x,float(s==1500)]
def fit(rows,c=.005):
    xx=[];yy=[];counts={s:np.zeros((2,s//150)) for s in (900,1500)}
    for r in rows:
        m={"KO_TKO":0,"SUB":1,"DEC":2}[r["method"]]
        y=3*(1-r["a_win"])+m
        xx.extend((design(r["x"],r["scheduled"]),design(mirror(r["x"]),r["scheduled"])))
        yy.extend((y,int(SWAP[y])))
        if m!=2:
            b=int(np.ceil(r["elapsed"]/150))-1
            if not 0<=b<r["scheduled"]//150:raise ValueError("Bad finish time")
            counts[r["scheduled"]][m,b]+=1
    model=logistic(np.asarray(xx),np.asarray(yy),c)
    if not np.array_equal(model[-1].classes_,np.arange(6)):raise ValueError("Missing classes")
    # Fixed Dirichlet smoothing; shared across fighter sides, no outcome-specific tuning.
    priors={s:(a+1)/(a+1).sum(1,keepdims=True) for s,a in counts.items()}
    return model,priors
def predict(model,priors,x,s):
    p=model.predict_proba(np.stack((design(x,s),design(mirror(x),s))))
    q=(p[0]+p[1,SWAP])/2
    b=priors[s]
    finishes=np.column_stack((q[0]*b[0],q[1]*b[1],q[3]*b[0],q[4]*b[1]))
    terminal=q[[2,5]]
    survival=1-np.cumsum(finishes.sum(1))
    rounds=finishes.reshape(-1,2,4).sum(1)
    if not np.isclose(survival[-1],terminal.sum()) or not np.isclose(rounds.sum()+terminal.sum(),1):raise ValueError("Mass drift")
    if (survival<-1e-10).any() or (np.diff(survival)>1e-10).any():raise ValueError("Survival invalid")
    return survival,rounds,terminal
