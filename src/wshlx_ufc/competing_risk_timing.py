"""Research-only competing-risk discrete survival model.
Classes: continue, A KO, A SUB, B KO, B SUB. Conditional decision
winner is a separate terminal head; all probabilities share one unit mass.
"""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
SWAP=np.array([0,3,4,1,2])
CAUSES=("A_KO","A_SUB","B_KO","B_SUB")

def mirror(x):
    x=np.asarray(x,float)
    if x.shape!=(158,) or not np.isfinite(x).all():raise ValueError("Invalid vector")
    # A38, B38, A16+B16 pace, A25+B25 historical round outcomes.
    return np.r_[x[38:76],x[:38],x[92:108],x[76:92],x[133:158],x[108:133]]

def design(x,s,dynamic=False):
    x=np.asarray(x,float)
    if x.shape!=(158,) or not np.isfinite(x).all() or s not in (900,1500):raise ValueError("Invalid input")
    n=s//150;i=np.arange(n);t=np.eye(10)[i];five=float(s==1500)
    out=np.c_[np.tile(x,(n,1)),t,np.full(n,five),t*five]
    if dynamic:
        a=x[108:133].reshape(5,5)[i//2];b=x[133:158].reshape(5,5)[i//2]
        # Measured prior round risk sets and shrunk cause-specific offensive
        # rates x opposing historical vulnerability (not causal interactions).
        cross=np.c_[a[:,1]*b[:,3],a[:,2]*b[:,4],b[:,1]*a[:,3],b[:,2]*a[:,4]]
        out=np.c_[out,a,b,cross]
    return out

def probability_mass(h,p_dec_a):
    h=np.asarray(h,float)
    if h.ndim!=2 or h.shape not in ((6,5),(10,5)) or not np.isfinite(h).all() or (h<0).any() or not np.allclose(h.sum(1),1):raise ValueError("Invalid cause hazards")
    if not np.isfinite(p_dec_a) or not 0<=p_dec_a<=1:raise ValueError("Invalid decision head")
    survival=np.cumprod(h[:,0]);before=np.r_[1.,survival[:-1]]
    finishes=before[:,None]*h[:,1:]
    rounds=finishes.reshape(-1,2,4).sum(1)
    terminal=survival[-1]*np.array([p_dec_a,1-p_dec_a])
    assert np.isclose(rounds.sum()+terminal.sum(),1,atol=1e-10)
    return survival,rounds,terminal

def logistic(x,y,c):
    return make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2000)).fit(x,y)

def fit_decision(rows,c=.025):
    x=[];y=[]
    for r in rows:
        if r["method"]!="DEC":continue
        x.extend((r["x"],mirror(r["x"])));y.extend((r["a_win"],1-r["a_win"]))
    return logistic(np.asarray(x),np.asarray(y),c)

def fit_hazard(rows,c,dynamic=False):
    xs=[];ys=[]
    for r in rows:
        n=int(np.ceil(r["elapsed"]/150))
        y=np.zeros(n,int)
        if r["method"]!="DEC":y[-1]=1+int(r["method"]=="SUB")+2*(1-r["a_win"])
        xs.extend((design(r["x"],r["scheduled"],dynamic)[:n],design(mirror(r["x"]),r["scheduled"],dynamic)[:n]))
        ys.extend((y,SWAP[y]))
    m=logistic(np.vstack(xs),np.concatenate(ys),c)
    if not np.array_equal(m[-1].classes_,np.arange(5)):raise ValueError("Missing cause classes")
    return m

def predict(hazard,decision,x,s,dynamic=False):
    h=(hazard.predict_proba(design(x,s,dynamic))+hazard.predict_proba(design(mirror(x),s,dynamic))[:,SWAP])/2
    p=decision.predict_proba(np.stack((x,mirror(x))))[:,1]
    return probability_mass(h,float((p[0]+1-p[1])/2))

def score(r,survival,rounds,terminal):
    n=len(rounds);winner=0 if r["a_win"] else 1
    y=4*n+winner if r["method"]=="DEC" else 4*(int(np.ceil(r["elapsed"]/300))-1)+2*winner+int(r["method"]=="SUB")
    q=np.r_[rounds.ravel(),terminal]
    round_p=np.r_[rounds.sum(1),terminal.sum()]
    actual_round=n if r["method"]=="DEC" else int(np.ceil(r["elapsed"]/300))-1
    six=np.r_[rounds[:,0].sum(),rounds[:,1].sum(),terminal[0],rounds[:,2].sum(),rounds[:,3].sum(),terminal[1]]
    method=2 if r["method"]=="DEC" else int(r["method"]=="SUB")
    a=int(six[:3].sum()<.5);m=int(np.argmax(six[3*a:3*a+3]))
    return dict(joint_logloss=float(-np.log(max(q[y],1e-12))),joint_hit=int(q.argmax()==y),
      round_logloss=float(-np.log(max(round_p[actual_round],1e-12))),round_hit=int(round_p.argmax()==actual_round),
      predicted_round="GTD" if round_p.argmax()==n else str(round_p.argmax()+1),
      actual_round="GTD" if actual_round==n else str(actual_round+1),
      six_logloss=float(-np.log(max(six[3*winner+method],1e-12))),winner_hit=int(a==winner),winner_method_hit=int(a==winner and m==method))
