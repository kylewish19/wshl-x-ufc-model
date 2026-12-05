from datetime import date
import numpy as np
from wshlx_ufc.timing_round_history_research import build,eligible,snapshot,features

def test_finish_round_exposure_and_no_same_day_leakage():
    d=date(2024,1,1);e=date(2024,1,2)
    a=dict(date=d,event="E1",a="A",b="B",elapsed_seconds=450,method="SUB",result=("W","L"))
    b=dict(date=d,event="E2",a="A",b="C",elapsed_seconds=900,method="DEC",result=("L","W"))
    c=dict(date=e,event="E3",a="B",b="A",elapsed_seconds=900,method="DEC",result=("L","W"))
    sched={("E1","A","B"):900,("E2","A","C"):900,("E3","A","B"):900}
    out,audit=build([a,b,c],sched)
    assert np.array_equal(out[(d.isoformat(),"E2","A","C")][2],snapshot(np.zeros((5,5))))
    _,_,vb,va=out[(e.isoformat(),"E3","A","B")]
    ha=np.zeros((5,5));ha[:3,0]=[2,2,1];ha[1,2]=1
    hb=np.zeros((5,5));hb[:2,0]=1;hb[1,4]=1
    assert np.allclose(va,snapshot(ha)) and np.allclose(vb,snapshot(hb))
    f=dict(event_date=e.isoformat(),event="E3",feature_as_of_exclusive=e.isoformat(),fighter_a="A",fighter_b="B")
    assert np.array_equal(features(f,out),features(dict(f,fighter_a="B",fighter_b="A"),out))
    assert audit["eligible_prior_bouts"]==3

def test_unsupported_outcome_and_schedule():
    r=dict(date=date(2024,1,1),method="DEC",result=("W","L"),elapsed_seconds=600)
    assert not eligible(r,900)
    assert not eligible(dict(r,method="DQ"),900)
    assert not eligible(dict(r,method="SUB"),None)
    assert eligible(dict(r,method="SUB"),900)
