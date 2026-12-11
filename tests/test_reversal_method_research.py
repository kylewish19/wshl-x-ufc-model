from datetime import date
import numpy as np
from wshlx_ufc.reversal_method_research import snapshot,build,features

def test_missing_distinct_from_measured_zero():
    a=snapshot([None]);b=snapshot([(0,0,900,3,0,0)])
    assert a[0]==0 and b[0]==1 and a[1]==0 and b[1]>0
    assert a[2]>b[2]

def test_prior_only_and_orientation():
    d=date(2024,1,1);e=date(2024,1,2)
    rows=[dict(date=d,event="E1",a="A",b="B",elapsed_seconds=300),dict(date=d,event="E2",a="A",b="C",elapsed_seconds=300),dict(date=e,event="E3",a="B",b="A",elapsed_seconds=300)]
    stats={("E1","A","B","A",1):(2,20),("E1","A","B","B",1):(0,120)}
    out,audit=build(rows,stats)
    assert np.array_equal(out[(d.isoformat(),"E2","A","C")][2],snapshot([]))
    f=dict(event_date=e.isoformat(),feature_as_of_exclusive=e.isoformat(),event="E3",fighter_a="B",fighter_b="A")
    a=features(f,"a",out);b=features(f,"b",out)
    assert np.array_equal(a[:8],b[8:]) and np.array_equal(a[8:],b[:8])
    assert b[2]>a[2] and audit["paired_measured_bouts"]==1

def test_partial_data_not_zero_filled():
    rows=[dict(date=date(2024,1,1),event="E",a="A",b="B",elapsed_seconds=600)]
    stats={("E","A","B","A",1):(0,0),("E","A","B","B",1):(0,0)}
    _,audit=build(rows,stats)
    assert audit["paired_measured_bouts"]==0
