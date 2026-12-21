"""Synthetic tests for prior-opponent measurement exposure and frozen dates."""
from datetime import date
import numpy as np
from wshlx_ufc.strike_opponent_residuals import fresh,vector,frozen,update,build,N
def row():
    return {"SIG.STR.":(3,6),"TOTAL STR.":(5,8),"HEAD":(1,2),"BODY":(1,2),"LEG":(1,2),"DISTANCE":(2,4),"CLINCH":(1,2),"GROUND":(0,0),"rev":0}
def test_exposure_and_residual_direction():
    a=fresh();b=fresh()
    assert frozen(a) is None and np.array_equal(vector(a),np.zeros(N))
    u=np.r_[np.tile([1.,2.],6),0,0];v=2*u
    update(b,v,u,900,None)
    assert b["adj_n"]==0 and not vector(b).any()
    pace,acc=frozen(b)
    update(a,u,v,900,(pace,acc))
    assert a["adj_n"]==1 and a["adj_sec"]==900
    np.testing.assert_allclose(a["volume"],np.stack((u[:12].reshape(6,2),v[:12].reshape(6,2)))[:,:,1]-pace[::-1])
    assert vector(a).shape==(38,)
def test_same_day_freeze_and_target_mutation():
    days=[date(2024,1,1),date(2024,1,1),date(2024,1,2),date(2024,1,3)]
    pairs=[("A","B"),("A","C"),("B","C"),("A","B")]
    records=[dict(date=d,event=str(i),a=a,b=b,elapsed_seconds=300) for i,(d,(a,b)) in enumerate(zip(days,pairs))]
    rows={(r["event"],*sorted((r["a"],r["b"])),n):[(1,row())] for r in records for n in (r["a"],r["b"])}
    out,audit=build(records,rows)
    assert audit["paired_measured_bouts"]==4 and audit["adjusted_fighter_bouts"]==4
    assert not out[("2024-01-01","1","A","C")][2].any()
    assert not out[("2024-01-02","2","B","C")][2].any()
    assert out[("2024-01-03","3","A","B")][3][0]>0
    rows[("3","A","B","A")]=[(1,{**row(),"rev":99})]
    updated,_=build(records,rows)
    np.testing.assert_array_equal(updated[("2024-01-03","3","A","B")][3],out[("2024-01-03","3","A","B")][3])
