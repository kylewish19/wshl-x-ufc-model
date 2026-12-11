"""Synthetic past-only style checks."""
from datetime import date
import numpy as np
from wshlx_ufc.strike_position_style import snapshot,total,build,N
def row():
    return {"SIG.STR.":(3,6),"TOTAL STR.":(5,8),"HEAD":(1,2),"BODY":(1,2),"LEG":(1,2),"DISTANCE":(2,4),"CLINCH":(1,2),"GROUND":(0,0),"rev":0}
def test_partition_and_complete_exposure():
    q=row()
    assert total([(1,q)],1).shape==(14,)
    assert total([(1,q)],2) is None
    assert total([(1,q),(1,q)],2) is None
    assert total([(1,{**q,"HEAD":(2,3)})],1) is None
    assert total([(1,{**q,"rev":None})],1) is None
def test_snapshot_missing_and_mirror():
    assert np.array_equal(snapshot([]),np.zeros(N))
    a=total([(1,row())],1)
    b=a*2
    z=snapshot([(300,a,b)]);w=snapshot([(300,b,a)])
    assert z.shape==w.shape==(30,) and z[0]>0 and z[1]>0
    assert np.array_equal(z[2:26].reshape(6,4)[:,[2,3,0,1]],w[2:26].reshape(6,4))
    assert np.array_equal(z[26:][[1,0,3,2]],w[26:])
def test_same_day_no_target_leakage():
    d=date(2024,1,1);later=date(2024,1,2)
    records=[dict(date=day,event=e,a="A",b=b,elapsed_seconds=300) for day,e,b in ((d,"One","B"),(d,"Two","C"),(later,"Three","D"))]
    rows={(r["event"],*sorted((r["a"],r["b"])),n):[(1,row())] for r in records for n in (r["a"],r["b"])}
    out,audit=build(records,rows)
    assert audit["paired_style_bouts"]==3
    assert not out[(d.isoformat(),"Two","A","C")][2].any()
    assert out[(later.isoformat(),"Three","A","D")][2][0]>0
    assert not out[(later.isoformat(),"Three","A","D")][3].any()
    rows[("Three","A","D","A")]=[(1,{**row(),"rev":99})]
    revised,_=build(records,rows)
    np.testing.assert_array_equal(out[(later.isoformat(),"Three","A","D")][2],revised[(later.isoformat(),"Three","A","D")][2])
