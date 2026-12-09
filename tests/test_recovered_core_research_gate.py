"""Synthetic only. Recovered core registration and fail-closed future gate."""
from datetime import datetime,timedelta,timezone
from pathlib import Path
import sys,sqlite3
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from run_recovered_core_research import gate,registration,resolve,SCHEMA
FIRST=datetime(2026,12,12,15,tzinfo=timezone.utc)
NOW=FIRST-timedelta(hours=48)
def fighter(n,i,p):
    return dict(name=n,regional_id=i,ufcstats_profile_id=p,identity_source_url="https://www.ufc.com/athlete/fixture")
def fixture():
    return dict(schema=SCHEMA,event="SYNTHETIC ONLY",event_date="2026-12-12",first_fight_utc=FIRST.isoformat(),lineup_source_url="https://www.ufc.com/event/fixture",lineup_verified_by_caller=True,identity_verification_complete=True,verified_at_utc=NOW.isoformat(),UFC_history_current_through_last_completed_event_verified=True,last_completed_event_date="2026-12-05",fights=[dict(a=fighter("Fixture A",1,"0"*16),b=fighter("Fixture B",2,None),scheduled_rounds=3,weight_class="Middleweight Bout")])
def test_registered_lineage():
    r=registration()
    assert r["coverage"]=={"paired":8824,"missing":21}
    assert r["dataset"]["run_id"]==48404297325
    assert r["research_only"] and not r["production_migrated"]
    assert r["dataset_hashes"]["ufc_fight_stats.csv"]!=r["training_dataset_hashes"]["ufc_fight_stats.csv"]
def test_gate():
    d=fixture()
    assert gate(d,NOW,"2026-12-05")==FIRST
    with pytest.raises(ValueError):gate(d,FIRST,"2026-12-05")
    with pytest.raises(ValueError):gate(d,NOW,"2026-12-06")
    d["fights"][0]["odds"]=-110
    with pytest.raises(ValueError):gate(d,NOW,"2026-12-05")
@pytest.mark.parametrize("field,value",[("identity_verification_complete",False),("lineup_verified_by_caller",False),("UFC_history_current_through_last_completed_event_verified",False),("last_completed_event_date","2026-11-21"),("lineup_source_url","https://ufc.com.example.org/event/fixture")])
def test_gate_rejections(field,value):
    d=fixture();d[field]=value
    with pytest.raises(ValueError):gate(d,NOW,"2026-12-05")
def test_id_fail_closed():
    con=sqlite3.connect(":memory:")
    con.execute("CREATE TABLE fighters(fighter_id INTEGER,name TEXT)")
    con.execute("CREATE TABLE fighter_aliases(fighter_id INTEGER,source TEXT,source_id TEXT,name TEXT)")
    con.executemany("INSERT INTO fighters VALUES (?,?)",[(1,"Fixture A"),(2,"Fixture B")])
    con.execute("INSERT INTO fighter_aliases VALUES (1,'ufcstats',?,'Fixture A')",("0"*16,))
    t=dict(fighters=pd.DataFrame([dict(FIGHTER="Fixture A",URL="http://ufcstats.com/fighter-details/"+"0"*16)]),results=pd.DataFrame([dict(BOUT="Fixture A vs. Fixture C")]))
    d=fixture()
    assert [z["identity_status"] for z in resolve(t,d["fights"],con)[0]]==["PROFILE_ID_MATCH","REGIONAL_ONLY_NO_ARCHIVE_MATCH"]
    t["results"].loc[0,"BOUT"]="Fixture A vs. Fixture B"
    with pytest.raises(ValueError,match="collision"):resolve(t,d["fights"],con)
    t["results"].loc[0,"BOUT"]="Fixture A vs. Fixture C"
    con.execute("INSERT INTO fighter_aliases VALUES (2,'ufcstats',?,'Fixture B')",("0"*16,))
    with pytest.raises(ValueError,match="ownership"):resolve(t,d["fights"],con)
    con.close()
