import copy,json,hashlib
from datetime import datetime,timezone
import pytest
from test_combined_research_grade import fixture
from wshlx_ufc.double_chance_price_ledger import freeze,settle,cumulative

def blob(x):return json.dumps(x).encode()

def inputs():
    b,a,e=fixture()
    lock=json.loads(b)
    now=datetime.fromisoformat("2026-12-04T14:00:00+00:00")
    q={"schema":"WSHLX_FANDUEL_DOUBLE_CHANCE_QUOTES_V1","run_kind":"SYNTHETIC_CONTRACT_TEST","sportsbook":"FanDuel","verified_by_caller":True,"event":lock["event"],"event_date":lock["event_date"],"lock_sha256":hashlib.sha256(b).hexdigest(),"quotes":[{"fight_no":1,"fighter_id":1,"pair":"KO_OR_DEC","american_odds":150,"captured_at_utc":"2026-12-04T13:30:00+00:00","evidence_url":"https://example.invalid/quote"}]}
    return b,a,e,q,now

def test_price_and_settle():
    b,a,e,q,now=inputs()
    p=freeze(b,e,blob(q),now,synthetic=True);raw=blob(p)
    ep={"sha256":hashlib.sha256(raw).hexdigest(),"published_at_utc":"2026-12-04T14:05:00+00:00","externally_verified_by_caller":True,"evidence_url":"https://example.invalid/price"}
    g=settle(b,e,blob(q),raw,ep,a,synthetic=True)
    x=g["models"]["reference:raw"]["overall"]
    assert x["fights"]==2 and x["priced_fights"]==1 and x["net_units"]==1.5
    assert g["nondecisive_settlements_not_assumed"]["reference:raw"]==1
    assert cumulative([g],synthetic=True)["models"]==g["models"]
    with pytest.raises(ValueError,match="Duplicate"):cumulative([g,g],synthetic=True)
    with pytest.raises(ValueError,match="cohort"):cumulative([g])
    with pytest.raises(ValueError):settle(b,e,blob(q),raw+b" ",ep,a,synthetic=True)
    ep["published_at_utc"]="2026-12-05T15:00:00+00:00"
    with pytest.raises(ValueError,match="window"):settle(b,e,blob(q),raw,ep,a,synthetic=True)

def test_reject_invalid_prices():
    b,a,e,q,now=inputs()
    with pytest.raises(ValueError,match="run kind"):freeze(b,e,blob(q),now)
    for field,value in (("sportsbook","Other"),("lock_sha256","incorrect")):
        bad={**q,field:value}
        with pytest.raises(ValueError):freeze(b,e,blob(bad),now,synthetic=True)
    for field,value in (("fighter_id",999),("american_odds",0),("captured_at_utc","2026-12-05T15:01:00+00:00")):
        bad=copy.deepcopy(q);bad["quotes"][0][field]=value
        with pytest.raises(ValueError):freeze(b,e,blob(bad),now,synthetic=True)
    with pytest.raises(ValueError,match="Duplicate"):freeze(b,e,blob({**q,"quotes":q["quotes"]*2}),now,synthetic=True)
    with pytest.raises(ValueError,match="precede"):freeze(b,e,blob(q),datetime(2026,12,5,15,tzinfo=timezone.utc),synthetic=True)
