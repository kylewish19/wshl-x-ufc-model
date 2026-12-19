from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from audit_archived_double_chance import audit

def test_archived_double_chance():
    a=audit()
    assert a["prospective_count"]==0 and not a["actual_wagers"]
    for name,w,priced_w,pnl in (("reference",33,16,6.452155603199247),("historical",35,15,6.784167522808497),("unified",35,16,6.415043098845364)):
        s=a["models"][name]["overall"]
        assert (s["fights"],s["W"],s["priced_fights"],s["priced_W"])==(52,w,25,priced_w)
        assert s["net_units"]==pytest.approx(pnl)
