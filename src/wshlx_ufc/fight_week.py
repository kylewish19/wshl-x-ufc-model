"""Fight-week facts for the 2027 Stage A review: validation and caution notes.

Operator-confirmed, sourced facts (replacement and notice, weigh-in result, catchweight,
altitude). Notes are informational and are attached AFTER the frozen picks are assembled;
they never change a pick, probability or posture. Historical rates come from
reports/model_health/2026-12-20_FIGHT_WEEK_NOT_ADVANCED.json (2010-2026, Wikipedia facts).
"""
from .season_markets import check

SIDE_KEYS = {"replacement", "notice_days", "missed_weight", "lbs_over"}
KEYS = {"a", "b", "catchweight_lbs", "altitude_1200m", "weigh_ins_complete", "source"}
RECEIPT = "reports/model_health/2026-12-20_FIGHT_WEEK_NOT_ADVANCED.json"
# (label, historical win rate, fighters) from the receipt's descriptive table, 2010-2026.
RATES = {
    "short_notice_le_14": (0.3421, 418),
    "notice_15_28": (0.4129, 264),
    "notice_gt_28": (0.4718, 373),
    "missed_weight": (0.4226, 310),
    "missed_3_plus": (0.3804, 92),
    "opponent_missed": (0.5774, 310),
}


def _num(v, lo, hi):
    return type(v) in (int, float) and lo <= v <= hi


def validate(fw, provenance, cutoff):
    """Strict shape. Unknown is null, never guessed. Weigh-in fields need weigh_ins_complete."""
    check(isinstance(fw, dict) and set(fw) == KEYS, "fight_week fields")
    provenance(fw["source"], cutoff)
    check(type(fw["weigh_ins_complete"]) is bool, "weigh_ins_complete must be true or false")
    check(fw["catchweight_lbs"] is None or _num(fw["catchweight_lbs"], 100, 300), "catchweight lbs")
    check(fw["altitude_1200m"] is None or type(fw["altitude_1200m"]) is bool, "altitude flag")
    for side in ("a", "b"):
        s = fw[side]
        check(isinstance(s, dict) and set(s) == SIDE_KEYS, "fight_week side fields")
        check(type(s["replacement"]) is bool, "replacement must be true or false")
        check(s["notice_days"] is None or (type(s["notice_days"]) is int and 0 <= s["notice_days"] <= 365),
              "notice days")
        check(s["replacement"] or s["notice_days"] is None, "notice days only for a replacement")
        if not fw["weigh_ins_complete"]:
            check(s["missed_weight"] is None and s["lbs_over"] is None, "weigh-in result before weigh-ins")
        else:
            check(type(s["missed_weight"]) is bool, "weigh-in result required after weigh-ins")
        check(s["lbs_over"] is None or (s["missed_weight"] is True and _num(s["lbs_over"], 0.1, 30)),
              "pounds over only for a missed weight")


def _rate(key):
    r, n = RATES[key]
    who = "fighters whose opponent missed weight" if key == "opponent_missed" else "such fighters"
    return f"since 2010 {who} won {r:.0%} ({n})"


def notes(fw, names):
    """Caution notes per fighter. Pure function of the confirmed facts."""
    out = []
    for side, other in (("a", "b"), ("b", "a")):
        s, o, who = fw[side], fw[other], names[side]
        if s["replacement"]:
            d = s["notice_days"]
            if d is not None and d <= 14:
                out.append(f"{who}: short-notice replacement ({d} days); {_rate('short_notice_le_14')}.")
            elif d is not None and d <= 28:
                out.append(f"{who}: replacement on {d} days' notice; {_rate('notice_15_28')}.")
            else:
                out.append(f"{who}: replacement ({'notice unknown' if d is None else f'{d} days'}); {_rate('notice_gt_28')}.")
        if s["missed_weight"]:
            lbs = s["lbs_over"]
            key = "missed_3_plus" if lbs is not None and lbs >= 3 else "missed_weight"
            out.append(f"{who}: missed weight{'' if lbs is None else f' by {lbs:g} lb'}; {_rate(key)}.")
        if o["missed_weight"]:
            out.append(f"{who}: opponent missed weight; {_rate('opponent_missed')}.")
    if fw["catchweight_lbs"] is not None:
        out.append(f"Catchweight bout at {fw['catchweight_lbs']:g} lb.")
    if fw["altitude_1200m"]:
        out.append("Event at altitude (1,200 m or higher).")
    if not fw["weigh_ins_complete"]:
        out.append("Weigh-ins not yet complete; weight facts unknown.")
    return out


def attach(row, fw, names):
    """Return a copy of a frozen final row with fight-week facts and notes; picks untouched."""
    z = dict(row)
    z["fight_week"] = dict(facts=fw, caution_notes=notes(fw, names), informational_only=True,
                           source_receipt=RECEIPT)
    return z
