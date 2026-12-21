"""Virginia MMA grading and exact unit arithmetic. No settlement by guesswork."""
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction

from .season_markets import METHODS, check, profit

OUTCOMES = ("W", "L", "P", "V", "PENDING")
VOID = ("CANCELED_VOID", "REPLACED", "POSTPONED_OVER_48H")


def units(value, *, zero=False):
    check(isinstance(value, (str, int)) and not isinstance(value, bool), "decimal string or integer units")
    amount = Fraction(Decimal(value))
    check(amount > 0 or (zero and amount == 0), "invalid units")
    return amount


def cash(outcome, odds, stake, paid=None):
    """Settled stake includes refunds. Risk excludes pushes and voids."""
    check(outcome in OUTCOMES, "bad settlement")
    if odds is None or stake is None or outcome == "PENDING":
        return None
    s = units(stake)
    gain = profit(odds)
    ret = {"W": s * (1 + gain), "L": 0 * s, "P": s, "V": s}[outcome]
    if paid is not None:
        ret = units(paid, zero=True)
        check((ret >= s if outcome == "W" else ret == 0 if outcome == "L" else ret == s),
              "inconsistent ticket payout")
    return dict(staked=s, risked=s if outcome in ("W", "L") else 0*s, returned=ret, net=ret-s)


def validate_result(r):
    check(set(r) == {"status", "winner", "method", "elapsed_seconds", "scheduled_rounds",
                     "last_round_signaled", "all_rounds_completed", "draw_offered"}, "result schema")
    status, w, m = r["status"], r["winner"], r["method"]
    n, elapsed = r["scheduled_rounds"], r["elapsed_seconds"]
    check(type(n) is int and n in (3, 5), "bad format")
    check(status in (*VOID, "POSTPONED", "NC", "DRAW", "DQ", "DECISIVE"), "result status")
    check(w in ("a", "b") if status in ("DECISIVE", "DQ") else w is None, "winner")
    check(m in METHODS if status == "DECISIVE" else m is None, "method")
    check(elapsed is None or type(elapsed) is int and 0 <= elapsed <= 300*n, "elapsed")
    last, done = r["last_round_signaled"], r["all_rounds_completed"]
    check(last is None or type(last) is int and 1 <= last <= n, "referee signal")
    check(all(x is None or type(x) is bool for x in (done, r["draw_offered"])), "boolean facts")
    if done:
        check(elapsed in (None, 300*n) and last in (None, n), "distance conflict")
    if elapsed is not None and last is not None:
        check(300*(last-1) <= elapsed <= 300*last, "signal and time conflict")
    if status in VOID + ("POSTPONED",):
        check(elapsed is last is done is None, "uncontested bout")


def grade(spec, n, r):
    if not spec:
        return "UNAVAILABLE"
    if not r:
        return "PENDING"
    kind, status = spec["kind"], r["status"]
    if status in VOID or (r["scheduled_rounds"] != n and kind != "moneyline"):
        return "V"
    if status == "POSTPONED":
        return "PENDING"
    if kind == "moneyline":
        if status in ("DRAW", "NC"):
            return "V"
        hit = r["winner"] == spec["side"]
    elif kind in ("method", "double_chance", "fight_end_method"):
        if status in ("DQ", "NC"):
            return "V" if kind == "method" else "PENDING"
        if status == "DRAW":
            return "L" if r["draw_offered"] is True and kind == "method" else "PENDING"
        hit = (spec.get("side", r["winner"]) == r["winner"] and
               r["method"] in spec.get("methods", [spec.get("method")]))
    elif status == "NC":
        # Already-decided props may stand. Require a documented book decision.
        return "PENDING"
    elif kind == "total_rounds" and r["elapsed_seconds"] is not None:
        hit = (r["elapsed_seconds"] > spec["threshold"]*300) == (spec["direction"] == "OVER")
    elif kind == "round_to_start" and r["last_round_signaled"] is not None:
        hit = (r["last_round_signaled"] >= spec["round"]) == (spec["outcome"] == "YES")
    elif kind == "goes_distance" and r["all_rounds_completed"] is not None:
        hit = r["all_rounds_completed"] == (spec["outcome"] == "YES")
    else:
        return "PENDING"
    return "W" if hit else "L"


def ratio(n, d):
    return float(n / d) if d else None


def summary(rows):
    count = Counter(r["outcome"] for r in rows)
    priced = [r for r in rows if r["american_odds"] is not None]
    settled = [r["units"] for r in rows if r["units"] is not None]
    totals = {k: sum((Fraction(c[k]) for c in settled), Fraction(0))
              for k in ("staked", "risked", "returned", "net")}
    issued = len(rows) - count["UNAVAILABLE"]
    return dict(slots=len(rows), picks=issued, priced=len(priced), missing_price=issued-len(priced),
                coverage=ratio(len(priced), issued), priced_settled=len(settled),
                **{k: count[k] for k in (*OUTCOMES, "UNAVAILABLE")},
                win_pct=ratio(100 * count["W"], count["W"] + count["L"]),
                units={k: str(v) for k, v in totals.items()} if settled else None,
                roi_pct=ratio(100 * totals["net"], totals["risked"]))


def breakdown(rows):
    out = {"ytd": summary(rows)}
    for field in ("event_id", "month", "category", "model_version", "timing_kind"):
        groups = defaultdict(list)
        for r in rows:
            if r.get(field):
                groups[r[field]].append(r)
        out[field] = {k: summary(v) for k, v in sorted(groups.items())}
    return out


def diagnostics(rows):
    """Accuracy only. Do not rerank around missing, pending or canceled results."""
    exact = [r for r in rows if r["category"] == "winner_method"]
    judged = [r for r in exact if r["result"] and r["result"]["status"] == "DECISIVE"
              and r["result"]["scheduled_rounds"] == r["scheduled_rounds"]]
    by_method = {}
    for m in METHODS:
        actual = [r for r in judged if r["result"]["method"] == m]
        pred = [r for r in judged if r["market_spec"]["method"] == m]
        marginal = [r for r in judged if r["method_only"] == m]
        correct = sum(r["result"]["method"] == m for r in marginal)
        hits = sum(r["market_spec"]["side"] == r["result"]["winner"] and
                   r["market_spec"]["method"] == m for r in actual)
        by_method[m] = dict(actual=len(actual), exact_hits=hits, exact_predicted=len(pred),
                            exact_precision=ratio(hits, len(pred)), exact_recall=ratio(hits, len(actual)),
                            method_only_hits=correct, method_only_predicted=len(marginal),
                            method_only_precision=ratio(correct, len(marginal)),
                            method_only_recall=ratio(correct, len(actual)))
    cards = defaultdict(list)
    for r in exact:
        cards[r["event_id"]].append(r)
    top = {}
    for k in (2, 3, 4, 5):
        sets = [sorted(g, key=lambda r: (-r["probability"], r["bout_id"]))[:k]
                for g in cards.values() if len(g) >= k]
        scored = [[(r["market_spec"]["side"], r["market_spec"]["method"]) ==
                   (r["result"]["winner"], r["result"]["method"]) for r in group]
                  for group in sets if all(r in judged for r in group)]
        hits = sum(map(sum, scored))
        top[str(k)] = dict(eligible_cards=len(sets), scored_cards=len(scored), hits=hits,
                           picks=k*len(scored), accuracy=ratio(hits, k*len(scored)),
                           perfect_cards=sum(all(c) for c in scored))
    return dict(decisive=len(judged), methods=by_method, top=top,
                method_only_correct=sum(r["result"]["method"] == r["method_only"] for r in judged))

def forecast_accuracy(rows):
    """Results of frozen forecasts, independent of prices, refunds or settlement overrides."""
    scored = [r for r in rows if r["result"] and r["result"]["status"] == "DECISIVE"
              and r["scheduled_rounds"] == r["result"]["scheduled_rounds"] and r["market_spec"]]
    def measure(group):
        stats = Counter(grade(r["market_spec"], r["scheduled_rounds"], r["result"]) for r in group)
        n = stats["W"] + stats["L"]
        return dict(graded=n, correct=stats["W"], incorrect=stats["L"],
                    pending_evidence=stats["PENDING"], accuracy=ratio(stats["W"], n))
    result = {}
    for category in ("winner", "winner_method", "timing"):
        group = [r for r in scored if r["category"] == category]
        result[category] = measure(group)
    exact = [r for r in scored if r["category"] == "winner_method"]
    n = len(exact)
    hits = sum(r["result"]["method"] == r["method_only"] for r in exact)
    result["method_only"] = dict(graded=n, correct=hits, incorrect=n-hits, accuracy=ratio(hits, n))
    return result
