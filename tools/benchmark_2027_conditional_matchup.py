"""Fixed, prior-year method offsets for opponent-specific KO and SUB evidence."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from benchmark_offseason_nested_architecture import ROOT, JOINT, read, sha, csv
from benchmark_offseason_grappling_count_ablation import paired_ci, scores


def data(ensemble, matrix, cfg):
    assert sha(ensemble/"forecasts.csv") == cfg["ensemble_sha256"]
    assert sha(matrix/"features.csv") == cfg["feature_sha256"]
    assert sha(matrix/"labels.csv") == cfg["mapped_labels_sha256"]
    f = csv(ensemble/"forecasts.csv")
    f = f[f.arm == cfg["base"]].sort_values(["date","fight_id"]).reset_index(drop=True)
    assert len(f) == 1562 and f.fight_id.is_unique
    labels = csv(matrix/"labels.csv")
    columns = {"fight_id","date","fighter","gr_measured_minutes","gr_opp_measured_minutes",
               "ufc_fights","opp_ufc_fights"}
    columns.update(x for kind in ("ko","sub") for pair in cfg[kind] for x in pair)
    static = pd.read_csv(matrix/"features.csv", parse_dates=["date"], float_precision="round_trip",
                         usecols=lambda x:x in columns or x.startswith("dv_class_"))
    keys = ["fight_id","date","fighter"]
    pd.testing.assert_frame_equal(static[keys], labels[keys])
    frames = []
    for name in ("fighter","opponent"):
        lhs = f[["fight_id","date",name]].rename(columns={name:"fighter"})
        side = lhs.merge(static, how="left", on=keys, validate="one_to_one", indicator=True)
        assert side["_merge"].eq("both").all()
        pd.testing.assert_frame_equal(side[keys], lhs)
        frames.append(side)
    div = frames[0].filter(regex="^dv_class_")
    assert div.shape[1] == 13 and "dv_class_unknown" in div and div.sum(axis=1).eq(1).all()
    f["division"] = div.fillna(0).idxmax(axis=1).where(div.sum(axis=1)==1, "unknown")
    f["sparse"] = frames[0][["ufc_fights","opp_ufc_fights"]].min(axis=1) < 2

    def interactions(s, pairs):
        exposure = np.minimum(s.gr_measured_minutes.to_numpy(), s.gr_opp_measured_minutes.to_numpy())
        assert not (exposure < 0).any()
        products = np.stack([(s[x]*s[y]).to_numpy(float) for x,y in pairs], axis=-1)
        z = products * np.sqrt(exposure[:,None]/(exposure[:,None]+30))
        assert not np.isinf(z).any()
        return np.nan_to_num(z, nan=0)
    x = np.stack([np.stack([interactions(s, cfg[k]) for k in ("ko","sub")],1) for s in frames],1)
    assert x.shape == (len(f),2,2,4)
    return f, x


def logits(m, z, beta):
    delta = np.sum(z * beta, axis=-1)
    return np.log(np.maximum(m,1e-15)) + np.concatenate((delta,np.zeros_like(delta[...,:1])),axis=-1)


def fit(m, x, y, arm):
    mask = np.array([arm in ("both","ko"),arm in ("both","sub")])[:,None]
    scale = np.maximum(1e-6,np.sqrt((x*x).mean(0)))
    z = np.clip(x/scale,-4,4)*mask
    truth = np.eye(3)[y]
    def loss(w):
        beta = w.reshape(2,4)
        u = logits(m,z,beta)
        ce = np.sum(logsumexp(u,axis=1)-(u*truth).sum(1))
        grad = ((softmax(u,axis=1)-truth)[:,:2,None]*z).sum(0)
        return float(ce+50*(w@w)), grad.ravel()+100*w
    result = minimize(loss, np.zeros(8), jac=True, method="L-BFGS-B", options={"ftol":1e-13})
    assert result.success, result.message
    return scale, result.x.reshape(2,4)*mask


def score(f, y, p, q):
    summary, hit, conf = scores(y,p,q)
    chosen = q.reshape(-1,2,3)[np.arange(len(q)),(p<.5).astype(int)].argmax(1)
    for i,k in enumerate(("KO_TKO","SUB","DEC")):
        m = summary["methods"][k]
        count = int((chosen==i).sum())
        m["exact_predictions"] = count
        m["exact_precision"] = m["exact_hits"]/count if count else None
    table = f.assign(hit=hit,conf=conf)
    for col in ("year","division","scheduled_rounds","sparse"):
        summary[col] = {str(k):dict(n=len(g),exact=int(g.hit.sum())) for k,g in table.groupby(col)}
    cards = [g for _,g in table.sort_values(["conf","fight_id"],ascending=[False,True])
             .groupby(["date","event"]) if 11 <= len(g) <= 14]
    summary["top"] = {str(k):dict(picks=k*len(cards), hits=sum(int(t.hit.iloc[:k].sum()) for t in cards),
                       perfect=sum(int(t.hit.iloc[:k].all()) for t in cards), cards=len(cards))
                      for k in (2,3,4,5)}
    return summary, hit


def study(ensemble, matrix, dest):
    path = ROOT/"research/config/2027_conditional_matchup_residual_v1.json"
    cfg = read(path)
    f,x = data(ensemble,matrix,cfg)
    f["year"] = f.date.dt.year
    y = f.actual_joint_class.to_numpy(int)
    q, p = f[JOINT].to_numpy(float), f.p_a.to_numpy(float)
    sides = np.c_[p,1-p]
    m = q.reshape(-1,2,3)/sides[:,:,None]
    np.testing.assert_allclose(m.sum(2),1,atol=1e-12)
    test = f.year.isin([2025,2026]).to_numpy()
    assert test.sum()==1051
    cohort = f.loc[test].reset_index(drop=True)
    i = np.arange(len(f))
    arms, params, checks, records = {}, {}, {}, []
    for arm in cfg["arms"]:
        out = q.copy()
        params[arm] = {}
        if arm != "unchanged":
            for yr in (2025,2026):
                tr, te = (f.year<yr).to_numpy(), (f.year==yr).to_numpy()
                assert f.date[tr].max() < f.date[te].min()
                win = (i[tr], y[tr]//3)
                scale, beta = fit(m[win], x[win], y[tr]%3, arm)
                z = np.clip(x[te]/scale,-4,4)
                pred = softmax(logits(m[te], z, beta), axis=-1)*sides[te,:,None]
                rev = softmax(logits(m[te,::-1],z[:,::-1],beta),axis=-1)*sides[te,::-1,None]
                np.testing.assert_allclose(pred,rev[:,::-1],atol=1e-12)
                np.testing.assert_allclose(pred.sum(2),sides[te],atol=1e-12)
                out[te] = pred.reshape(-1,6)
                params[arm][str(yr)] = dict(train=int(tr.sum()), eval=int(te.sum()), scales=scale.tolist(),
                                             coefficients=beta.tolist())
        z = cohort[["fight_id","date","event","fighter","opponent","actual_joint_class","p_a"]].copy()
        z["arm"] = arm
        z[JOINT] = out[test]
        records.append(z)
        report,hits = score(cohort,y[test],p[test],out[test])
        arms[arm] = report
        if arm == "unchanged":
            base, ref = report, hits
            continue
        gap = report["accuracy"]-base["accuracy"]
        ci = paired_ci(cohort,hits-ref)
        flags = dict(exact_gain=gap>=.01,paired_lower=ci[0]>0,
                     logloss=report["logloss"]<=base["logloss"],brier=report["brier"]<=base["brier"],
                     winner=report["winner_hits"]>=base["winner_hits"]-.01*len(cohort),
                     winner_logloss=report["winner_logloss"]<=base["winner_logloss"]+.005,
                     sub_recall=report["methods"]["SUB"]["exact_recall"]>=base["methods"]["SUB"]["exact_recall"]-.01,
                     dc=report["dc_hits"]>=base["dc_hits"]-.01*len(cohort))
        checks[arm] = dict(gain=gap,ci=ci,checks=flags,passed=all(flags.values()))
    dest.mkdir(parents=True,exist_ok=False)
    pd.concat(records,ignore_index=True).to_csv(dest/"forecasts.csv",index=False,float_format="%.17g")
    result = dict(schema="WSHLX_MATCHUP_RESIDUAL_RESULT_V1",n=len(cohort), config_sha256=sha(path),
                  source_forecast_sha256=cfg["ensemble_sha256"], forecast_sha256=sha(dest/"forecasts.csv"),
                  arms=arms, comparisons=checks, parameters=params, production_changes=False,
                  timing_changed=False, prospective_credit=0)
    (dest/"manifest.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("MATCHUP_RESEARCH",json.dumps({k: {j:r[j] for j in ("exact_hits","winner_hits","dc_hits","logloss",
          "brier")} | {"SUB":r["methods"]["SUB"]["exact_hits"],"KO":r["methods"]["KO_TKO"]["exact_hits"]}
          for k,r in arms.items()}), json.dumps(checks))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("ensemble","matrix","dest"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    study(a.ensemble, a.matrix, a.dest)
