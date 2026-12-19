"""Research-only strict date-group feature reconstruction. No production import changes.
Source: historical_data.py at audited December 15 checkpoint; updates deferred until next date.
Prior-date state still uses archived ordering within that date; exact sequence not verified.
"""
from collections import defaultdict
import pandas as pd
from wshlx_ufc.historical_data import (normalize_events,normalize_fighters,aggregate_fight_stats,col,txt,bout,outcome,State,physical,rounds,method,perspective,duration)

def build_strict_day_perspective_rows(events,results,stats,fighters):
    E=normalize_events(events).set_index("event");P=normalize_fighters(fighters).set_index("fighter").to_dict("index");FS=aggregate_fight_stats(stats)
    ec,bc,oc=col(results,"EVENT"),col(results,"BOUT"),col(results,"OUTCOME")
    if None in (ec,bc,oc):raise ValueError("results CSV needs EVENT BOUT OUTCOME")
    wc,mc,rc,tc,tfc=col(results,"WEIGHTCLASS"),col(results,"METHOD"),col(results,"ROUND"),col(results,"TIME"),col(results,"TIME_FORMAT","TIME FORMAT");F=[]
    for i,x in results.iterrows():
        ev,b=txt(x[ec]),txt(x[bc]);p,q=bout(b),outcome(x[oc])
        if p is None or q is None or ev not in E.index:continue
        d=pd.to_datetime(E.at[ev,"date"],errors="coerce")
        if pd.isna(d):continue
        F.append({"i":i,"event":ev,"bout":b,"date":d,"a":p[0],"b":p[1],"oa":q[0],"ob":q[1],"wc":txt(x[wc]) if wc else "","method":txt(x[mc]) if mc else "","round":x[rc] if rc else 1,"time":x[tc] if tc else "0:00","tf":txt(x[tfc]) if tfc else ""})
    states=defaultdict(State);pairs=defaultdict(list);rows=[];pending=[];previous_day=None
    for x in sorted(F,key=lambda z:(z["date"],z["i"])):
        d,a,b=x["date"],x["a"],x["b"]
        if previous_day is not None and d!=previous_day:
            for fn,sa0,sb0,oa,ob,AS0,BS0,pk0,meeting in pending:
                fn(sa0,oa,AS0,BS0);fn(sb0,ob,BS0,AS0);pairs[pk0].append(meeting)
            pending=[]
        previous_day=d
        sa,sb=states[a],states[b];A={**physical(P.get(a),d),**sa.snap(d)};B={**physical(P.get(b),d),**sb.snap(d)};pk=tuple(sorted((a,b)));hist=pairs[pk];prev=hist[-1] if hist else None
        pa="win" if prev==a else "loss" if prev==b else "none" if prev is None else "draw_or_nc";pb="loss" if pa=="win" else "win" if pa=="loss" else pa
        R=rounds(x["tf"],x["wc"]);title=int("title" in x["wc"].lower());fid=f"{d.date()}::{x['event']}::{a}::{b}";base={"fight_id":fid,"date":d,"event":x["event"],"weight_class":x["wc"],"scheduled_rounds":R,"title_fight":title,"rematch_number":len(hist),"fight_method":method(x["method"])};dec={x["oa"],x["ob"]}=={"W","L"}
        if dec:
            aw=int(x["oa"]=="W");rows += [perspective(base,a,b,A,B,aw,pa),perspective(base,b,a,B,A,1-aw,pb)]
        dur=duration(x["round"],x["time"]);AS=FS.get((x["event"],x["bout"],a),{});BS=FS.get((x["event"],x["bout"],b),{});mg=method(x["method"])
        def upd(s,res,own,opp,d=d,R=R,title=title,dur=dur,mg=mg):
            s.fights+=1;s.last_date=d;s.five+=int(R>=5);s.title+=title;t=s.t
            if own or opp:
                s.stat_fights+=1;t["minutes"]+=dur
            for k in ("sig_landed","sig_attempted","td_landed","td_attempted","kd","sub_att","ctrl_sec"):t[k]+=own.get(k,0.)
            t["sig_absorbed"]+=opp.get("sig_landed",0.);t["sig_faced"]+=opp.get("sig_attempted",0.);t["td_absorbed"]+=opp.get("td_landed",0.);t["td_faced"]+=opp.get("td_attempted",0.)
            if res=="W":
                s.wins+=1;s.recent.append(1);s.streak=s.streak+1 if s.streak>0 else 1;s.finish_wins+=mg in {"KO_TKO","SUB"};s.ko_wins+=mg=="KO_TKO";s.sub_wins+=mg=="SUB";s.dec_wins+=mg=="DEC"
            elif res=="L":
                s.losses+=1;s.recent.append(0);s.streak=s.streak-1 if s.streak<0 else -1;s.ko_losses+=mg=="KO_TKO";s.sub_losses+=mg=="SUB";s.dec_losses+=mg=="DEC"
            elif res in {"D","NC"}:
                if res=="D":s.draws+=1
                s.streak=0
            s.recent=s.recent[-10:]
        pending.append((upd,sa,sb,x["oa"],x["ob"],AS,BS,pk,a if dec and x["oa"]=="W" else b if dec else "draw_or_nc"))
    return pd.DataFrame(rows).sort_values(["date","fight_id","fighter"],kind="stable").reset_index(drop=True) if rows else pd.DataFrame()

