"""핵심 현황 매크로 결론의 과거 재현(docs/AI_PROFITABILITY.md 2026-12-28). 매월 말, 그때까지 나온 자료로 방향 근거를 다시 세고 이후 6개월 정책금리와 비교한다."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from src.data import PARQUET as P
from scoring import fed_summary as F, policy_cycle as PC
fr=lambda s:pd.read_parquet(P/f"fred_{s}.parquet")["value"].dropna().sort_index()
V={s:pd.read_parquet(P/f"fredv_{s}.parquet").sort_values("available_at") for s in("PCEPILFE","PPIFES","UNRATE","NROU","PCETRIM12M159SFRBDAL","DRTSCILM","FEDTARMD","FEDTARMDLR")}
def asof(s,t,first_ok=False):
    d=V[s]; x=d[d.available_at<=t]
    if first_ok and x.empty: x=d[d.available_at==d.available_at.min()]
    x=x.drop_duplicates("date",keep="last").set_index("date").value.sort_index()
    return x
rate=PC.policy_rate(); two=fr("DGS2"); baa=fr("BAA10Y"); cl=fr("IC4WSA"); fsi=fr("STLFSI4"); sahm=fr("SAHMREALTIME")
rows=[]
for t in pd.date_range("2000-08-31","2026-12-24",freq="ME").append(pd.DatetimeIndex(["2026-12-24"])):
    now=float(rate.loc[:t].iloc[-1]); votes=[]
    if t>=pd.Timestamp("2016-01-01"):
        x=asof("FEDTARMD",t).dropna(); u={d.year:v+.125 for d,v in x.items() if d.year>=t.year}
        if u:
            ys=sorted(u); py=max(ys,key=lambda y:u[y]); cy=next((y for y in ys if y>py and u[y]<u[py]-1e-9),None)
            votes.append(F.dir_dots(now,u[py],u[cy] if cy else (u[ys[1]] if len(ys)>1 else None)))
    gap=float(two.loc[:t].iloc[-1]-now); votes.append(F.dir_market(gap))
    p=asof("PCEPILFE",t).asfreq("MS"); pi=(p.iloc[-1]/p.iloc[-13]-1)*100
    un=asof("UNRATE",t); ns=asof("NROU",t,True); us=float(ns.loc[:un.index[-1]].iloc[-1]); ug=float(un.iloc[-1])-us
    lr=asof("FEDTARMDLR",t); rs=[1.0]+([float(lr.iloc[-1])-2] if len(lr) else [])
    g=lambda q:[r+q+.5*(q-2)-w*ug-(now-.125) for r in rs for w in(1,2)]
    tr=asof("PCETRIM12M159SFRBDAL",t); core=g(pi); trim=g(float(tr.iloc[-1])) if len(tr) else core
    votes.append(F.dir_taylor(core,trim))
    m=(p.pct_change(fill_method=None)*100).dropna().tail(3); pp=asof("PPIFES",t); pp=(pp.pct_change()*100).dropna()
    b=baa.loc[:t]; bw=float(b.iloc[-1]-b.tail(252).min())*100
    sm=sahm.loc[:t-pd.Timedelta(days=35)]
    fed=[dict(side="인하",met=bool((m<.2).all())),dict(side="인하",met=bool(len(sm) and sm.iloc[-1]>=.5)),dict(side="인하",met=bw>=150),
      dict(side="인상·동결",met=int((m>=.3).sum())>=2),dict(side="인상·동결",met=bool(len(pp) and pp.iloc[-1]>=.3)),dict(side="인상·동결",met=gap>0),dict(side="인상·동결",met=bool(cl.loc[:t-pd.Timedelta(days=5)].iloc[-1]<250000))]
    votes.append(F.dir_conditions(fed)[0])
    sl=asof("DRTSCILM",t,True); sl=sl.loc[:t-pd.Timedelta(days=40)]; f=fsi.loc[:t-pd.Timedelta(days=6)]
    votes.append("인하 압박" if bw>=150 or (len(sl) and sl.iloc[-1]>=20) or f.iloc[-1]>1 else "인하 압박 없음")
    inc=sum(v in(F.INC,F.HOLD) for v in votes); cut=sum(v in(F.CUT,"인하 압박") for v in votes)
    fu=rate.loc[t:t+pd.DateOffset(months=6)]-now; mv=fu[fu.abs()>=.2]
    out=None if t+pd.DateOffset(months=6)>rate.index[-1] else ("변화 없음" if mv.empty else("인상" if mv.iloc[0]>0 else "인하"))
    last=PC.current(rate.loc[:t],today=t)
    rows.append(dict(t=t,inc=inc,cut=cut,side="긴축 쪽" if inc>cut else("인하 쪽" if cut>inc else "중립"),phase=last["phase"],out=out,votes="|".join(votes)))
r=pd.DataFrame(rows); k=r.dropna(subset=["out"])
def tab(d,by): 
    x=pd.crosstab(d[by],d.out,normalize="index").mul(100).round(0); x["n"]=d.groupby(by).size(); 
    x["덩어리"]=[int(((d[by]==v)&(d[by].shift()!=v)).sum()) for v in x.index]; return x.to_string()
print("전체",k.out.value_counts(normalize=True).mul(100).round(0).to_dict(),len(k)); print(tab(k,"side"))
for a,z in(("2000","2009"),("2010","2019"),("2020","2026")): d=k[(k.t>=a)&(k.t<=z+"-12-31")]; print(a,z,d.out.value_counts(normalize=True).mul(100).round(0).to_dict()); print(tab(d,"side"))
k=k.assign(cur=np.where((k.inc>=3)&(k.cut==0),"지금과 같음(긴축3+,인하0)","그 외")); print(tab(k,"cur"))
k["phase_side"]=k.phase+" / "+k.side; print(tab(k,"phase_side"))
print("완화 국면인데 인하근거 0:",int(((r.phase.str.contains("완화"))&(r.cut==0)).sum()),"개월 / 인하근거 0인데 6개월 안 인하:",int(((k.cut==0)&(k.out=="인하")).sum()),"of",int((k.cut==0).sum()))
print(r.tail(3).to_string())
for d in("2001-01-31","2007-08-31","2015-11-30","2018-12-31","2019-06-30","2020-02-29","2021-12-31","2024-08-31","2026-08-31"):
    x=r[r.t==d]; print(d,x[["inc","cut","side","phase","out","votes"]].values.tolist())
