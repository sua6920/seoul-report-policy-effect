"""탐색 단계(주제 변경 전): 9개 분야 Δ12 log 간 선후행(lead-lag) 검정. 논문 IV절 인용용.
실행: python src/explore_leadlag.py > results/eda/leadlag.txt
"""
from pathlib import Path
import csv,io,itertools,warnings
import numpy as np
warnings.filterwarnings("ignore")
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.stattools import adfuller, grangercausalitytests
from statsmodels.stats.multitest import multipletests
r=list(csv.reader(io.StringIO(open(Path(__file__).resolve().parents[1]/"data/raw/OA-12051_sector_monthly.csv",encoding="utf-8-sig").read())))
h=r[0]; rows=sorted([(int(x[0]),int(x[1]),[int(v) for v in x[2:14]]) for x in r[1:]])
keep=['교통','도로','청소','주택건축','치수방재','가로정비','보건','공원녹지','환경']
idx=[h.index(s)-2 for s in keep]
ym=[(y,m) for y,m,_ in rows]
X=np.log1p(np.array([[v[i] for i in idx] for _,_,v in rows],float))
def window(a,b):
    s=ym.index(a); e=ym.index(b)+1; return X[s-12:e]  # include 12 for seasonal diff
for name,(a,b) in {"2016-01~2024-12":((2016,1),(2024,12)),"2019-01~2024-12":((2019,1),(2024,12))}.items():
  for mode in ["count","share"]:
    W=window(a,b)
    if mode=="share":
        W=W-np.log(np.exp(W).sum(1,keepdims=True))
    Z=W[12:]-W[:-12]           # seasonal diff Δ12
    n=len(Z)
    adf=[adfuller(Z[:,j],autolag='AIC')[1] for j in range(9)]
    res=[]
    for i,j in itertools.permutations(range(9),2):
        x=Z[:,i]; y=Z[:,j]
        # prewhiten with AR fitted to x
        p=max(1,min(6,AutoReg(x,lags=6).fit().aic and int(np.argmin([AutoReg(x,lags=k).fit().aic for k in range(1,7)])+1)))
        fx=AutoReg(x,lags=p).fit(); phi=fx.params[1:]
        def filt(s): return np.array([s[t]-np.dot(phi,s[t-p:t][::-1]) for t in range(p,len(s))])-fx.params[0]
        ex=filt(x); ey=filt(y); ex=(ex-ex.mean())/ex.std(); ey=(ey-ey.mean())/ey.std(); m=len(ex)
        ccf={k:np.mean(ex[:-k]*ey[k:]) for k in range(1,7)}
        kbest=max(ccf,key=lambda k:abs(ccf[k]))
        # granger: y ~ own lags + x lags (lag order 1..3), take min p over lag orders? use fixed lag 1 and lag at kbest
        g=grangercausalitytests(np.column_stack([y,x]),maxlag=3)
        pg={L:g[L][0]['ssr_ftest'][1] for L in (1,2,3)}
        res.append((keep[i],keep[j],kbest,ccf[kbest],ccf[1],pg[1],min(pg.values()),m))
    P1=np.array([q[5] for q in res]); rej1,adj1,_,_=multipletests(P1,method='fdr_bh',alpha=0.05)
    Pm=np.array([q[6] for q in res])*3; Pm=np.minimum(Pm,1); rejm,adjm,_,_=multipletests(Pm,method='fdr_bh',alpha=0.05)
    print(f"\n=== {name} | {mode} | n(Δ12)={n} | ADF p max={max(adf):.3f} | 95% CCF band ±{1.96/np.sqrt(res[0][7]):.3f}")
    print("raw Granger lag1 p<0.05:",int((P1<0.05).sum()),"/72 | BH q<0.05 lag1:",int(rej1.sum()),"| BH q<0.05 lag1-3(Bonf-within):",int(rejm.sum()))
    order=np.argsort(adj1)
    for k in order[:8]:
        q=res[k]; print(f"  {q[0]}→{q[1]} ccf(l1)={q[4]:+.2f} best lag={q[2]} ({q[3]:+.2f}) granger1 p={q[5]:.4f} q={adj1[k]:.3f}")
    # hypotheses from image
    for a_,b_ in [('치수방재','도로'),('도로','교통'),('치수방재','교통'),('교통','청소'),('교통','환경'),('청소','환경'),('환경','청소')]:
        k=[t for t,q in enumerate(res) if q[0]==a_ and q[1]==b_][0]; q=res[k]
        print(f"  [H] {a_}→{b_}: ccf l1={q[4]:+.2f}, best lag {q[2]} ({q[3]:+.2f}), granger l1 p={q[5]:.3f} q={adj1[k]:.3f}")
