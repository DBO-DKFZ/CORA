"""Cohen kappa + Gwet AC1: LLM citation judge vs physicians, and physician vs physician (R3.10).
    python scripts/reader_study/llm_citation_judge_agreement.py"""
import sys, itertools, numpy as np, pandas as pd
sys.path.insert(0, "scripts/reader_study")
import llm_citation_judge_analysis as A
D=A.D; model="claude-opus-5-5_examples"
llm = pd.read_csv(f"{D}/ratings_{model}.csv", dtype={"question_id": str})
llm = llm[llm.llm_rating.isin(["Supports","Does not support"])].copy()
llm["llm_sup"]=llm.llm_rating.eq("Supports"); llm["question_id"]=llm.specialty+":"+llm.question_id
src=[]
for sp,path in A.RATINGS.items():
    s=pd.read_csv(path,dtype={"question_id":str}); s["specialty"]=sp
    s["pid"]=sp+":"+s.pid.astype(str); s["question_id"]=sp+":"+s.question_id; src.append(s)
src=pd.concat(src,ignore_index=True); src["phys_sup"]=src.supports_llm.astype(bool)
src=src.merge(llm[["question_id","document_id","llm_sup"]],on=["question_id","document_id"],how="left")
src=src[src.llm_sup.notna()].copy(); src["llm_sup"]=src.llm_sup.astype(bool)

def stats(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    po=(a==b).mean()
    pe_k=a.mean()*b.mean()+(1-a.mean())*(1-b.mean())
    q=(a.mean()+b.mean())/2; pe_g=2*q*(1-q)
    return po,(po-pe_k)/(1-pe_k),(po-pe_g)/(1-pe_g)

def pairs(m):
    a,b=[],[]
    for _,g in m.groupby(["question_id","document_id"]):
        v=g.phys_sup.to_numpy()
        for i,j in itertools.permutations(range(len(v)),2): a.append(v[i]); b.append(v[j])
    return a,b

def f(sub):
    m=sub[sub.groupby(["question_id","document_id"]).phys_sup.transform("size")>=2]
    l=stats(m.llm_sup,m.phys_sup); p=stats(*pairs(m))
    return np.array([*l,*p,l[1]-p[1],l[2]-p[2]])

def fleiss_ac1(n,k):
    n,k=np.asarray(n,float),np.asarray(k,float); C=np.c_[n-k,k]
    pa=((C*(C-1)).sum(1)/(n*(n-1))).mean(); pi=(C/n[:,None]).mean(0)
    return (pa-(pi**2).sum())/(1-(pi**2).sum()), (pa-(pi*(1-pi)).sum())/(1-(pi*(1-pi)).sum())

for name,sub in [("All",src)]+list(src.groupby("specialty")):
    sub=sub.reset_index(drop=True); est=f(sub); lo,hi=A.boot(sub,"question_id",f)
    m=sub[sub.groupby(["question_id","document_id"]).phys_sup.transform("size")>=2]
    print(f"{name}: {m.groupby(['question_id','document_id']).ngroups} citations, {m.question_id.nunique()} questions, {len(m)} physician ratings")
    for lab,ix in [("LLM-phys",0),("phys-phys",3)]:
        print(f"  {lab:9} agree {est[ix]:.2f}  kappa {est[ix+1]:.2f} ({lo[ix+1]:.2f}-{hi[ix+1]:.2f})  AC1 {est[ix+2]:.2f} ({lo[ix+2]:.2f}-{hi[ix+2]:.2f})")
    print(f"  diff kappa {est[6]:+.2f} ({lo[6]:+.2f} to {hi[6]:+.2f})  diff AC1 {est[7]:+.2f} ({lo[7]:+.2f} to {hi[7]:+.2f})")

# per-physician
rows=[]
for pid,g in src.groupby("pid"):
    shared=src[src.set_index(["question_id","document_id"]).index.isin(g.set_index(["question_id","document_id"]).index)&(src.pid!=pid)]
    oth=g.merge(shared[["question_id","document_id","phys_sup"]].rename(columns={"phys_sup":"o"}),on=["question_id","document_id"])
    gl=g[g.set_index(["question_id","document_id"]).index.isin(oth.set_index(["question_id","document_id"]).index)]
    if len(gl)<10: continue
    rows.append((pid,len(gl),*stats(gl.llm_sup,gl.phys_sup),*stats(oth.phys_sup,oth.o)))
r=pd.DataFrame(rows,columns=["pid","n","po_l","k_l","g_l","po_p","k_p","g_p"])
print(f"\nPer physician (>=10 shared citations), n={len(r)}")
for c in ["k_l","k_p","g_l","g_p"]:
    print(f"  {c}: median {r[c].median():.2f} (IQR {r[c].quantile(.25):.2f}-{r[c].quantile(.75):.2f})")
print(f"  LLM kappa > peer kappa for {(r.k_l>r.k_p).sum()}/{len(r)}; AC1 {(r.g_l>r.g_p).sum()}/{len(r)}")

# ED Fig 4a set multi-rater
resp=pd.read_csv(A.MCQ_CSV); nr=resp.groupby("question_id").size(); q3=set(nr[nr>=3].index)
s3=src[src.question_id.isin(q3)&src.pid.isin(resp.pid)].merge(resp[["pid","question_id"]],on=["pid","question_id"])
c3=s3.groupby(["question_id","document_id"]).agg(n=("phys_sup","size"),k=("phys_sup","sum"),llm=("llm_sup","first")).reset_index()
print(f"\nED4a set {len(c3)} citations: physicians Fleiss/AC1 {fleiss_ac1(c3.n,c3.k)}; +LLM {fleiss_ac1(c3.n+1,c3.k+c3.llm)}")
