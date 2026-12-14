# Case-mix / difficulty sensitivity of the pooled MCQ gain and reliance (reviewer comment, 2026-12-05).
# Output: results/reader_study_pooled/casemix_sensitivity.txt
# Run from anywhere; paths resolve against the repo root.
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm, statsmodels.formula.api as smf
R=str(Path(__file__).resolve().parents[2] / 'results')
d=pd.read_csv(f'{R}/reader_study_pooled/pooled_mcq_all4_responses.csv')
d=d[d.answered==True].copy()
# gpt-5 difficulty labels
labs=[]
for sp in ['dermatology','urology','gastroenterology','ophthalmology']:
    q=pd.read_csv(f'{R}/{sp}/question_difficulty.csv',usecols=['question_id','difficulty'])
    q['question_id']=sp+':'+q.question_id.astype(str); labs.append(q)
labs=pd.concat(labs).drop_duplicates('question_id')
d=d.merge(labs,on='question_id',how='left')
print('difficulty label missing:',d.difficulty.isna().sum(), d[d.difficulty.isna()].source.value_counts().to_dict())
for c in ['initial_correct','final_correct','llm_is_correct','final_eq_llm']: d[c]=d[c].astype(bool)
d['change']=d.final_correct.astype(int)-d.initial_correct.astype(int)

# physician-derived item difficulty: other readers' unaided accuracy on the same item
g=d.groupby('question_id').initial_correct.agg(['sum','count'])
d=d.join(g,on='question_id')
d['loo_n']=d['count']-1
d['loo_acc']=(d['sum']-d.initial_correct.astype(int))/d.loo_n.replace(0,np.nan)
def loo_bin(x):
    if np.isnan(x): return np.nan
    return 'hard (<50%)' if x<0.5 else ('medium (50-<100%)' if x<1 else 'easy (100%)')
d['phys_diff']=d.loo_acc.map(loo_bin)
print('items per reader count:',d.groupby('question_id').size().describe().round(2).to_dict())

pids=d.pid.unique(); rng=np.random.default_rng(12345); NB=4000
draws=[rng.choice(pids,len(pids)) for _ in range(NB)]
idx={p:np.where(d.pid.values==p)[0] for p in pids}
def met(s):
    ini=s.initial_correct.values; fin=s.final_correct.values; llm=s.llm_is_correct.values; ad=s.final_eq_llm.values
    a=(~ini)&llm; b=ini&(~llm)
    return dict(n=len(s),items=s.question_id.nunique(),unaided=ini.mean()*100,assisted=fin.mean()*100,
        gain=(fin.mean()-ini.mean())*100,llm=llm.mean()*100,
        rair=f'{ad[a].sum()}/{a.sum()}', rsr=f'{fin[b].sum()}/{b.sum()}')
def boot_gain(mask):
    out=[]
    for dr in draws:
        rows=np.concatenate([idx[p] for p in dr]); m=mask[rows]
        if m.sum()==0: continue
        out.append((d.final_correct.values[rows][m].mean()-d.initial_correct.values[rows][m].mean())*100)
    return np.percentile(out,[2.5,97.5])
def table(col,order,sub=None,label=''):
    rows=[]
    base=np.ones(len(d),bool) if sub is None else sub
    for lv in order:
        m=base&(d[col].values==lv)
        if m.sum()==0: continue
        r=met(d[m]); lo,hi=boot_gain(m); r['gain_ci']=f'{lo:.1f} to {hi:.1f}'; r['level']=lv; rows.append(r)
    t=pd.DataFrame(rows).set_index('level')
    print(f'\n=== {label or col} ==='); print(t.round(1).to_string())
    return t
tp=table('disease_prevalence',['common','moderate','rare'],label='Disease prevalence (pooled)')
td=table('difficulty',['easy','medium','hard'],label='gpt-5 difficulty label (pooled)')
tf=table('phys_diff',['easy (100%)','medium (50-<100%)','hard (<50%)'],label='Physician-derived difficulty: other readers unaided accuracy')
ts=table('source',['MedQA','Case report'],label='Item source')
for sp in ['Dermatology','Urology','Gastroenterology','Ophthalmology']:
    table('disease_prevalence',['common','moderate','rare'],sub=(d.specialty.values==sp),label=f'{sp} by prevalence')

# Interaction tests: GEE on long format (correct ~ phase*stratum), reader clusters
long=pd.concat([d.assign(phase=0,correct=d.initial_correct.astype(int)),d.assign(phase=1,correct=d.final_correct.astype(int))])
for col,ref in [('disease_prevalence','common'),('difficulty','easy')]:
    L=long.dropna(subset=[col])
    m=smf.gee(f"correct ~ phase*C({col}, Treatment('{ref}')) + C(specialty)",groups='pid',data=L,family=sm.families.Binomial()).fit()
    terms=[t for t in m.params.index if 'phase:' in t]
    print(f'\nGEE interaction ({col}): ', {t.split('[T.')[-1].rstrip(']'):(round(np.exp(m.params[t]),2),round(m.pvalues[t],3)) for t in terms})
    # joint Wald test
    R_=np.zeros((len(terms),len(m.params)))
    for i,t in enumerate(terms): R_[i,list(m.params.index).index(t)]=1
    print('  joint Wald:', m.wald_test(R_,scalar=True))
# change score linear GEE (absolute pp), prevalence ordinal trend
dd=d.copy(); dd['prev_ord']=dd.disease_prevalence.map({'common':0,'moderate':1,'rare':2})
m=smf.gee('change ~ prev_ord + C(specialty)',groups='pid',data=dd).fit()
print('\nLinear trend in gain per prevalence step (pp):',round(m.params['prev_ord']*100,1),'P=',round(m.pvalues['prev_ord'],3))
dd['diff_ord']=dd.difficulty.map({'easy':0,'medium':1,'hard':2})
m=smf.gee('change ~ diff_ord + C(specialty)',groups='pid',data=dd.dropna(subset=['diff_ord'])).fit()
print('Linear trend in gain per difficulty step (pp):',round(m.params['diff_ord']*100,1),'P=',round(m.pvalues['diff_ord'],3))

# Case-mix standardisation of the gain
def std_gain(weights,col):
    vals=[]; levels=list(weights)
    w=np.array([weights[l] for l in levels]); w=w/w.sum()
    def g(rows):
        s=d.iloc[rows]; out=0
        for l,wi in zip(levels,w):
            ss=s[s[col]==l]; out+=wi*(ss.final_correct.mean()-ss.initial_correct.mean())
        return out*100
    pt=g(np.arange(len(d)))
    bs=[g(np.concatenate([idx[p] for p in dr])) for dr in draws[:2000]]
    return pt,np.percentile(bs,[2.5,97.5])
obs=d.disease_prevalence.value_counts(normalize=True).round(3).to_dict()
print('\nObserved prevalence mix:',obs)
for name,w in [('observed',obs),('practice-like 60/30/10',{'common':.6,'moderate':.3,'rare':.1}),('common only',{'common':1}),('rare only',{'rare':1})]:
    pt,(lo,hi)=std_gain(w,'disease_prevalence'); print(f'  gain standardised to {name:<24}: {pt:5.1f} pp (95% CI {lo:.1f} to {hi:.1f})')
obs2=d.difficulty.value_counts(normalize=True).round(3).to_dict(); print('Observed difficulty mix:',obs2)
for name,w in [('easy only',{'easy':1}),('80/20 easy/medium',{'easy':.8,'medium':.2})]:
    pt,(lo,hi)=std_gain(w,'difficulty'); print(f'  gain standardised to {name:<24}: {pt:5.1f} pp (95% CI {lo:.1f} to {hi:.1f})')
print('\nOverall:',met(d))
pd.crosstab(d.specialty,d.difficulty,margins=True).pipe(print)

print('\n--- reliance trend by prevalence (GEE logistic, reader clusters; unadjusted and specialty-adjusted) ---')
dd=d.copy(); dd['prev_ord']=dd.disease_prevalence.map({'common':0,'moderate':1,'rare':2})
A=dd[(~dd.initial_correct)&dd.llm_is_correct].dropna(subset=['prev_ord']).copy(); A['y']=A.final_eq_llm.astype(int)
B=dd[(dd.initial_correct)&(~dd.llm_is_correct)].dropna(subset=['prev_ord']).copy(); B['y']=B.final_correct.astype(int)
for nm,S in [('RAIR',A),('RSR',B)]:
    for f in ['y ~ prev_ord','y ~ prev_ord + C(specialty)']:
        m=smf.gee(f,groups='pid',data=S,family=sm.families.Binomial()).fit()
        print(nm,f,'| OR per step',round(np.exp(m.params['prev_ord']),2),'P=',round(m.pvalues['prev_ord'],3),'n=',len(S))
# rare vs not rare RSR
for nm,S in [('RAIR',A),('RSR',B)]:
    r=S.disease_prevalence=='rare'
    print(nm,'rare',f"{S.y[r].sum()}/{r.sum()}",'not rare',f"{S.y[~r].sum()}/{(~r).sum()}")
