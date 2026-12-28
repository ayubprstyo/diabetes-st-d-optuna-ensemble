import numpy as np, pandas as pd, json
from scipy import stats
from statsmodels.stats.multitest import multipletests
P=pd.read_csv('results/paired_tests.csv'); C=pd.read_csv('results/cv5_tests.csv')
cv=C[(C.metric=='f1')&C.A.isin(['D','E'])&C.B.isin(['D','E','F'])].copy()
tq=stats.t.ppf(.975,4)
cv['se']=cv['diff']/cv['t']; cv['lo']=cv['diff']-tq*cv.se; cv['hi']=cv['diff']+tq*cv.se
cv['p_holm']=multipletests(cv.p,method='holm')[1]
print(cv[['model','A','B','diff','lo','hi','p','p_holm']].round(4).to_string())
fa=C[(C.metric=='f1')&(C.B=='A')].copy(); fa['p_holm']=multipletests(fa.p,method='holm')[1]; print(fa[['model','A','B','diff','p','p_holm']].to_string())
print(P[['model','A','B','dF1','dF1_lo','dF1_hi','p_boot','p_boot_holm','only_A_correct','only_B_correct','mcnemar_chi2','p_mcnemar','p_mcnemar_holm']].round(4).to_string())
Z=np.load('results/probs.npz'); y=Z['y']; out=[]
for _,r in P.iterrows():
    pa=Z[f"{r.model}_{r.A}"]>=.5; pb=Z[f"{r.model}_{r.B}"]>=.5; ca=pa==y; cb=pb==y
    d=dict(model=r.model,A=r.A,B=r.B,Aonly_pos=int((ca&~cb&(y==1)).sum()),Aonly_neg=int((ca&~cb&(y==0)).sum()),Bonly_pos=int((~ca&cb&(y==1)).sum()),Bonly_neg=int((~ca&cb&(y==0)).sum()),predpos_A=int(pa.sum()),predpos_B=int(pb.sum()))
    out.append(d); print(d)
cv.to_csv('results/cv_f1_tests_holm.csv',index=False); pd.DataFrame(out).to_csv('results/mcnemar_split.csv',index=False)
