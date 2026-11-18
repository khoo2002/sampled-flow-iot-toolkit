import pandas as pd, numpy as np
d=pd.read_csv('results/final/theory/coverage_oos.csv'); d=d[(d.device!='ALL')&d['T'].isin([1,2,5,10,30,60])]
for c in ['pred_A_oos','pred_A_sampled']:
    d['e']=(d[c]-d.measured_packet).abs()
    print(c, d.groupby('N').e.mean().round(3).to_dict(), 'median', round(d.e.median(),3))
d['e']=(d.pred_A_sampled-d.measured_packet)
print(d.groupby('N').e.mean().round(3).to_dict(), 'signed')
print(d[d.N==100].groupby('device').e.mean().round(2).to_dict())
