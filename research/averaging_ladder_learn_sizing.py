import sys; sys.path.insert(0,'research')
import pandas as pd, numpy as np, averaging_ladder_learn as M
p=M.prices()
rows=[];monthly={}
for base,above in (('4lv+earn',False),('4lv+earn+200d',True)):
    h=pd.read_csv(f"results/averaging_ladder_learn_history_{'200d' if above else 'all'}.csv",parse_dates=['entry','exit'])
    for y in (2022,2025,2026):
        past=h[h.exit<f'{y}-01-01']; q20,q80=np.quantile(past.atrp,[0.2,0.8])
        M.ATR_SIZE=lambda a,q20=q20,q80=q80: 0.5 if a<q20 else (2.0 if a>q80 else 1.0)
        lr=M.Learner(h,'ridge'); lr.sizing=True
        for name,learner in (('no learner',None),('size by ATR (no learning)','atr'),('learned sizing',lr)):
            r,m=M.run_year(p,h,y,learner,above)
            rows.append(dict(base=base,version=name,year=y,**r)); monthly[(base,name,y)]=m
r=pd.DataFrame(rows); r.to_csv('results/averaging_ladder_learn_sizing.csv',index=False)
pd.set_option('display.width',220)
print(r.round(2).to_string(index=False))
print(r.groupby(['base','version'],sort=False).agg(sum_ret=('ret','sum'),worst_dd=('dd','min'),worst_trade=('worst_trade','min')).round(2).to_string())
pd.to_pickle(monthly,'results/averaging_ladder_learn_sizing_monthly.pkl')
