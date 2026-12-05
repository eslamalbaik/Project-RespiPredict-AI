"""Figures for Chapter 6 (Results). Usage: python make_figures_ch6.py <results_dir> <out_dir>
results_dir holds models/predictions.csv, models_tuned/predictions.csv, metrics.csv,
models/metrics.csv and interval_predictions.csv from experiments/positivity_rate/results."""
import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
R, OUT = sys.argv[1].rstrip('/')+'/', sys.argv[2].rstrip('/')+'/'

# ---- Figure 6.1: MAE skill vs persistence, fixed settings
M = pd.read_csv(R+'models/metrics.csv')
E = pd.read_csv(R+'metrics.csv')
extra = E[((E.model=='ARIMA')|((E.model=='HistGBM')&(E.features=='F2_+composition_tests'))|(E.model=='LSTM'))&(~E.train_excl_covid)]
extra = extra.assign(model=extra.model.replace({'HistGBM':'HistGBM','ARIMA':'ARIMA'}))
S = pd.concat([M[['h','model','skill_MAE_vs_persistence']], extra[['h','model','skill_MAE_vs_persistence']]])
S = S[S.model!='Persistence']
order = ['Ensemble','Ridge','ElasticNet','SARIMAX','ARIMA','RandomForest','LightGBM','HistGBM','LSTM']
labels = {'RandomForest':'Random Forest'}
fig, axes = plt.subplots(1,3,figsize=(11,3.6),sharey=True)
for ax,h in zip(axes,[1,2,4]):
    v = S[S.h==h].set_index('model').loc[order,'skill_MAE_vs_persistence']*100
    y = np.arange(len(order))[::-1]
    ax.barh(y, v.values, color=['#333' if x>0 else '#aaa' for x in v.values], height=0.65)
    ax.axvline(0,color='black',lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([labels.get(m,m) for m in order])
    ax.set_title(f'({"abc"[[1,2,4].index(h)]}) h = {h} week{"s" if h>1 else ""}',loc='left',fontsize=10)
    ax.set_xlabel('MAE skill vs persistence (%)')
    ax.set_xlim(-42, 13)
    for yi,xv in zip(y,v.values):
        ax.text(xv+(0.6 if xv>=0 else -0.6), yi, f'{xv:+.1f}', va='center', ha='left' if xv>=0 else 'right', fontsize=8)
fig.tight_layout(); fig.savefig(OUT+'fig6_1.png',dpi=200,bbox_inches='tight'); plt.close(fig)

# ---- Figure 6.2: forecasts of the selected models
F = pd.read_csv(R+'models/predictions.csv', parse_dates=['target_date'])
T = pd.read_csv(R+'models_tuned/predictions.csv', parse_dates=['target_date'])
picks = [(1,'RandomForest',T,'Random Forest (tuned)'),(2,'Ensemble',F,'Ensemble'),(4,'Ridge',F,'Ridge')]
fig, axes = plt.subplots(3,1,figsize=(11,8.2),sharex=True)
for ax,(h,m,src,lab),k in zip(axes,picks,'abc'):
    a = src[(src.h==h)&(src.model=='Persistence')].sort_values('target_date')
    s = src[(src.h==h)&(src.model==m)].sort_values('target_date')
    ax.plot(a.target_date,100*a.actual,color='black',lw=1.5,label='Observed')
    ax.plot(s.target_date,100*s.pred,color='#1f4e79',lw=1.3,label=lab)
    ax.plot(a.target_date,100*a.pred,color='#888',lw=1,ls='--',label='Persistence')
    ax.set_title(f'({k}) {h}-week-ahead forecast',loc='left',fontsize=10)
    ax.set_ylabel('Positivity rate (%)'); ax.legend(frameon=False,loc='upper left',fontsize=8.5)
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
fig.tight_layout(); fig.savefig(OUT+'fig6_2.png',dpi=200,bbox_inches='tight'); plt.close(fig)

# ---- Figure 6.3: conformal intervals (Ridge F2, level-scaled)
I = pd.read_csv(R+'interval_predictions.csv', parse_dates=['target_date'])
I = I[I.method=='level-scaled']
fig, axes = plt.subplots(2,1,figsize=(11,6),sharex=True)
for ax,h,k in zip(axes,[1,4],'ab'):
    for nom,c in ((0.95,'#d9d9d9'),(0.8,'#a6a6a6')):
        s = I[(I.h==h)&(I.nominal==nom)].sort_values('target_date')
        ax.fill_between(s.target_date,100*s.lo,100*s.hi,color=c,lw=0,label=f'{int(nom*100)}% interval')
    ax.plot(s.target_date,100*s.pred,color='#1f4e79',lw=1.2,label='Ridge (F2) forecast')
    ax.plot(s.target_date,100*s.actual,color='black',lw=1.4,label='Observed')
    ax.set_title(f'({k}) {h}-week-ahead forecast with 80% and 95% intervals',loc='left',fontsize=10)
    ax.set_ylabel('Positivity rate (%)'); ax.legend(frameon=False,loc='upper left',fontsize=8.5)
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
fig.tight_layout(); fig.savefig(OUT+'fig6_3.png',dpi=200,bbox_inches='tight'); plt.close(fig)
print('ok')
