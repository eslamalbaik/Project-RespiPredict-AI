import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10})
OUT='Docs/figures/'
R=''

def flow(boxes, fname, w=11, h=2.6, title_size=10.5):
    n=len(boxes); fig,ax=plt.subplots(figsize=(w,h)); ax.axis('off'); ax.set_xlim(-0.01,1.01); ax.set_ylim(0,1)
    bw=1.0/n*0.84; gap=(1-bw*n)/(n-1)
    for i,(t,items) in enumerate(boxes):
        x=i*(bw+gap)
        ax.add_patch(FancyBboxPatch((x,0.04),bw,0.9,boxstyle='round,pad=0.005,rounding_size=0.015',fc='#f2f2f2',ec='#444',lw=1,transform=ax.transData))
        ax.text(x+bw/2,0.86,t,ha='center',va='top',fontsize=title_size,weight='bold',transform=ax.transData,wrap=True)
        ax.text(x+0.012,0.62,'\n'.join('• '+s for s in items),ha='left',va='top',fontsize=8.6,transform=ax.transData,linespacing=1.45)
        if i<n-1:
            ax.annotate('',xy=(x+bw+gap-0.003,0.5),xytext=(x+bw+0.003,0.5),xycoords='data',arrowprops=dict(arrowstyle='-|>',color='#333',lw=1.2))
    fig.savefig(OUT+fname,dpi=200,bbox_inches='tight'); plt.close(fig)

flow([('1. Data\nAcquisition',['WHO FluNet\n  weekly tests','NOAA ISD\n  hourly weather','Open-Meteo\n  archive']),
      ('2. Data\nCleaning',['Missing values\n  by cause','ISO-week\n  calendar','Weather source\n  alignment','(Chapter 4)']),
      ('3. Feature\nConstruction',['Positivity lags','Influenza A\n  share','Test volume','Weather\n  anomalies']),
      ('4. Target and\nBaselines',['Positivity rate\n  at t+h','Persistence','Seasonal naive','Climatology']),
      ('5. Model\nDevelopment',['Candidate\n  models','(Chapter 5)']),
      ('6. Evaluation',['Rolling origin','h = 1, 2, 4 weeks','MAE, RMSE','Skill vs\n  persistence'])],
     'fig3_1.png', w=11.5, h=2.9)

flow([('Raw Sources',['WHO FluNet\n  2015–2026','NOAA ISD\n  1946–2019','Open-Meteo\n  2019–2026']),
      ('Cleaning',['Classify blank\n  INF_ALL','Flag low-volume\n  weeks','Drop 999.9\n  sentinels']),
      ('Integration',['Hourly → weekly\n  national mean','Merge on\n  ISO year/week']),
      ('Transformation',['log(1 + tests)','Influenza A\n  share','Weather\n  anomalies']),
      ('Feature\nEngineering',['Lags 0–3 weeks','4-week mean','Week-of-year\n  sin / cos']),
      ('Chronological\nSplit',['Test from\n  2024-01-01','Refit every\n  4 weeks'])],
     'fig3_2.png', w=11.5, h=2.7)

flow([('Target Variable',['positivity_rate(t+h)','= INF_ALL /\n  SPEC_PROCESSED_NB','valid only if\n  ≥ 10 specimens']),
      ('Predictor Variables',['Positivity lags\n  and 4-week mean','Influenza A share','Test volume\n  and growth','Temperature and\n  humidity anomalies','COVID period flag']),
      ('Baseline Models',['Persistence\n  ŷ(t+h) = y(t)','Seasonal naive\n  ŷ(t+h) = y(t+h−52)','Climatology\n  mean of same week'])],
     'fig3_3.png', w=9, h=3.1)

# Fig 4.1 positivity with flags
d=pd.read_csv(R+'Data Set/v2/flu_weekly_v2.csv',parse_dates=['ISO_WEEKSTARTDATE'])
fig,ax=plt.subplots(figsize=(10,3.6))
ax.plot(d.ISO_WEEKSTARTDATE,100*d.positivity_rate,color='black',lw=0.9,label='Weekly positivity rate')
iz=d.inf_all_status=='implied_zero'
ax.scatter(d.ISO_WEEKSTARTDATE[iz],np.zeros(iz.sum()),marker='o',s=14,facecolor='white',edgecolor='#555',zorder=3,label='Zero inferred from INF_NEGATIVE = SPEC_PROCESSED_NB (42)')
lv=d.low_volume==1
ax.scatter(d.ISO_WEEKSTARTDATE[lv],100*d.positivity_rate[lv],marker='x',s=18,color='#777',zorder=3,label='Fewer than 10 specimens (19)')
first=True
for _,r in d[d.inf_all_status.isin(['missing_week','unknown'])].iterrows():
    ax.axvspan(r.ISO_WEEKSTARTDATE,r.ISO_WEEKSTARTDATE+pd.Timedelta(days=7),color='#bbb',lw=0,label='Missing or unknown week (5)' if first else None); first=False
ax.axvline(pd.Timestamp('2024-01-01'),color='#444',ls='--',lw=1)
ax.text(pd.Timestamp('2024-02-01'),40,'test period starts',fontsize=8.5,color='#333')
ax.set_ylabel('Positivity rate (%)'); ax.set_xlim(d.ISO_WEEKSTARTDATE.min(),d.ISO_WEEKSTARTDATE.max())
ax.spines[['top','right']].set_visible(False); ax.legend(fontsize=8,frameon=False,loc='upper center',bbox_to_anchor=(0.5,-0.1),ncol=2)
fig.savefig(OUT+'fig4_1.png',dpi=200,bbox_inches='tight'); plt.close(fig)

# Fig 4.2 weather raw vs anomaly
fig,axs=plt.subplots(2,1,figsize=(10,4.6),sharex=True)
for src,ls,c in [('noaa','-','black'),('open-meteo','-','#888')]:
    m=d.weather_source==src
    lab='NOAA ISD stations' if src=='noaa' else 'Open-Meteo (8 cities)'
    axs[0].plot(d.ISO_WEEKSTARTDATE[m],d.temperature_C[m],color=c,lw=0.9,label=lab)
    axs[1].plot(d.ISO_WEEKSTARTDATE[m],d.temp_anom[m],color=c,lw=0.9)
axs[0].set_ylabel('Temperature (°C)'); axs[1].set_ylabel('Anomaly (°C)'); axs[1].axhline(0,color='#999',lw=0.6)
for a in axs:
    a.axvline(pd.Timestamp('2019-05-27'),color='#444',ls=':',lw=1); a.spines[['top','right']].set_visible(False)
axs[0].legend(fontsize=8,frameon=False,loc='upper right',bbox_to_anchor=(1,1.22),ncol=2)
axs[0].set_title('(a) weekly mean temperature',fontsize=9.5,loc='left'); axs[1].set_title('(b) anomaly from the week-of-year climate of the same source',fontsize=9.5,loc='left')
fig.savefig(OUT+'fig4_2.png',dpi=200,bbox_inches='tight'); plt.close(fig)
print('ok')
