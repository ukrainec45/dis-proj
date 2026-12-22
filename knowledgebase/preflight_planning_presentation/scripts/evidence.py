"""Read-only audit of the selected campaigns. Writes only the seminar's tables and figures."""
from pathlib import Path
import csv, json, sys, hashlib, shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import beta
from shapely.geometry import LineString
import geopandas as gpd
import rasterio
from rasterio.enums import Resampling

D = Path(__file__).resolve().parents[1]
ROOT = D.parents[1]
sys.path.insert(0,str(ROOT/'docs'))
from route_planning_analysis import draw_panel, sensor_log, METHODS, SITES, INK, BLUE, ORANGE, SMOKE, NFZ
F = D/'figures'
R = ROOT/'results'
A = R/'preflight-5m-visibility-v2'
B = R/'preflight-5m-forest-geometry'
C = ROOT/'scripts/correction_models/results'
for p in ('maps','simulation','charts','diagrams'):
    (F/p).mkdir(parents=True,exist_ok=True)
(D/'tables').mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':INK,'axes.labelcolor':INK,
    'axes.titlecolor':INK,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#b1c1ce','xtick.color':INK,'ytick.color':INK,'axes.titleweight':'bold'})
read=lambda p: json.loads(p.read_text('utf-8'))
def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='') as h: return list(csv.DictReader(h))
def save(name,rows):
    with (D/'tables'/f'{name}.csv').open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def plot(fig,name):
    fig.savefig(F/(name+'.png'),dpi=190,bbox_inches='tight',pad_inches=.16,facecolor='white')
    plt.close(fig)
def dec(x,n=2):return f'{x:.{n}f}'.replace('.',',')
def zones(base,site):
    geom=[]
    for name in ('visibility_zones','nfz'):
        p=base/'inputs'/site/(name+'.geojson')
        geom.append(gpd.read_file(p).to_crs(32635).geometry.union_all() if p.exists() else LineString())
    return geom
def panel(ax,a,b,z):
    bounds=np.array(a.union(b).bounds).reshape(2,2)
    width=max(380,np.ptp(bounds,axis=0).max()*1.18)
    common=a.intersection(b)
    draw_panel(ax,bounds.mean(axis=0),width,width,(common,a.difference(b),b.difference(a)),a,z,False)
def legend(fig):
    fig.legend(handles=[Line2D([],[],lw=3,color=c,label=t) for c,t in
        [(INK,'Спільні відрізки'),(BLUE,'Лише T'),(ORANGE,'Лише E')]]+
        [Patch(color=SMOKE,label='Знижена видимість'),Patch(color=NFZ,label='Заборона')],
        loc='lower center',ncol=5,fontsize=10,frameon=False)
    fig.text(.5,.083,'●  Старт      ◆  Ціль      Північ угорі. Масштаб кожної карти наведено окремо.',ha='center',fontsize=10)
rows=[]
data={}
for letter,base in zip('AB',[A,B]):
    meta=read(base/'manifest.json')
    assert meta['radius_m']==5 and meta['threshold']==.9
    records=csvrows(base/'results/summary.csv')
    assert len(records)==20
    for site in SITES:
        z=zones(base,site)
        for m,method in METHODS.items():
            rec,=[v for v in records if v['site']==site and v['method']==method]
            p=base/'results'/site/(method+'.json')
            case=read(p)
            line=LineString(case['route']['xy_m'])
            if m=='T': baseline=line
            assert np.isclose(sum(case['route']['durations_s']),float(rec['duration_s']))
            with np.load(p.with_suffix('.npz')) as arrays:
                for split in ['fit','validation']:
                    a=arrays[split+'_distance_m']
                    k=int((a<=5).sum())
                    low=beta.ppf(.05,k,len(a)-k+1) if k else 0
                    assert len(a)==4096 and k==int(rec[split+'_arrivals'])==case['independent'][split]['arrivals']
                    assert np.isclose(k/len(a),float(rec[split+'_fraction'])) and np.isclose(low,float(rec[split+'_lower_95']))
                    assert np.isclose(np.quantile(arrays[split+'_deviation_m'],.95),float(rec[split+'_deviation_p95_m']))
                    assert (low>=meta['threshold'])==(rec[split+'_passed']=='True')
                    rec[split+'_10m_count']=int((a<=10).sum())
                    data[letter,site,m,split]=a
            assert all(rec[s+'_passed']=='False' for s in ['fit','validation','search'])
            rows.append(dict(series=letter,label=m,**rec,overlap_T_pct=100*line.intersection(baseline).length/line.length,
                             campaign=meta['campaign_id']))
    print(letter, 'verified',len(records))
save('routes',rows)
for name,sites in [('routes',SITES[0:1]+SITES[3:4]),('other',SITES[1:3])]:
    fig,axs=plt.subplots(2,2,figsize=(10,9))
    fig.subplots_adjust(bottom=.126,top=.94,wspace=.01,hspace=.18)
    for j,base in enumerate((A,B)):
        for i,site in enumerate(sites):
            a,b=[LineString(read(base/'results'/site/(METHODS[m]+'.json'))['route']['xy_m']) for m in 'TE']
            panel(axs[j,i],a,b,zones(base,site))
            axs[j,i].set_title(f"{site}   ·   {'AB'[j]}   ·   збіг {dec(100*a.intersection(b).length/b.length,1)} %",fontsize=13)
    legend(fig)
    plot(fig,'maps/'+name)
fig,axs=plt.subplots(1,5,figsize=(14,3.1))
for ax,site in zip(axs,SITES):
    with rasterio.open(A/'inputs'/site/'rgb_image.tif') as src:
        area=gpd.read_file(A/'inputs'/site/'aoi.geojson').to_crs(src.crs)
        bounds=area.total_bounds
        win=rasterio.windows.from_bounds(*bounds,transform=src.transform).round_lengths()
        print(site,win,flush=True)
        win=win.intersection(rasterio.windows.Window(0,0,src.width,src.height))
        bounds=np.array(rasterio.windows.bounds(win,src.transform))
        with rasterio.Env(GDAL_CACHEMAX=256000000):
            image=src.read([1,2,3],window=win,out_shape=(3,340,340),resampling=Resampling.nearest)
        xy=gpd.read_file(A/'inputs'/site/'mission_points.geojson').to_crs(src.crs)
        ax.imshow(image.transpose((1,2,0)),extent=bounds[[0,2,1,3]],aspect='auto')
        area.boundary.plot(ax=ax,color='white',lw=1,aspect=None)
        for _,v in xy.iterrows():
            ax.scatter(v.geometry.x,v.geometry.y,s=45,marker='o' if v.role=='start' else 'D',color=ORANGE,edgecolors='white')
        ax.set(xlim=bounds[[0,2]],ylim=bounds[[1,3]],aspect='auto')
        ax.set_title(site if site!=SITES[-1] else 'Житомир · S2')
        ax.axis('off')
fig.text(.5,-.03,'OpenAerialMap  ·  перші чотири ділянки       |       Sentinel-2  ·  п’ята ділянка       |       ●  Старт     ◆  Ціль     ·     Схематичний огляд без спільного масштабу',ha='center',fontsize=10)
plot(fig,'maps/sites')
fig,axs=plt.subplots(1,2,figsize=(12,4.5))
for ax,letter in zip(axs,'AB'):
    values=np.array([[np.mean(data[letter,s,m,'fit']<=5)*100 for m in METHODS] for s in SITES])
    ax.imshow(values,cmap='Blues',vmin=0,vmax=100,aspect='auto')
    for (i,j),x in np.ndenumerate(values):
        ax.text(j,i,dec(x),ha='center',va='center',color='white' if x>55 else INK,weight='bold' if j==3 else 'normal')
    ax.set_xticks(range(4),METHODS.keys())
    ax.xaxis.tick_top()
    ax.set_yticks(range(5),list(SITES[:-1])+['Житомир · S2'])
    ax.set_title('Серія '+letter,pad=12)
    ax.tick_params(length=0,pad=7)
fig.subplots_adjust(wspace=.38)
fig.text(.5,-.03,'Частка прибуттів у межах 5 м, %    ·    початкова вибірка дрейфу    ·    4096 реалізацій у кожній клітинці',ha='center')
plot(fig,'charts/arrival')
fig,axs=plt.subplots(1,2,figsize=(11,4.4),sharey=True)
for ax,letter in zip(axs,'AB'):
    for m,c in zip('TE',[BLUE,ORANGE]):
        for split,ls in [('fit','-'),('validation','--')]:
            x=np.arange(0,20.01,.05)
            y=np.searchsorted(np.sort(data[letter,'Pyatka',m,split]),x,side='right')/4096*100
            ax.plot(x,y,ls,color=c,lw=2.3,label=f"{m} · "+('початкова' if split=='fit' else 'контрольна'))
            ax.scatter([5,10],y[[100,200]],s=24,color=c,zorder=3)
    ax.set(xticks=range(0,21,5),xlabel='Радіус допуску, м',xlim=(0,20),ylim=(0,101))
    ax.set_title('Pyatka   ·   серія '+letter)
    ax.grid(alpha=.24)
axs[0].set_ylabel('Частка прибуттів, %')
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,fontsize=11,bbox_to_anchor=(.5,-.18))
plot(fig,'charts/radius')
test=read(C/'test-v3-cusolver/summary.json')
models=[]
for row in csvrows(C/'models-v3-cusolver/scores.csv'):
    key=row['candidate']
    v=test['classification'][key]
    dis=test['distribution'].get(key,{}).get('full_attempt',{})
    models.append(dict(model=key,validation_log_loss=row['log_loss'],validation_brier=row['brier_score'],
        **{k:v[k] for k in ('log_loss','brier_score','conditional_accepted_rps','sample_count','outside_training_ranges')},
        **{k:dis.get(k) for k in ('crps_m','energy_score_m','upper_50_coverage','upper_90_coverage')}))
save('models',models)
cal=test['classification'][test['selected']]['events']['improve']['reliability']
save('calibration',cal)
fig,ax=plt.subplots(figsize=(7,3.6))
for j,(k,title,c) in enumerate([('predicted','Прогноз',BLUE),('observed','Спостереження',ORANGE)]):
    b=ax.barh(np.arange(2)+(.16 if j==0 else -.16),[v[k]*100 for v in cal[-2:]],height=.28,color=c,label=title)
    ax.bar_label(b,labels=[dec(v.get_width(),1)+' %' for v in b],padding=5,fontsize=11)
ax.set_yticks([0,1],['60–80 %\n42 спроби','80–100 %\n438 спроб'])
ax.set_xlim(0,110)
ax.set_xlabel('Частота поліпшення, %')
ax.set_title('Поліпшення після корекції на тестових сценах',fontsize=13)
ax.legend(loc='lower center',bbox_to_anchor=(.5,-.42),frameon=False,ncol=2)
plot(fig,'charts/calibration')
fig,axs=plt.subplots(2,1,figsize=(11,5.8),sharex=True)
fig2,axes=plt.subplots(1,2,figsize=(11,5))
sensors=[]
for j,site in enumerate(('Agro','Pyatka')):
    ax=axs[j]
    geo=axes[j]
    for m,method in METHODS.items():
        p=R/'sensor-kaggle'/site/method/'smoke/vio-v2/001.json'
        v=read(p)
        s=read(p.with_name('sensor.json'))
        route=s['route']
        actual=np.array(v['track_xyz_m'])[:,:2]
        check=read(R/'preflight-5m/results'/site/(method+'.json'))['route']
        assert np.array_equal(np.array(check['xy_m'])-s['reference']['origin'][:2],route['xy'])
        assert all(check[k]==route[k] for k in ('period_s','durations_s','sigma_by_event_m'))
        assert hashlib.sha256((R/'preflight-5m/smoke_worlds'/site/'smoke.npz').read_bytes()).hexdigest()==s['smoke']['sha256']
        t,tracks,updates,gap=sensor_log(p)
        if m=='T': ref=v; seq=actual
        if m in 'PI': assert np.array_equal(seq,actual)
        w=(t>ref['last_msckf_update_s'])&(t<=ref['flight_seconds'])
        assert w.sum()==51
        sensors.append(dict(site=site,method=m,trial=v['trial'],status=v['status'],reason=v['loss_reason'],
            duration_s=v['flight_seconds'],end_m=v['terminal_distance_m'],max_deviation_m=v['maximum_deviation_m'],
            accepted=sum(c['accepted'] for c in v['corrections']),attempts=len(v['corrections']),
            frames=len(t),updates_120s=int(updates[:1200].sum()),max_gap_s=gap.max(),
            window_start=t[w][0],window_end=t[w][-1],updates_in_window=int(updates[w].sum()),no_tracks=int((tracks[w]==0).sum())))
        if m in 'TE':
            color=BLUE if m=='T' else ORANGE
            ax.plot(t,gap,color=color,lw=1.35,label='T, P, I' if m=='T' else 'E')
            plan=np.asarray(route['xy'])/1000
            geo.plot(*plan.T,'--',lw=2.7,color=color,alpha=.6,label=m+' · план')
            geo.plot(*(actual/1000).T,color=color,lw=1.25,label=m+' · рух')
            geo.scatter(*(actual[-1]/1000),marker='X',s=85,color=color,edgecolor='white',zorder=4)
            if m=='T':
                geo.scatter(*plan[0],marker='o',s=60,color=INK,zorder=3)
                geo.scatter(*plan[-1],marker='D',s=50,color=INK,zorder=3)
                for key in ['start','last']:
                    shutil.copyfile(p.with_name(f'001_{key}_rgb.png'),F/'simulation'/f'{site}_{key}.png')
    ax.axhline(5,color=INK,lw=.9,ls='--')
    ax.set_title(site,loc='left',fontsize=13)
    ax.set(ylim=(0,5.6),ylabel='Перерва, с')
    ax.grid(alpha=.2)
    geo.set_aspect('equal',adjustable='datalim')
    geo.set_title(site)
    geo.set_xlabel('На схід від старту, км')
    geo.grid(alpha=.22)
axes[0].set_ylabel('На північ від старту, км')
fig2.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc='lower center',bbox_to_anchor=(.5,-.12),frameon=False)
fig2.text(.5,-.155,'●  Старт     ◆  Ціль     ×  Останнє положення у симуляції     ·     Локальні координати Gazebo',ha='center',fontsize=10)
plot(fig2,'simulation/tracks')
axs[-1].set_xlabel('Час від початку руху, с')
axs[0].legend(loc='upper right',bbox_to_anchor=(1,1.24),frameon=False,ncol=2)
fig.tight_layout()
plot(fig,'simulation/gaps')
save('sensor',sensors)
print('Audited',len(rows),'routes,',len(sensors),'sensor records,',len(models),'model variants')
