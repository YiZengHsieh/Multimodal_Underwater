"""Reproduce the three supplementary studies using the archived data supplied here."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json,platform,hashlib
R=Path(__file__).resolve().parent
D=R/'data'; O=R/'results'; O.mkdir(exist_ok=True)
rng=np.random.default_rng(20261218)
plt.rcParams.update({'font.size':9,'figure.dpi':150,'pdf.fonttype':42})
def savefig(fig,name):
    fig.tight_layout();fig.savefig(O/(name+'.pdf'));fig.savefig(O/(name+'.png'));plt.close(fig)
# Study 1: leave-one-distance-out on real calibration means.
cal=pd.read_csv(D/'calibration.csv'); z=cal.distance_cm.to_numpy(); d=cal.disparity_px.to_numpy()
rows=[]; pars=[]
for model in ('zero_offset','free_offset'):
    for i in range(len(z)):
        tr=np.arange(len(z))!=i
        X=(1/z[tr])[:,None]
        if model=='free_offset': X=np.column_stack([X,np.ones(tr.sum())])
        coef=np.linalg.lstsq(X,d[tr],rcond=None)[0]; k=coef[0]; b=coef[1] if len(coef)>1 else 0.
        pred=k/(d[i]-b)
        rows.append((model,int(z[i]),d[i],k,b,pred,pred-z[i],abs(pred-z[i])))
    X=(1/z)[:,None]
    if model=='free_offset': X=np.column_stack([X,np.ones(len(z))])
    coef=np.linalg.lstsq(X,d,rcond=None)[0]; k=coef[0]; b=coef[1] if len(coef)>1 else 0.
    pars.append((model,k,b,1-np.sum((d-(k/z+b))**2)/np.sum((d-d.mean())**2)))
a=pd.DataFrame(rows,columns=['model','heldout_distance_cm','observed_disparity_px','train_k','train_offset','predicted_distance_cm','signed_error_cm','absolute_error_cm'])
a.to_csv(O/'calibration_loo.csv',index=False)
pd.DataFrame(pars,columns=['model','k_px_cm','offset_px','in_sample_r2']).to_csv(O/'calibration_full_fit.csv',index=False)
cs=a.groupby('model').absolute_error_cm.agg(['mean','max']);cs.to_csv(O/'calibration_summary.csv')
fig,ax=plt.subplots(figsize=(4.7,2.6));ax.plot(z,z,'k--',label='Ideal')
for m,g in a.groupby('model'): ax.plot(g.heldout_distance_cm,g.predicted_distance_cm,'o-',label=m.replace('_',' '))
ax.set(xlabel='Held-out reference depth (cm)',ylabel='Predicted depth (cm)');ax.legend();ax.grid(alpha=.25);savefig(fig,'exp1')
# Study 2: archive replay plus explicitly modeled endpoint coordinate perturbations.
f=pd.read_csv(D/'fish50.csv')
cols=['hxl','hyl','hxr','hyr','txl','tyl','txr','tyr']
pts=f[cols].to_numpy().reshape(-1,2,4)
B=12.11; K=17674.48; cx=960.;cy=540.
def len3(P,offset=0.):
    x,y,xr,yr=np.moveaxis(P,-1,0);disp=x-xr-offset
    xyz=np.stack([B*(x-cx)/disp,B*((y+yr)/2-cy)/disp,K/disp],axis=-1)
    return np.linalg.norm(xyz[...,0,:]-xyz[...,1,:],axis=-1)
l=len3(pts);w=.1246*l**2.5727
replay=f[['id','length_cm','weight_g']].copy();replay['replayed_length_cm']=l;replay['replayed_weight_g']=w;replay['length_delta_cm']=l-f.length_cm;replay['weight_delta_g']=w-f.weight_g
replay.to_csv(O/'fish_replay.csv',index=False)
summ=[]; per=[]
for sigma in [.5,1,2,4]:
    pert=pts[None,...]+rng.normal(0,sigma,(2000,*pts.shape))
    ln=len3(pert);ww=.1246*ln**2.5727
    dl=ln-l; dw=100*(ww/w-1)
    summ.append((sigma,len(dl.ravel()),np.sqrt(np.mean(dl**2)),np.quantile(np.abs(dl),.95),np.sqrt(np.mean(dw**2)),np.quantile(np.abs(dw),.95)))
    for j in range(len(l)):
        per.append((sigma,int(f.id.iloc[j]),np.std(dl[:,j],ddof=1),np.quantile(np.abs(dl[:,j]),.95),np.quantile(np.abs(dw[:,j]),.95)))
s=pd.DataFrame(summ,columns=['sigma_px','trials','length_rmse_cm','length_abs_p95_cm','weight_relative_rmse_pct','weight_relative_abs_p95_pct']);s.to_csv(O/'fish_jitter_summary.csv',index=False)
pd.DataFrame(per,columns=['sigma_px','id','length_sd_cm','length_abs_p95_cm','weight_rel_abs_p95_pct']).to_csv(O/'fish_jitter_per_fish.csv',index=False)
# The source uses the fitted slope but omits the fitted intercept in coordinate recovery.
# Evaluate alternative offset convention only as sensitivity, not ground truth.
l_offset=len3(pts,26.45)
report={'n':len(l),'replayed_mean_length_cm':float(l.mean()),'replayed_mean_weight_g':float(w.mean()),'replay_mae_length_cm':float(np.mean(np.abs(l-f.length_cm))), 'replay_mae_weight_g':float(np.mean(np.abs(w-f.weight_g))), 'archive_mean_length_cm':float(f.length_cm.mean()),'archive_mean_weight_g':float(f.weight_g.mean()),'signed_length_bias_vs_batch_cm':float(f.length_cm.mean()-24),'absolute_length_difference_vs_batch_cm':float(np.mean(abs(f.length_cm-24))),'absolute_weight_difference_vs_batch_g':float(np.mean(abs(f.weight_g-400))),'offset_included_mean_length_cm':float(l_offset.mean()), 'offset_included_mean_weight_g':float(np.mean(.1246*l_offset**2.5727))}
model=np.array([[[1532.6,369.2,1066.4,379.0],[957.7,704.1,464.3,712.5]]])
report['model_replay_cm']=float(len3(model)[0]);report['model_offset_cm']=float(len3(model,26.45)[0])
(O/'fish_replay_summary.json').write_text(json.dumps(report,indent=2))
fig,ax=plt.subplots(figsize=(4.7,2.7));ax.plot(s.sigma_px,s.length_abs_p95_cm,'o-',label='Length');ax.set(xlabel='Simulated coordinate noise SD (pixel)',ylabel='95th percentile absolute length change (cm)');ax.grid(alpha=.25);ax2=ax.twinx();ax2.plot(s.sigma_px,s.weight_relative_abs_p95_pct,'s--',color='tab:orange');ax2.set_ylabel('95th percentile weight change (%)');savefig(fig,'exp2')
# Study 3: metrics from full embedded pixels of three original UIEB comparison panels.
# No network training; the DWD predictions are archived. Gray world is freshly computed.
def load(p,j):return np.asarray(Image.open(D/f'uieb_{p}_{j}.png').convert('RGB'),float)/255
def grayworld(x):
    means=x.mean(axis=(0,1));return np.clip(x*(means.mean()/np.maximum(means,1e-8)),0,1)
def gray(x):return x@np.array([.2126,.7152,.0722])
def ssim(x,y):
    # Standard Gaussian-window luminance SSIM, population covariance, 11x11, valid margins.
    x=gray(x);y=gray(y);g=lambda q:gaussian_filter(q,1.5,truncate=3.333333333)
    a,b=g(x),g(y);v1=g(x*x)-a*a;v2=g(y*y)-b*b;cov=g(x*y)-a*b
    return float((((2*a*b+.01**2)*(2*cov+.03**2))/((a*a+b*b+.01**2)*(v1+v2+.03**2)))[5:-5,5:-5].mean())
def gm(x):
    yy,xx=np.gradient(gray(x));return np.hypot(xx,yy)
rows=[]
for p,id_ in [(62,'55_img'),(63,'97_img'),(64,'166_img')]:
    raw=load(p,0);ref=load(p,1)
    for name,y in [('raw',raw),('gray_world',grayworld(raw))]+[(f'DWD_c_CFG_{i}',load(p,j)) for i,j in [(1,16),(1.5,17),(2,18),(2.5,19)]]:
        mse=np.mean((y-ref)**2);grad=gm(y);gr=gm(ref)
        rows.append((id_,name,10*np.log10(1/mse),ssim(y,ref),np.mean(np.abs(grad-gr)),np.corrcoef(grad.ravel(),gr.ravel())[0,1]))
im=pd.DataFrame(rows,columns=['image_id','method','psnr_rgb_db','ssim_luminance','gradient_mae','gradient_correlation'])
im.to_csv(O/'uieb_panel_metrics.csv',index=False); sm=im.groupby('method',sort=False).mean(numeric_only=True);sm.to_csv(O/'uieb_panel_summary.csv')
fig,axes=plt.subplots(1,2,figsize=(6.2,2.6));labels=['Raw','Gray-world','CFG 1','CFG 1.5','CFG 2','CFG 2.5']
for ax,col,label in zip(axes,['psnr_rgb_db','gradient_mae'],['Mean RGB PSNR (dB)','Mean gradient MAE']):
    ax.bar(range(len(sm)),sm[col]);ax.set_xticks(range(len(sm)),labels,rotation=55,ha='right');ax.set_ylabel(label);ax.grid(axis='y',alpha=.25)
savefig(fig,'exp3')
env={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'seed':20261218,'source_data_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(D.iterdir()) if p.is_file()}}
(O/'provenance.json').write_text(json.dumps(env,indent=2))
print('CALIBRATION\n',cs,'\nFISH\n',json.dumps(report,indent=2),'\nNOISE\n',s.to_string(index=False),'\nIMAGE\n',sm.to_string())
