"""Residual dependence and calibration sensitivity for EMPS real data."""
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear
from svi_control import emps
from .common import write_json

def run(output, fit):
    OUT = Path(output); OUT.mkdir(parents=True, exist_ok=True)
    write = lambda name, data: write_json(OUT/name, data)
    d=emps.load_record('DATA_EMPS.mat');X,f,A,y=emps.processed(d,0,16001)
    beta=np.array([fit[k] for k in ['mass_kg','viscous_Ns_per_m','coulomb_N','offset_N']])
    residual=(f-X@beta)/beta[0];z=residual[100:-100];z=z[:len(z)//20*20].reshape(-1,20).sum(axis=1)*.001;z-=z.mean()
    acf=[1.]+[float(np.corrcoef(z[:-lag],z[lag:])[0,1]) for lag in range(1,31)]
    velocities=X[100:100+len(z)*20,1].reshape(-1,20).mean(axis=1)
    regimes={}
    for name,mask in [('negative',velocities<-.01),('near_zero',np.abs(velocities)<=.01),('positive',velocities>.01)]:
        regimes[name]={'count':int(mask.sum()),'mean_increment':float(z[mask].mean()),'effective_diffusion':float(z[mask].std()/np.sqrt(.02))}
    blocks=[]
    for start,stop in [(0,4001),(4000,8001),(8000,12001),(12000,16001)]:
        _,_,ab,yb=emps.processed(d,start,stop);b=lsq_linear(ab,yb,bounds=([1,0,0,-np.inf],[np.inf]*4)).x
        centers=.1+(np.arange(len(z))+.5)*.02
        mask=(centers>=start*.001)&(centers<stop*.001)
        blocks.append({'start_s':start*.001,'stop_s':(stop-1)*.001,'coefficients':b.tolist(),'sigma_velocity':float(z[mask].std()/np.sqrt(.02))})
    rng=np.random.default_rng(1130);boot=[];length=100
    for _ in range(200):
        starts=rng.integers(0,len(y)-length+1,size=int(np.ceil(len(y)/length)))
        ids=np.concatenate([np.arange(s,s+length) for s in starts])[:len(y)]
        boot.append(lsq_linear(A[ids],y[ids],bounds=([1,0,0,-np.inf],[np.inf]*4)).x)
    boot=np.array(boot)
    write('emps_residual_diagnostics.json',{'ACF_20ms':acf,'time_blocks':blocks,'velocity_regimes':regimes,
        'moving_block_bootstrap':{'block_seconds':1,'repeats':200,'seed':1130,'coefficient_order':['mass','viscous','Coulomb','offset'],
            'percentile_2_5':np.quantile(boot,.025,axis=0).tolist(),'percentile_97_5':np.quantile(boot,.975,axis=0).tolist()},
        'interpretation':'Correlation can reflect unmodeled dynamics, preprocessing and observation effects; this audit does not identify their causal shares or validate Brownian increments.'})
    np.savez_compressed(OUT/'emps_residual_diagnostics.npz',increments=z,velocity=velocities,bootstrap=boot)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,3,figsize=(11,3.1))
    ax[0].stem(np.arange(31)*.02,acf);ax[0].set(xlabel='Lag (s)',ylabel='Residual-increment correlation')
    ax[1].bar([2,6,10,14],[b['sigma_velocity'] for b in blocks],width=3);ax[1].set(xlabel='Calibration block center (s)',ylabel='Effective velocity diffusion')
    ax[2].bar(list(regimes),[r['effective_diffusion'] for r in regimes.values()]);ax[2].set(xlabel='Velocity regime',ylabel='Effective velocity diffusion')
    fig.tight_layout();fig.savefig(OUT/'residuals.pdf');plt.close(fig)
    print('EMPS residual and dependent-fit sensitivity exported',flush=True)

