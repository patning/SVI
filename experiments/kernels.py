"""Isolated fixed-action kernel checks; no policy optimization or timing claims."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
from dataclasses import asdict
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.polynomial.hermite import hermgauss
from scipy.sparse import eye
from scipy.sparse.linalg import spsolve
from svi_control.coupled import CoupledTask, simplex_grid, proximal_kernel, fold_triangle, prox
from svi_control.coupled_aligned_fv import aligned_generator
from .common import write_json, now
OUT = None

def continuous_moments(task,action,order=240):
    z,w=leggauss(order); s=.5*task.cap*(z+1); sw=.5*task.cap*w
    S,U=np.meshgrid(s,.5*(z+1),indexing='ij')
    # Split at the friction interface: quadrature on each smooth half avoids
    # integrating the |d| cusp with one high-order polynomial rule.
    S=np.stack((S,S));D=np.stack((S[0]*U,-S[0]*U))
    x=np.stack(((S+D)/2,(S-D)/2),axis=-1)
    weights=sw[None,:,None]*w[None,None,:]*S*.25
    potential=.5*task.gamma*np.sum(x*x,axis=-1)+task.kappa*np.abs(D)-np.sum(x*action,axis=-1)
    logp=-2*potential/task.sigma**2; mass=weights*np.exp(logp-logp.max()); mass/=mass.sum()
    return [float(np.sum(mass*S)),float(np.sum(mass*D*D)),float(np.sum(mass*S*S))]

def run(output):
    global OUT
    OUT = Path(output); OUT.mkdir(parents=True, exist_ok=True)
    task=CoupledTask(kappa=.4,sigma=.35,action_limit=2,effort_weight=.05)
    action=np.array([.1,.1]); output=dict(declared_at_utc=now(),task=asdict(task),action=action.tolist(),
        scope='Exploratory component validation, separate from declared policy-performance suite. No convergence-rate fit.',rows=[])
    refs=[continuous_moments(task,action,q) for q in (120,240,480)]
    output['invariant_quadrature_orders']=[120,240,480];output['continuous_moments']=refs
    for n in (17,33):
        pts,index=simplex_grid(n,task.cap)
        for method in ('proximal_euler','reflected_split'):
            for m in (1,4,16):
                h=.1/m; P,audit=proximal_kernel(task,pts,index,action,h,quadrature=11,method=method)
                system=(P.T-eye(len(pts))).tolil();system[0,:]=1.;rhs=np.zeros(len(pts));rhs[0]=1
                mass=spsolve(system.tocsr(),rhs)
                assert mass.min()>-1e-10
                mass=np.maximum(mass,0);mass/=mass.sum()
                s=pts.sum(axis=1);d=pts[:,0]-pts[:,1]
                moments=[float(mass@s),float(mass@(d*d)),float(mass@(s*s))]
                output['rows'].append(dict(method=method,n=n,h=h,quadrature=11,moments=moments,
                  absolute_errors=np.abs(np.array(moments)-refs[-1]).tolist(),stationarity_l1=float(np.abs(mass@P-mass).sum()),
                  row_sum_error=float(np.max(np.abs(np.asarray(P.sum(axis=1)).ravel()-1))),minimum_entry=float(P.data.min())))
        generator,mass,geom=aligned_generator(task,n,action);s,d=geom.transformed_points.T
        moments=[float(mass@s),float(mass@(d*d)),float(mass@(s*s))]
        output['rows'].append(dict(method='aligned_fv',n=n,moments=moments,absolute_errors=np.abs(np.array(moments)-refs[-1]).tolist(),
            invariant_residual=float(np.max(np.abs(mass@generator)))))
    # Finite-time heat eigenfunction test: two symmetric Neumann modes on C.
    nodes,weights=hermgauss(40);z=np.stack(np.meshgrid(nodes,nodes,indexing='ij'),axis=-1).reshape(-1,2)*np.sqrt(2)
    weights=np.outer(weights,weights).ravel()/np.pi
    x=np.array([[.13,.29],[0.,.7],[.5,.5]]);time=.12;sigma=.35
    y=fold_triangle(x[:,None,:]+sigma*np.sqrt(time)*z[None,:,:],1.)
    modes=[lambda q:np.cos(2*np.pi*q[...,0])+np.cos(2*np.pi*q[...,1]),
           lambda q:np.cos(np.pi*q[...,0])*np.cos(np.pi*q[...,1])]
    output['heat_spectral_checks']=[]
    for mode,lambda_ in zip(modes,(2*np.pi**2*sigma**2,np.pi**2*sigma**2)):
        exact=np.exp(-lambda_*time)*mode(x);estimate=mode(y)@weights
        output['heat_spectral_checks'].append(dict(exact=exact.tolist(),quadrature=estimate.tolist(),max_error=float(np.max(np.abs(exact-estimate)))))
    # Before-remapping atoms: exact proximal map of independent Gaussian inputs.
    strong=CoupledTask(kappa=4,sigma=.25,action_limit=8,effort_weight=.0125)
    rng=np.random.default_rng(12361130);noise=rng.standard_normal((200000,2));x0=np.array([.25,.25])
    output['pre_remapping_atoms']=[]
    for m in (1,4,16,64,256):
        h=.1/m;y=prox(x0+strong.sigma*np.sqrt(h)*noise,h,strong)
        output['pre_remapping_atoms'].append(dict(h=h,samples=len(y),diagonal_fraction=float(np.mean(y[:,0]==y[:,1])),
            capacity_boundary_fraction=float(np.mean(y.sum(axis=1)==strong.cap)),zero_coordinate_fraction=float(np.mean(np.any(y==0,axis=1)))))
    output['atom_interpretation']='Gaussian input regions collapse before any grid remapping. These fractions are one-step numerical atoms, not stationary probabilities or physical fixed-time atoms. Finite-state node atoms are a different phenomenon.'
    # Deterministic exactness in the gamma=kappa=0, interior no-crossing case.
    zero=CoupledTask(gamma=0,kappa=0,sigma=0)
    start=np.array([[.1,.2],[.3,.3]]);a=np.array([.1,-.05]);h=.1
    output['deterministic_interior_affine_max_error']=float(np.max(np.abs(prox(start+h*a,h,zero)-(start+h*a))))
    write_json(OUT/'kernel_validation.json',output)
    print('kernel validation complete; heat errors',[q['max_error'] for q in output['heat_spectral_checks']])

