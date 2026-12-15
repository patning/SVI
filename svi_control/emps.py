"""EMPS-calibrated velocity control with the original scalar SVI/DP methods.

Counterfactual control simulation, not measured new-controller performance.
No physical reflecting speed boundary is asserted.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import os
import json
import time
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, decimate
from scipy.optimize import lsq_linear
from scipy.sparse import vstack
from .model import ControlTask, GridConfig
from .policy import GridPolicy
from .policy_refinement import InterpolatedActionPolicy, parabolic_action_table
from .fast_proximal import held_action_operator
from .reflection_split import splitting_interval_operator
from .fast_finite_volume import build_operators

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class EMPSTask(ControlTask):
    reference_values: tuple = ()
    velocity_scale: float = .125
    mass: float = 95.
    force_offset: float = 0.
    drive_gain: float = 35.15

    def reference(self,t):
        j=np.minimum(np.maximum(np.floor(np.asarray(t)/self.delta+1e-8).astype(int),0),len(self.reference_values)-1)
        return np.asarray(self.reference_values)[j]


def load_record(name):
    data_dir = Path(os.environ.get('SVI_EMPS_DATA_DIR', ROOT/'data'/'emps'))
    d=loadmat(data_dir/name)
    return {k:np.asarray(v).squeeze() for k,v in d.items() if not k.startswith('_')}


def processed(d, start=0, stop=None):
    stop=len(d['t']) if stop is None else stop
    q=d['qm'][start:stop]
    dt=float(np.median(np.diff(d['t'])))
    qf=sosfiltfilt(butter(4,100,fs=1/dt,output='sos'),q)
    v=np.gradient(qf,dt);acc=np.gradient(v,dt)
    X=np.column_stack((acc,v,np.sign(v),np.ones(len(v))))
    f=float(d['gtau'])*d['vir'][start:stop]
    return X,f,decimate(X,10,axis=0,zero_phase=True)[10:-10],decimate(f,10,zero_phase=True)[10:-10]


def calibrate():
    d=load_record('DATA_EMPS.mat')
    X,f,A,y=processed(d,0,16001)
    beta=lsq_linear(A,y,bounds=([1.,0.,0.,-np.inf],[np.inf]*4)).x
    residual=(f-X@beta)/beta[0]
    scale_audit={}
    for k in [10,20,50,100]:
        z=residual[100:-100]
        z=z[:len(z)//k*k].reshape(-1,k).sum(axis=1)*.001
        z-=np.mean(z)
        scale_audit[str(k)]={'effective_velocity_diffusion':float(np.std(z)/np.sqrt(k*.001)),
                            'lag1_correlation':float(np.corrcoef(z[:-1],z[1:])[0,1])}
    fit={'mass_kg':float(beta[0]),'viscous_Ns_per_m':float(beta[1]),'coulomb_N':float(beta[2]),
         'offset_N':float(beta[3]),'drive_gain_N_per_V':float(d['gtau']),
         'fit_interval_s':[0,16], 'validation_interval_s':[16,24.84],
         'sigma_velocity':scale_audit['20']['effective_velocity_diffusion'],
         'diffusion_scale_audit':scale_audit,
         'noise_interpretation':'20ms variance-matched working diffusion; correlated residuals and scale dependence do not validate a Brownian physical-noise model',
         'train_force_rmse_N':float(np.sqrt(np.mean((y-A@beta)**2))),
         'train_force_relative_rmse':float(np.linalg.norm(y-A@beta)/np.linalg.norm(y))}
    _,_,Av,yv=processed(d,16000,None)
    fit['validation_force_rmse_N']=float(np.sqrt(np.mean((yv-Av@beta)**2)))
    fit['validation_force_relative_rmse']=float(np.linalg.norm(yv-Av@beta)/np.linalg.norm(yv))
    gain=fit['drive_gain_N_per_V'];vs=.125;M=beta[0]
    # Offset-compensated symmetric force range is contained in the documented
    # +/-10V actuator range. This allows all old symmetry optimizations fairly.
    umax=(10*gain-abs(beta[3]))/(M*vs)
    t=d['t'];qg=d['qg'];delta=.02
    ticks=np.arange(round(t[-1]/delta)+1)*delta
    qref=np.interp(ticks,t,qg)
    interval_velocity=np.diff(qref)/delta
    ref=np.r_[interval_velocity,interval_velocity[-1]]/vs
    task=EMPSTask(horizon=float(t[-1]),delta=delta,gamma=float(beta[1]/M),kappa=float(beta[2]/(M*vs)),
        sigma=fit['sigma_velocity']/vs, action_limit=float(umax),effort_weight=.01/umax**2,
        terminal_weight=.1,initial_bound=.01,cap=None,reference_values=tuple(ref),velocity_scale=vs,
        mass=float(M),force_offset=float(beta[3]),drive_gain=gain)
    return fit,task,residual


def build(task, method, cells=201, actions=41, substeps=8, bound=2.):
    """Fresh interval construction + streaming Bellman loop + common reconstruction.

    Streaming costs avoid caching thousands of distinct measured target values.
    Existing, independently checked transition builders are reused unchanged.
    """
    started=time.perf_counter()
    config=GridConfig(bound,cells,actions)
    if method=='fv':
        grid,aa,kernels,moments,audit=build_operators(task,config)
    else:
        grid=np.linspace(-bound,bound,cells);aa=np.linspace(-task.action_limit,task.action_limit,actions)
        kernels=[None]*actions;moments=np.empty((actions,cells,3));audit=[]
        for i in range(actions//2,actions):
            if method=='prox':
                op,diagnostic=held_action_operator(task,grid,aa[i],substeps)
            elif method=='split':
                op,diagnostic=splitting_interval_operator(task,grid,aa[i],substeps,cost_rule='drift_exact')
            else:
                raise ValueError(method)
            kernels[i]=op.transition;moments[i]=op.moments
            j=actions-1-i
            if i!=j:
                kernels[j]=op.transition[::-1,::-1].tocsr();moments[j]=op.moments[::-1]*[1,-1,1]
            audit.append(diagnostic)
    stack=vstack(kernels,format='csr');del kernels
    setup=time.perf_counter()-started
    values=np.empty((task.decisions+1,cells));indices=np.empty((task.decisions,cells),int)
    parabolic=np.empty_like(indices,dtype=float)
    values[-1]=task.terminal_weight*(grid-task.reference(task.horizon))**2
    base=moments[:,:,2]+task.effort_weight*aa[:,None]**2*moments[:,:,0]
    for j in range(task.decisions-1,-1,-1):
        r=task.reference_values[j]
        q=base-2*r*moments[:,:,1]+r*r*moments[:,:,0]+(stack@values[j+1]).reshape(actions,cells)
        indices[j]=np.argmin(q,axis=0)
        values[j]=q[indices[j],np.arange(cells)]
        parabolic[j]=parabolic_action_table(q,aa)
    policy=GridPolicy(task,grid,aa,indices,values)
    policy.parabolic_action_table=parabolic
    deployed=InterpolatedActionPolicy(policy,actions=81,parabolic=True)
    metadata={'method':method,'cells':cells,'optimization_actions':actions,'substeps':substeps,'bound':bound,
              'build_seconds':time.perf_counter()-started,'operator_seconds':setup,
              'transition_nnz':int(stack.nnz),'boundary':'numerical truncation, not physical reflection'}
    return deployed,{'grid':grid,'actions':aa,'stack':stack,'moments':moments,'values':values},metadata


def evaluate_on_reference(task,policy,ref):
    grid,aa,moments=ref['grid'],ref['actions'],ref['moments'];n=len(grid)
    if len(aa)!=81:raise ValueError('Evaluation uses the common81 actions')
    mid=(aa[1:]+aa[:-1])/2
    selected=np.array([np.searchsorted(mid,policy.action(j,grid)) for j in range(task.decisions)])
    values=task.terminal_weight*(grid-task.reference(task.horizon))**2
    base=moments[:,:,2]+task.effort_weight*aa[:,None]**2*moments[:,:,0]
    for j in range(task.decisions-1,-1,-1):
        r=task.reference_values[j];a=selected[j]
        cost=(base-2*r*moments[:,:,1]+r*r*moments[:,:,0])[a,np.arange(n)]
        values=cost+ref['stack'][a*n+np.arange(n)]@values
    return float(np.interp(0.,grid,values))


class PPolicy:
    def __init__(self,task,gain,compensation):self.task,self.gain,self.compensation=task,gain,compensation
    def action(self,j,x):
        t=self.task;r=t.reference_values[j]
        u=np.clip(self.gain*(r-x)+t.gamma*r+self.compensation*t.kappa*np.sign(r),-t.action_limit,t.action_limit)
        aa=np.linspace(-t.action_limit,t.action_limit,81)
        return aa[np.searchsorted((aa[1:]+aa[:-1])/2,u)]


def save_policy(policy,path):
    p=policy.base_policy
    np.savez_compressed(path,grid=p.grid,table=policy.table,task=json.dumps(asdict(p.task)),
                        action_grid=policy.action_grid)


class LoadedPolicy:
    def __init__(self,path,task):
        d=np.load(path,allow_pickle=False);self.grid=d['grid'];self.table=d['table'];self.aa=d['action_grid'];self.task=task
        self.mid=(self.aa[1:]+self.aa[:-1])/2
    def action(self,j,x):
        return self.aa[np.searchsorted(self.mid,np.interp(x,self.grid,self.table[j]))]


def rollout(task,policies,paths=256,substeps=20,seed=91237,pulse=None,colored_residual=None):
    """Shared-path implicit simulation; action held for the full20ms clock.

    Commands are converted to volts before adding the archived disturbance
    channel, then total voltage is clipped to documented +/-10V. The pulse
    channel is treated as voltage here, matching archive Simulink wiring.
    """
    rng=np.random.default_rng(seed);h=task.delta/substeps
    x=np.zeros((len(policies),paths));cost=np.zeros_like(x);tracking=np.zeros_like(x);effort=np.zeros_like(x)
    maxabs=np.zeros(len(policies));saturation=np.zeros(len(policies));probe=[]
    for j in range(task.decisions):
        if colored_residual is None:
            # Same underlying Brownian increments across20/40/80-step audits.
            fine=max(80,substeps)
            if fine % substeps: fine=substeps
            dw=rng.standard_normal((fine,paths))*np.sqrt(task.delta/fine)
            increments=dw.reshape(substeps,fine//substeps,paths).sum(axis=1)
        u=np.array([p.action(j,x[k]) for k,p in enumerate(policies)])
        command=(task.mass*task.velocity_scale*u+task.force_offset)/task.drive_gain
        if np.max(np.abs(command))>10+1e-10:raise AssertionError('Actuator command limit')
        r=task.reference_values[j]
        for k in range(substeps):
            now=j*task.delta+k*h
            pulse_v=0. if pulse is None else pulse[min(int(round(now/.001)),len(pulse)-1)]
            total=np.clip(command+pulse_v,-10,10)
            effective=(task.drive_gain*total-task.force_offset)/(task.mass*task.velocity_scale)
            noise=(task.sigma*increments[k] if colored_residual is None else
                   h*colored_residual[min(int(round(now/.001)),len(colored_residual)-1)]/task.velocity_scale)
            z=x+h*effective+noise
            y=np.sign(z)*np.maximum(np.abs(z)-h*task.kappa,0)/(1+h*task.gamma)
            err=.5*((x-r)**2+(y-r)**2)
            tracking+=h*err;effort+=h*command**2
            cost+=h*(err+task.effort_weight*u*u)
            x=y
            maxabs=np.maximum(maxabs,np.max(np.abs(x),axis=1))
            saturation+=np.mean(np.abs(total)>=10-1e-8,axis=1)/task.decisions/substeps
        if j%5==0:probe.append([j*task.delta,*np.mean(x,axis=1)])
    cost+=task.terminal_weight*(x-task.reference(task.horizon))**2
    rows=[]
    for k in range(len(policies)):
        rows.append({'mean_cost':float(np.mean(cost[k])),'cost_se':float(np.std(cost[k],ddof=1)/np.sqrt(paths)) if paths>1 else 0.,
             'velocity_rmse_m_s':float(task.velocity_scale*np.sqrt(np.mean(tracking[k])/task.horizon)),
             'command_rms_V':float(np.sqrt(np.mean(effort[k])/task.horizon)),
             'max_abs_velocity_m_s':float(maxabs[k]*task.velocity_scale),'saturation_fraction':float(saturation[k])})
    return rows,cost,np.array(probe)
