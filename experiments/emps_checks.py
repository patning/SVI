"""Supplementary EMPS rollout and finite-volume evaluator refinements."""
from pathlib import Path
import time
import numpy as np
from scipy.sparse import vstack
from scipy.stats import norm
from svi_control.model import GridConfig
from svi_control.fast_finite_volume import build_operators
from svi_control.finite_volume import finite_volume_generator
from .common import write_json, stats, peak_rss_bytes
METHODS = ('prox', 'split', 'fv')

def refined_rollout(task, policies, output, paths=512):
    OUT = Path(output); OUT.mkdir(parents=True, exist_ok=True)
    write = lambda name, data: write_json(OUT/name, data)
    start=time.perf_counter()
    levels=(80,160);x=np.zeros((2,3,paths));tracking=np.zeros_like(x);effort=np.zeros_like(x);total=np.zeros_like(x)
    intervals=np.zeros((2,task.decisions,3,2));states=np.zeros((2,task.decisions+1,3,2))
    maxabs=np.zeros((2,3));rng=np.random.default_rng(9191);bridge=np.random.default_rng(20261130)
    for j in range(task.decisions):
        parent=rng.standard_normal((80,paths))*np.sqrt(task.delta/80)
        residual=bridge.standard_normal((80,paths))*np.sqrt(task.delta/80)/2
        children=np.stack((parent/2+residual,parent/2-residual),axis=1).reshape(160,paths)
        for level,(steps,increments) in enumerate(zip(levels,(parent,children))):
            h=task.delta/steps;u=np.array([p.action(j,x[level,k]) for k,p in enumerate(policies)])
            command=(task.mass*task.velocity_scale*u+task.force_offset)/task.drive_gain
            assert np.max(np.abs(command))<10+1e-10
            effective=(task.drive_gain*np.clip(command,-10,10)-task.force_offset)/(task.mass*task.velocity_scale)
            r=task.reference_values[j];local=np.zeros((3,paths))
            for k in range(steps):
                z=x[level]+h*effective+task.sigma*increments[k]
                y=np.sign(z)*np.maximum(np.abs(z)-h*task.kappa,0)/(1+h*task.gamma)
                loss=h*.5*((x[level]-r)**2+(y-r)**2)
                tracking[level]+=loss;local+=loss
                effort[level]+=h*task.effort_weight*u*u
                # Keep the same summation order as the coarser paired evaluator.
                total[level]+=h*(.5*((x[level]-r)**2+(y-r)**2)+task.effort_weight*u*u)
                x[level]=y;maxabs[level]=np.maximum(maxabs[level],np.max(np.abs(y),axis=1))
            intervals[level,j,:,0]=np.mean(local,axis=1)
            intervals[level,j,:,1]=task.delta*task.effort_weight*np.mean(u*u,axis=1)
            states[level,j+1,:,0]=np.mean(x[level],axis=1)
            states[level,j+1,:,1]=np.mean(x[level]**2,axis=1)
        if j%250==0:print('Rollout interval',j,flush=True)
    terminal=task.terminal_weight*(x-task.reference(task.horizon))**2
    total+=terminal
    components=np.stack((tracking,effort,terminal),axis=-1)
    assert np.max(np.abs(components.sum(axis=-1)-total))<1e-14
    rows=[];z=float(norm.ppf(1-.05/4))
    for l,steps in enumerate(levels):
        for k,m in enumerate(METHODS):
            row={'steps':steps,'method':m,'cost':stats(total[l,k]),
                 'components':{name:stats(components[l,k,:,i]) for i,name in enumerate(('tracking','effort','terminal'))},
                 'max_abs_state':float(maxabs[l,k]),'difference_vs_fv':stats(total[l,k]-total[l,2]),
                 'relative_mean_difference_percent':float(100*(total[l,k].mean()/total[l,2].mean()-1))}
            if k<2:
                lo=stats(total[l,k]-.99*total[l,2],z);hi=stats(total[l,k]-1.01*total[l,2],z)
                row.update({'Dminus':lo,'Dplus':hi,'equivalence_established':lo['lower']>0 and hi['upper']<0})
            rows.append(row)
    changes=[{'method':m,'cost_change':stats(total[1,k]-total[0,k]),
              'paired_difference_change_vs_fv':stats((total[1,k]-total[1,2])-(total[0,k]-total[0,2]))}
             for k,m in enumerate(METHODS)]
    np.savez_compressed(OUT/'rollout_components.npz',cost=total,components=components,
        interval_components=intervals,decision_moments=states,levels=levels,methods=METHODS)
    write('rollout.json',{'rows':rows,'refinement_changes':changes,
        'seconds':time.perf_counter()-start,'peak_rss_bytes':peak_rss_bytes(),
        'paths':paths,'paired_critical_z':z,'scope':'Descriptive follow-up, same original per-resolution four-condition convention; no continuous-model certificate.'})
    print('EMPS refined rollout:', [(r['steps'],r['method'],r['cost']['mean']) for r in rows],flush=True)


def fv(task, policies, output, bound, cells):
    OUT = Path(output); OUT.mkdir(parents=True, exist_ok=True)
    write = lambda name, data: write_json(OUT/name, data)
    start=time.perf_counter();config=GridConfig(bound,cells,81)
    grid,actions,kernels,moments,audit=build_operators(task,config)
    stack=vstack(kernels,format='csr');del kernels
    setup=time.perf_counter()-start
    mass=np.zeros((3,cells));i=int(np.searchsorted(grid,0.,side='right')-1)
    if i==cells-1:mass[:,i]=1
    else:
        fraction=-grid[i]/(grid[i+1]-grid[i]);mass[:,i]=1-fraction;mass[:,i+1]=fraction
    interval_components=np.zeros((task.decisions,3,2));states=np.zeros((task.decisions+1,3,2));outside=np.zeros(3)
    removed=np.zeros(3);mass_errors=np.zeros(3);mid=(actions[1:]+actions[:-1])/2
    for j in range(task.decisions):
        target=task.reference_values[j]
        for k,p in enumerate(policies):
            support=np.flatnonzero(mass[k]>0);weights=mass[k,support]
            a=np.searchsorted(mid,p.action(j,grid[support]))
            feat=moments[a,support]
            tracking=feat[:,2]-2*target*feat[:,1]+target*target*feat[:,0]
            effort=task.effort_weight*actions[a]**2*feat[:,0]
            interval_components[j,k]=[weights@tracking,weights@effort]
            mass[k]=stack[a*cells+support].T@weights
            tiny=mass[k]<1e-25;removed[k]+=float(mass[k,tiny].sum());mass[k,tiny]=0.
            mass_errors[k]=max(mass_errors[k],abs(float(mass[k].sum())+removed[k]-1))
            outside[k]=max(outside[k],float(mass[k,np.abs(grid)>1.5].sum()))
            states[j+1,k]=[mass[k]@grid,mass[k]@(grid*grid)]
        if j%400==0:print('FV',bound,cells,'interval',j,flush=True)
    terminal=mass@(task.terminal_weight*(grid-task.reference(task.horizon))**2)
    sums=interval_components.sum(axis=0);components=np.column_stack((sums,terminal))
    rows=[]
    maxcost=task.horizon*((bound+max(abs(v) for v in task.reference_values))**2+
        task.effort_weight*task.action_limit**2)+task.terminal_weight*(bound+abs(task.reference(task.horizon)))**2
    for k,m in enumerate(METHODS):
        row={'method':m,'cost':float(components[k].sum()),
             'components':dict(zip(('tracking','effort','terminal'),map(float,components[k]))),
             'removed_probability':float(removed[k]),'forward_removal_cost_bound':float(removed[k]*maxcost),
             'normalization_residual':float(mass_errors[k]),'max_mass_abs_x_over_1_5':float(outside[k])}
        row['difference_vs_fv']=float(components[k].sum()-components[2].sum())
        row['relative_mean_difference_percent']=float(100*(components[k].sum()/components[2].sum()-1))
        rows.append(row)
    name=f'fv_b{bound:g}_n{cells}'
    np.savez_compressed(OUT/(name+'.npz'),components=components,interval_components=interval_components,
        decision_moments=states,final_mass=mass,grid=grid,methods=METHODS)
    result={'bound':bound,'cells':cells,'spacing':2*bound/cells,'actions':81,'rows':rows,
        'operator_seconds':setup,'total_seconds':time.perf_counter()-start,'nonzeros':int(stack.nnz),
        'peak_rss_bytes':peak_rss_bytes(),'operator_audit':audit,
        'forward_error_scope':'Pruned mass bounded separately; original kernel truncation/compression metadata retained; no rounding/spatial-bias enclosure.'}
    write(name+'.json',result)
    print('EMPS FV evaluator:', bound, cells, [(r['method'],r['cost']) for r in rows],flush=True)


def diagnostics(task, output):
    OUT = Path(output); OUT.mkdir(parents=True, exist_ok=True)
    write = lambda name, data: write_json(OUT/name, data)
    ell=task.sigma**2/(2*task.kappa);rows=[]
    for cells in (801,1601,3201):
        config=GridConfig(2.,cells,81)
        for ai in (40,41,42,46,60):
            action=np.linspace(-task.action_limit,task.action_limit,81)[ai]
            x,q,stationary=finite_volume_generator(task,config,action)
            b=q@x;quadratic=q@(x*x)-2*x*b
            for location in (0.,.337,.674,1.):
                i=int(np.argmin(abs(x-location)))
                rows.append({'cells':cells,'spacing':4/cells,'action_index':ai,'action':float(action),
                    'requested_state':location,'node':float(x[i]),'discrete_drift':float(b[i]),
                    'off_cusp_analytic_drift':float(action-task.gamma*x[i]-task.kappa*np.sign(x[i])),
                    'discrete_quadratic_variation_rate':float(quadratic[i]),'target_diffusion_variance':task.sigma**2,
                    'qv_ratio_to_sigma_squared':float(quadratic[i]/task.sigma**2)})
    write('generator_diagnostic.json',{'cusp_length':ell,'sigma_squared':task.sigma**2,'rows':rows,
        'interpretation':'Fitted nearest-neighbor generator has state/action-dependent excess quadratic variation on unresolved drift-dominated edges; generator evidence is not by itself a complete causal decomposition of controller cost.'})
    print('Generator diagnostics saved.',flush=True)

