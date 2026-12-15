"""Stationary laws, heat propagation, and interpolation diagnostics."""
import os
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_name] = '1'
from collections import Counter
from dataclasses import asdict
import json

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.sparse import eye
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from svi_control.coupled import (CoupledTask, barycentric_weights,
    simplex_grid, proximal_kernel, prox, fold_triangle)
from svi_control.coupled_fusion_svi import fusion_barycentric_weights, fusion_kernel
from .kernels import continuous_moments

OUT = None


def write(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/name).write_text(json.dumps(value, indent=2)+'\n')


def triangles(index, aligned):
    n = len(index)
    result = []
    for i in range(n-1):
        for j in range(n-1-i):
            a, b, c = index[i,j], index[i+1,j], index[i,j+1]
            if i+j == n-2:
                result.append((a,b,c))
            elif aligned and i == j:
                d = index[i+1,j+1]
                result.extend(((a,b,d),(a,d,c)))
            else:
                d = index[i+1,j+1]
                result.extend(((a,b,c),(d,c,b)))
    return np.asarray(result, dtype=np.int64)


def geometry():
    rng = np.random.default_rng(11302201)
    rows = []
    for n in (17,33,65):
        points, index = simplex_grid(n)
        u = rng.random((20000,2)); u[u.sum(axis=1)>1] = 1-u[u.sum(axis=1)>1]
        t = np.linspace(0,1,1001)
        tests = np.concatenate((u, points, np.column_stack((t,1-t)),
                                np.column_stack((t/2,t/2))))
        for name, fn, aligned in [('descending',barycentric_weights,False),
                                   ('fusion_aligned',fusion_barycentric_weights,True)]:
            indices, weights = fn(tests,index)
            reconstructed = np.sum(points[indices]*weights[...,None],axis=1)
            tri = triangles(index,aligned)
            v1=points[tri[:,1]]-points[tri[:,0]]
            v2=points[tri[:,2]]-points[tri[:,0]]
            area=.5*np.abs(v1[:,0]*v2[:,1]-v1[:,1]*v2[:,0])
            edges=Counter(tuple(sorted((a,b))) for a,b,c in tri for a,b in ((a,b),(b,c),(c,a)))
            boundary=[edge for edge,count in edges.items() if count==1]
            boundary_valid=all(np.allclose(points[list(edge),0],0) or
                np.allclose(points[list(edge),1],0) or
                np.allclose(points[list(edge)].sum(axis=1),1) for edge in boundary)
            on_line=np.column_stack((t/2,t/2))
            ii,ww=fn(on_line,index)
            gap=points[ii,0]-points[ii,1]
            max_var=float(np.max(np.sum(ww*gap*gap,axis=1)))
            row=dict(n=n,triangulation=name,node_count=len(points),triangle_count=len(tri),
                total_area=float(area.sum()),minimum_area=float(area.min()),
                boundary_edges=len(boundary),maximum_edge_multiplicity=max(edges.values()),
                boundary_edges_on_physical_boundary=boundary_valid,
                affine_max_error=float(np.max(np.abs(reconstructed-tests))),
                weight_sum_max_error=float(np.max(np.abs(weights.sum(axis=1)-1))),
                minimum_weight=float(weights.min()),fusion_line_max_gap_second_moment=max_var)
            assert boundary_valid and max(edges.values())==2
            assert abs(area.sum()-.5)<1e-13 and row['affine_max_error']<1e-13
            assert row['minimum_weight']>=0 and np.all(area>0)
            if aligned: assert max_var<1e-25
            rows.append(row)
    # The stated exact formula is checked within a complete interior square.
    points,index=simplex_grid(33);spacing=1/32;t=np.linspace(0,1,1001)
    states=np.column_stack(((4+t)*spacing,(4+t)*spacing))
    ii,ww=barycentric_weights(states,index)
    gap=points[ii,0]-points[ii,1]
    calculated=np.sum(ww*gap*gap,axis=1)
    expected=2*spacing**2*np.minimum(t,1-t)
    write('geometry.json',dict(rows=rows,fusion_formula_max_error=float(np.max(np.abs(calculated-expected)))))


def stationary(P, points):
    """Unique closed-class stationary law; inspect graph, then solve directly."""
    P=P.copy();P.eliminate_zeros()
    count,labels=connected_components(P,directed=True,connection='strong')
    closed=np.ones(count,dtype=bool)
    source,dest=P.nonzero()
    cross=labels[source]!=labels[dest]
    closed[labels[source[cross]]]=False
    classes=np.flatnonzero(closed)
    assert len(classes)==1, 'No unambiguous unique stationary law for this kernel'
    selected=np.flatnonzero(labels==classes[0])
    B=P[selected,:][:,selected]
    system=(B.T-eye(len(selected))).tolil();system[0,:]=1.
    rhs=np.zeros(len(selected));rhs[0]=1.
    raw=spsolve(system.tocsr(),rhs)
    mass=np.zeros(len(points));mass[selected]=raw
    assert mass.min()>-1e-10
    mass=np.maximum(mass,0);mass/=mass.sum()
    s=points.sum(axis=1);d=points[:,0]-points[:,1]
    residual=float(np.abs(mass@P-mass).sum())
    assert residual<1e-10
    return mass,dict(strong_components=int(count),closed_classes=int(len(classes)),
        closed_class_size=len(selected),transient_states=len(points)-len(selected),
        stationarity_l1=residual,raw_minimum_mass=float(raw.min()),
        normalization_error=float(abs(mass.sum()-1)),
        moments=[float(mass@s),float(mass@(d*d)),float(mass@(s*s))],
        row_sum_error=float(np.max(np.abs(np.asarray(P.sum(axis=1)).ravel()-1))),
        solver='Sparse direct normalized stationary equations on the unique closed class; acceptance residual <1e-10, no iterative stopping criterion.')


def fixed_action():
    task=CoupledTask(kappa=.4,sigma=.35);action=np.array([.1,.1])
    refs=[continuous_moments(task,action,q) for q in (120,240,480)]
    reference=np.asarray(refs[-1])
    rows=[];masses={}
    configurations=[]
    for n in (17,33):
        for method in ('proximal_euler','reflected_split'):
            for m in (1,4,16):
                configurations.append((n,.1/m,11,method,'descending','historical'))
    for n,h in ((17,.025),(33,.0125),(65,.00625)):
        for method in ('proximal_euler','reflected_split'):
            for tri in ('descending','fusion_aligned'):
                configurations.append((n,h,11,method,tri,'joint_refinement'))
    for q in (21,31):
        for method in ('proximal_euler','reflected_split'):
            for tri in ('descending','fusion_aligned'):
                configurations.append((65,.00625,q,method,tri,'fine_quadrature'))
    cache={}
    for n,h,q,method,tri,purpose in configurations:
        key=(n,h,q,method,tri)
        if key not in cache:
            pts,index=simplex_grid(n)
            kernel=proximal_kernel if tri=='descending' else fusion_kernel
            P,_=kernel(task,pts,index,action,h,q,method)
            mass,details=stationary(P,pts)
            row=dict(n=n,h=h,quadrature=q,method=method,triangulation=tri,
                cell_diameter_squared_over_h=2/(n-1)**2/h,**details)
            row['absolute_errors']=np.abs(np.asarray(row['moments'])-reference).tolist()
            row['relative_errors_percent']=(100*np.abs(np.asarray(row['moments'])-reference)/np.abs(reference)).tolist()
            cache[key]=row
            masses[f'n{n}_h{h}_q{q}_{method}_{tri}']=mass
        row=dict(cache[key],purpose=purpose)
        rows.append(row)
        print('stationary',n,h,q,method,tri,purpose,flush=True)
    write('stationary.json',dict(task=asdict(task),action=action.tolist(),
        continuous_moment_order=['E[s]','E[d^2]','E[s^2]'],
        reference_quadrature_orders=[120,240,480],continuous_moments=refs,
        reference_stabilization_max_difference=float(np.max(np.abs(np.diff(refs,axis=0)))),
        rows=rows))
    np.savez_compressed(OUT/'stationary_masses.npz',**masses)


def heat_refinement():
    task=CoupledTask(gamma=0,kappa=0,sigma=.35,horizon=.4,delta=.1)
    x=np.array([.25,.125]);T=.4
    value0=np.array([np.cos(2*np.pi*x).sum(),np.cos(np.pi*x).prod()])
    eigenvalues=np.array([2*np.pi**2*task.sigma**2,np.pi**2*task.sigma**2])
    exact=value0*np.exp(-eigenvalues*T)
    rows=[]
    configs=[(17,.025,11),(33,.0125,11),(65,.00625,11),(65,.00625,21),(65,.00625,31)]
    for n,h,q in configs:
        pts,index=simplex_grid(n)
        initial=index[int(round(x[0]*(n-1))),int(round(x[1]*(n-1)))]
        f=np.column_stack((np.cos(2*np.pi*pts).sum(axis=1),np.cos(np.pi*pts).prod(axis=1)))
        for tri,kernel in [('descending',proximal_kernel),('fusion_aligned',fusion_kernel)]:
            P,_=kernel(task,pts,index,np.zeros(2),h,q,'reflected_split')
            value=f.copy()
            for step in range(round(T/h)):value=P@value
            estimate=value[initial]
            rows.append(dict(n=n,h=h,quadrature=q,triangulation=tri,
                steps=round(T/h),cell_diameter_squared_over_h=2/(n-1)**2/h,
                exact=exact.tolist(),estimate=estimate.tolist(),
                absolute_errors=np.abs(estimate-exact).tolist(),
                relative_errors_percent=(100*np.abs(estimate-exact)/np.abs(exact)).tolist()))
    write('heat_refinement.json',dict(task=asdict(task),initial_state=x.tolist(),
        modes=['cos(2*pi*x1)+cos(2*pi*x2)','cos(pi*x1)*cos(pi*x2)'],
        reference='Exact Neumann heat eigenfunction expectation on the triangle; no controller optimization.',rows=rows))


def raw_and_remapped(task,point,index,action,h,q,method,fn):
    nodes,w=hermgauss(q)
    z=np.stack(np.meshgrid(nodes,nodes,indexing='ij'),axis=-1).reshape(-1,2)*np.sqrt(2)
    weight=np.outer(w,w).ravel()/np.pi;weight/=weight.sum()
    if method=='proximal_euler':raw=prox(point+h*action+task.sigma*np.sqrt(h)*z,h,task)
    else:
        drift=prox(point+.5*h*action,.5*h,task)
        heat=fold_triangle(drift+task.sigma*np.sqrt(h)*z,task.cap)
        raw=prox(heat+.5*h*action,.5*h,task)
    pts,_=simplex_grid(len(index),task.cap)
    indices,weights=fn(raw,index,task.cap)
    diff=pts[indices]-raw[:,None,:]
    covariance=np.einsum('r,ri,rij,rik->jk',weight,weights,diff,diff)
    rawmean=weight@raw
    mappedmean=np.einsum('r,ri,rij->j',weight,weights,pts[indices])
    rawgap=raw[:,0]-raw[:,1]
    nodegap=pts[indices,0]-pts[indices,1]
    return dict(raw_mean=rawmean.tolist(),remapped_mean=mappedmean.tolist(),
        raw_gap_second_moment=float(weight@(rawgap**2)),
        remapped_gap_second_moment=float(np.sum(weight[:,None]*weights*nodegap**2)),
        added_covariance=covariance.tolist(),added_trace=float(np.trace(covariance)),
        raw_fused_quadrature_mass=float(weight[np.abs(rawgap)<1e-14].sum()),
        mean_preservation_error=float(np.max(np.abs(rawmean-mappedmean))))


def variance_scaling():
    # One-dimensional infinite uniform mesh, fixed finite positive GH rule.
    q=11;nodes,w=hermgauss(q);xi=np.sqrt(2)*nodes;w=w/np.sqrt(np.pi)
    spacing=.05;sigma=.35;rows=[]
    for h in (1e-4,1e-5,1e-6,1e-7):
        z=sigma*np.sqrt(h)*xi
        lower=np.floor(z/spacing)*spacing;fraction=(z-lower)/spacing
        second=float(w@((1-fraction)*lower**2+fraction*(lower+spacing)**2))
        predicted=float(spacing*sigma*np.sqrt(h)*(w@np.abs(xi)))
        rows.append(dict(h=h,raw_second_moment=float(w@(z*z)),remapped_second_moment=second,
            remapped_variance_rate=second/h,predicted_small_step_second_moment=predicted,
            relative_formula_error=abs(second/predicted-1)))
    write('variance_scaling.json',dict(spacing=spacing,sigma=sigma,quadrature=q,
        gaussian_absolute_moment=float(np.sqrt(2/np.pi)),quadrature_absolute_moment=float(w@np.abs(xi)),rows=rows))

