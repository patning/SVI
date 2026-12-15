"""Small structural checks, independent formulas and pre-remapping diagnostics."""
import json
from itertools import combinations
from pathlib import Path
import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss

from svi_control.coupled import (CoupledTask, prox, fold_triangle, simplex_grid,
    proximal_kernel, build_svi_operators)
from svi_control.coupled_aligned_fv import aligned_generator



def active_projection(target, cap):
    # Independent enumeration of all line/vertex active sets in the s,d plane.
    a = np.array([[0., -1.], [-1., 1.], [1., 0.]])
    b = np.array([0., 0., cap])
    candidates = []
    for count in range(3):
        for chosen in combinations(range(3), count):
            if count:
                ac = a[list(chosen)]
                multipliers = np.linalg.solve(ac @ ac.T, ac @ target-b[list(chosen)])
                point = target-ac.T @ multipliers
                if multipliers.min() < -1e-11:
                    continue
            else:
                point = target.copy()
            if np.max(a @ point-b) <= 1e-11:
                candidates.append(point)
    return min(candidates, key=lambda p: np.sum((p-target)**2))


def run(output):
    OUT = Path(output); OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(6241)
    result = {'seed': 6241, 'scope': 'Structural diagnostics; not a policy-error certificate.'}
    max_prox = 0.
    for gamma, kappa in [(0., 0.), (.4, 0.), (0., 4.), (.4, 4.)]:
        task = CoupledTask(gamma=gamma, kappa=kappa)
        for h in [.001, .025, .3]:
            z = np.vstack((rng.uniform(-2, 3, (80, 2)), [[0, 0], [3, 3], [-2, -2], [1, 0]]))
            closed = prox(z, h, task)
            other = []
            for zi in z:
                target = np.array([zi.sum(), abs(zi[0]-zi[1])-2*h*kappa])/(1+h*gamma)
                s, d = active_projection(target, task.cap)
                sign = np.sign(zi[0]-zi[1])
                other.append([(s+sign*d)/2, (s-sign*d)/2])
            max_prox = max(max_prox, float(np.max(np.abs(closed-other))))
    assert max_prox < 1e-12
    result['prox_independent_active_set_max_coordinate_error'] = max_prox

    points = np.array([[0, 0], [1, 0], [.4, .4], [.1, .7]])
    sigma, h = .45, .2
    nodes, weights = hermgauss(32)
    normals = np.stack(np.meshgrid(nodes, nodes, indexing='ij'), axis=-1).reshape(-1, 2)*np.sqrt(2)
    prob = np.outer(weights, weights).ravel()/np.pi
    folded = fold_triangle(points[:, None, :]+sigma*np.sqrt(h)*normals)
    eigenfunctions = [lambda x: np.cos(np.pi*x[..., 0])-np.cos(np.pi*x[..., 1]),
        lambda x: np.cos(np.pi*x[..., 0])*np.cos(np.pi*x[..., 1]),
        lambda x: np.cos(2*np.pi*x[..., 0])+np.cos(2*np.pi*x[..., 1])]
    errors = []
    for frequency, f in zip([1, 2, 4], eigenfunctions):
        exact = np.exp(-.5*sigma*sigma*h*frequency*np.pi**2)*f(points)
        errors.append(float(np.max(np.abs(f(folded) @ prob-exact))))
    assert max(errors) < 1e-12
    result['folded_heat_spectral'] = {'quadrature_per_axis': 32, 'points': points.tolist(),
        'sigma': sigma, 'time': h, 'eigenvalues_over_pi_squared': [1, 2, 4], 'max_errors': errors}

    contract = []
    for h in [.1, .025, .00625]:
        task = CoupledTask(gamma=.4, kappa=4)
        x = rng.dirichlet(np.ones(3), 2000)[:, :2]
        y = rng.dirichlet(np.ones(3), 2000)[:, :2]
        noise = task.sigma*np.sqrt(h)*rng.normal(size=x.shape)
        a = np.array([2., -2.])
        for method in ['proximal', 'split']:
            if method == 'proximal':
                f = lambda z: prox(z+h*a+noise, h, task)
                factor = 1/(1+h*task.gamma)
            else:
                f = lambda z: prox(fold_triangle(prox(z+h*a/2, h/2, task)+noise)+h*a/2, h/2, task)
                factor = 1/(1+h*task.gamma/2)**2
            slack = np.linalg.norm(f(x)-f(y), axis=1)-factor*np.linalg.norm(x-y, axis=1)
            assert slack.max() < 1e-12
            contract.append({'h': h, 'method': method, 'maximum_contraction_violation': float(slack.max())})
    result['synchronous_map_checks'] = contract

    task = CoupledTask(horizon=.4, discount_rate=.7, kappa=4)
    assembly = []
    for method, m in [('proximal_euler', 3), ('reflected_split', 5)]:
        p, index, actions, matrices, costs, meta = build_svi_operators(task, 7, m, 7, 0, method)
        max_reward = max_kernel = max_row = 0.
        for ai, action in enumerate(actions):
            micro, _ = proximal_kernel(task, p, index, action, task.delta/m, 7, method)
            power = np.eye(len(p))
            targets = [0, task.horizon/2]
            ell = np.column_stack([task.running_cost(p, action, t) for t in targets])
            q = np.exp(-task.discount_rate*task.delta/m)
            cost = task.delta/m/2*(ell+q*micro@ell)
            total = np.zeros_like(ell)
            for k in range(m):
                total += q**k*power@cost
                power = power@micro
            max_kernel = max(max_kernel, float(np.max(abs(power-matrices[ai].toarray()))))
            for j, t in enumerate(targets):
                max_reward = max(max_reward, float(np.max(abs(total[:, j]-costs[tuple(task.reference(t))][ai]))))
            max_row = max(max_row, float(np.max(abs(matrices[ai].sum(axis=1).A.ravel()-1))))
            assert matrices[ai].data.min() >= 0
        assert max(max_kernel, max_reward, max_row) < 1e-12
        assembly.append({'method': method, 'm': m, 'discount': .7, 'max_kernel_error_vs_direct_composition': max_kernel,
                        'max_reward_error_vs_direct_composition': max_reward, 'max_row_sum_error': max_row})
    result['nonbinary_composition'] = assembly

    # Continuous stationary moments by independent split-domain Gaussian quadrature.
    stationary_task = CoupledTask(kappa=4, gamma=.4, sigma=.25)
    z, w = leggauss(128)
    s = (z+1)/2
    t = (z+1)/2
    sm, tm = np.meshgrid(s, t, indexing='ij')
    d = sm*tm
    measure = np.outer(w/2, w/2)*sm
    density = np.exp(-(.5*stationary_task.gamma*(sm*sm+d*d)+2*stationary_task.kappa*d)/stationary_task.sigma**2)
    mass = measure*density
    norm = mass.sum()
    exact_moments = np.array([(mass*sm/2).sum(), (mass*(sm*sm+d*d)/2).sum()])/norm
    stationary = []
    for n in [17, 33, 65]:
        generator, masses, geom = aligned_generator(stationary_task, n, [0, 0])
        x = geom.points
        moments = np.array([masses@x[:, 0], masses@np.sum(x*x, axis=1)])
        flux = generator.multiply(masses[:, None])
        difference = flux-flux.T
        balance = float(np.max(abs(difference.data), initial=0))
        row_error = float(np.max(abs(generator.sum(axis=1).A.ravel())))
        assert balance < 1e-10 and row_error < 1e-9
        stationary.append({'n': n, 'active_states': len(x), 'transformed_cell_volume_sum': float(geom.volumes.sum()),
            'maximum_detailed_balance_residual': balance, 'maximum_generator_row_error': row_error,
            'mean_x1': float(moments[0]), 'mean_norm_squared': float(moments[1]),
            'absolute_moment_errors': abs(moments-exact_moments).tolist()})
    result['stationary_fv_check'] = {'action': [0, 0], 'gamma': .4, 'kappa': 4, 'sigma': .25,
        'continuous_mean_x1': float(exact_moments[0]), 'continuous_mean_norm_squared': float(exact_moments[1]),
        'quadrature_order_per_axis_on_half_wedge': 128, 'rows': stationary}

    # Fixed physical terminal time, pre-remapping states: atom and band distinction.
    count, fine_steps, horizon = 20000, 64, .1
    increments = rng.normal(size=(fine_steps, count, 2))*np.sqrt(horizon/fine_steps)
    task = stationary_task
    terminal_states = []
    atoms = []
    for m in [1, 4, 16, 64]:
        h = horizon/m
        blocks = increments.reshape(m, fine_steps//m, count, 2).sum(axis=1)
        state = np.full((count, 2), .5)
        for inc in blocks:
            state = prox(state+task.sigma*inc, h, task)
        terminal_states.append(state)
        metrics = {
            'diagonal_atom': state[:, 0] == state[:, 1],
            'capacity_atom_with_1e_minus_13_roundoff_tolerance': abs(state.sum(axis=1)-1) <= 1e-13,
            'diagonal_band_width_0_01': abs(state[:, 0]-state[:, 1]) <= .01,
            'capacity_band_width_0_01': state.sum(axis=1) >= .99,
        }
        atoms.append({'m': m, 'h': h, **{key: {'probability': float(v.mean()),
            'binomial_se': float(v.std(ddof=1)/np.sqrt(count))} for key, v in metrics.items()}})
    result['pre_remapping_atom_diagnostic'] = {'paths': count, 'terminal_time': horizon,
        'initial_state': [.5, .5], 'action': [0, 0], 'coupled_finest_steps': fine_steps, 'rows': atoms,
        'scope': 'Pre-remapping proximal time discretization. Bands are not atoms; no continuous-transition error bound.'}
    np.savez_compressed(OUT/'theory_atom_terminal_states.npz', states=np.stack(terminal_states), substeps=[1, 4, 16, 64])
    (OUT/'theory_checks.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'prox_error': max_prox, 'spectral_max_error': max(errors), 'checks': 'passed',
        'atom_probabilities': [r['diagonal_atom']['probability'] for r in atoms]}, indent=2))


