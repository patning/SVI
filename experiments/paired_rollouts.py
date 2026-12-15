"""Paired coupled rollouts with the paper's Brownian seeds and cost rule."""
import numpy as np
from svi_control.coupled import prox

def statistics(cost):
    mean = float(np.mean(cost))
    se = float(np.std(cost, ddof=1)/np.sqrt(len(cost)))
    return {"mean": mean, "standard_error": se, "confidence_interval_95": [mean-1.96*se, mean+1.96*se]}


def evaluate(policies, paths=4096, coarse_steps=128, seed=61031):
    task = policies[0].task
    rng = np.random.default_rng(seed)
    initial = rng.random((paths, 2))
    outside = initial.sum(axis=1) > 1
    initial[outside] = 1-initial[outside]
    initial *= task.cap
    states = [np.repeat(initial[:, None, :], len(policies), axis=1) for _ in range(2)]
    costs = [np.zeros((paths, len(policies))) for _ in range(2)]
    violations = [0., 0.]
    for j in range(task.decisions):
        normals = rng.standard_normal((2*coarse_steps, paths, 2))
        for level, count in enumerate((coarse_steps, 2*coarse_steps)):
            dt = task.delta/count
            increments = (normals.reshape(coarse_steps, 2, paths, 2).sum(axis=1)/np.sqrt(2)
                          if level == 0 else normals)
            x = states[level]
            actions = np.stack([p.action(j, x[:, k]) for k, p in enumerate(policies)], axis=1)
            stage_time = j*task.delta
            old_reward = task.running_cost(x, actions, stage_time)
            for step in range(count):
                x = prox(x+dt*actions+task.sigma*np.sqrt(dt)*increments[step, :, None, :], dt, task)
                new_reward = task.running_cost(x, actions, stage_time)
                discount = np.exp(-task.discount_rate*(stage_time+step*dt))
                costs[level] += .5*dt*discount*(old_reward+np.exp(-task.discount_rate*dt)*new_reward)
                old_reward = new_reward
                violations[level] = max(violations[level], float(np.maximum(-x, 0.).max()),
                                        float(np.maximum(x.sum(axis=-1)-task.cap, 0.).max()))
            states[level] = x
    output = {"paths": paths, "seed": seed, "levels": [],
              "evaluation": "joint implicit proximal Euler, common Brownian paths, trapezoid cost with held target",
              "limitations": "Both levels approximate the continuous SVI; Monte Carlo intervals exclude discretization bias."}
    for level, count in enumerate((coarse_steps, 2*coarse_steps)):
        costs[level] += np.exp(-task.discount_rate*task.horizon)*task.terminal_cost(states[level])
        output["levels"].append({"substeps_per_decision": count, "maximum_constraint_violation": violations[level],
                                  "costs": [statistics(costs[level][:, k]) for k in range(len(policies))],
                                  "paired_difference_vs_fv": [statistics(costs[level][:, k]-costs[level][:, 0])
                                                               for k in range(len(policies))]})
    output["refinement_changes"] = [statistics(costs[1][:, k]-costs[0][:, k]) for k in range(len(policies))]
    return output, np.stack(costs)

