"""Small shared utilities; no dependency on saved results."""
import gc
import json
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import norm
from threadpoolctl import threadpool_info


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def stats(values, z=1.959963984540054):
    values = np.asarray(values)
    mean = float(values.mean())
    se = float(values.std(ddof=1) / np.sqrt(values.size))
    return dict(mean=mean, se=se, lower=mean-z*se, upper=mean+z*se)


def comparisons(costs, reference=0, margin=.01, conditions=4, tested=None):
    """Rows are independent trajectories; columns are fixed policies."""
    z = float(norm.ppf(1-.05/conditions))
    baseline = costs[:, reference]
    if tested is None:
        tested = [k for k in range(costs.shape[1]) if k != reference]
    rows = []
    for k in range(costs.shape[1]):
        low = stats(costs[:, k]-(1-margin)*baseline, z)
        high = stats(costs[:, k]-(1+margin)*baseline, z)
        row = dict(policy_index=k, cost=stats(costs[:, k]),
                   difference=stats(costs[:, k]-baseline),
                   relative_percent=100*float((costs[:, k]-baseline).mean()/baseline.mean()))
        if k in tested:
            row.update(lower_contrast=low, upper_contrast=high,
                       equivalent=low['lower'] > 0 and high['upper'] < 0)
        rows.append(row)
    return dict(margin=margin, critical_z=z, rows=rows)


def peak_rss_bytes():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == 'darwin' else rss*1024)


def environment():
    cpu = platform.processor()
    if sys.platform == 'darwin':
        try:
            cpu = subprocess.check_output(
                ['/usr/sbin/sysctl', '-n', 'machdep.cpu.brand_string'],
                text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            cpu = f'{platform.machine()} (CPU model unavailable)'
    elif Path('/proc/cpuinfo').exists():
        cpu = next((line.split(':', 1)[1].strip()
                    for line in Path('/proc/cpuinfo').read_text().splitlines()
                    if line.startswith('model name')), cpu)
    return dict(created_utc=now(), python=sys.version, platform=platform.platform(),
                cpu=cpu, numpy=np.__version__, scipy=scipy.__version__,
                threadpools=threadpool_info())


def timed_builds(builders, repeats, seed):
    """Untimed warmup, then interleaved fresh builds in one serial process.

    Each builder returns (policy, metadata). Disk I/O and evaluation are excluded.
    """
    names = list(builders)
    for name in names:
        warm = builders[name]()
        del warm
        gc.collect()
    rng = np.random.default_rng(seed)
    policies, rows = {}, []
    for repetition in range(repeats):
        for i in rng.permutation(len(names)):
            name = names[i]
            policies.pop(name, None)
            gc.collect()
            start = time.perf_counter()
            policy, metadata = builders[name]()
            elapsed = time.perf_counter()-start
            policies[name] = policy
            rows.append(dict(method=name, repetition=repetition,
                             seconds=elapsed, metadata=metadata))
            print(f'Build {name}, repeat {repetition+1}: {elapsed:.3f} s', flush=True)
    medians = {name: float(np.median([r['seconds'] for r in rows
                                    if r['method'] == name])) for name in names}
    return [policies[name] for name in names], dict(
        repetitions=repeats, order_seed=seed, raw=rows, median_seconds=medians,
        protocol='One untimed warmup per method; fresh interleaved serial builds; one BLAS thread.')
