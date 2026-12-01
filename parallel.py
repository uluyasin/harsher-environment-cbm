"""Run independent tasks sequentially or in a process pool; results keep the input order."""
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed


def default_jobs():
    """Number of worker processes used when --jobs is not given: all logical CPUs."""
    return os.cpu_count() or 1


def run_tasks(func, items, jobs=1, label="tasks", every=None):
    """Apply ``func`` to every item; with jobs > 1 the items are processed in a process pool.

    ``func`` must be importable by worker processes (it is defined in ``cbmlimits.tasks``).
    Every task is deterministic, so the results do not depend on ``jobs``.
    """
    items = list(items)
    n = len(items)
    every = every or max(1, n // 10)
    t0 = time.perf_counter()
    out = [None] * n

    def progress(k):
        if k % every == 0 or k == n:
            print(f"  {label}: {k}/{n} done ({time.perf_counter() - t0:.0f} s)", flush=True)

    if jobs is None or jobs <= 1 or n <= 1:
        for k, item in enumerate(items):
            out[k] = func(item)
            progress(k + 1)
    else:
        with ProcessPoolExecutor(max_workers=min(jobs, n)) as ex:
            futures = {ex.submit(func, item): k for k, item in enumerate(items)}
            for done, fut in enumerate(as_completed(futures), 1):
                out[futures[fut]] = fut.result()
                progress(done)
    return out
