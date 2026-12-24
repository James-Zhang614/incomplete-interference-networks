"""Assess the effect of two deterministic interpretations of the fold boundaries."""
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from adaptive import adaptive


def sensitivity(p,w):
    with ProcessPoolExecutor(max_workers=2) as pool:
        runs=[pool.submit(adaptive,p,w,rule=k) for k in ('nearest','reach')]
        return pd.concat([job.result() for job in runs],ignore_index=True)
