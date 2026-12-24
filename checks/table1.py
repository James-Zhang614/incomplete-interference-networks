"""Independent numerical check of the non-audit columns in Table 1.
Reconstructed from Section 6.2 and the supplement. Python 3.10+, NumPy.
"""
from math import log, sqrt
import numpy as np

LOG_CUTOFF = log(40)


def states(n, b):
    """Enumerate clean counts conditional on the shared sign, using binomial log masses."""
    m = n - b
    j = np.arange(m)
    logs = np.r_[0., np.cumsum(np.log((m - j[1:]) / j[1:]))]
    mass = np.exp(logs - logs.max())
    mass /= mass.sum()
    for sign in (-1, 1):
        positive = j + int(sign > 0)
        clean = np.stack([m - positive, positive])
        scores = np.array([-.38, .38, .70*sign - .04, .70*sign + .04])
        counts = np.vstack([clean, np.full((2, m), b//2)])
        yield mass/2, scores, counts


def lower(values, counts, reads=1, read_rule=False):
    """Invert the positive product test. The negative endpoint follows by symmetry."""
    m = int(counts[:, 0].sum())
    rate = sqrt(2 * reads * LOG_CUTOFF / m)
    stake = min(.95, 2*rate) if read_rule else min(.49, rate/.4)
    lo = np.full(counts.shape[1], -1.)
    hi = -lo
    for _ in range(42):
        r = (lo + hi) / 2
        slope = stake/(1+r) if read_rule else stake
        product = sum(c*np.log1p(slope*(v-r)) for v,c in zip(values,counts))
        reject = product > reads*LOG_CUTOFF
        lo, hi = np.where(reject, r, lo), np.where(reject, hi, r)
    return lo


def check(n, b):
    m = n - b
    s = min(.49, sqrt(2*LOG_CUTOFF/n)/.4)
    stats = np.zeros(5)
    for prob, scores, counts in states(n, b):
        naive = sum(c*np.log1p(s*v) for c,v in zip(counts,scores)) > LOG_CUTOFF
        read = lower(scores, counts, b+1, True)
        order = np.argsort(scores)
        keep = np.minimum(np.cumsum(counts[order],axis=0),m)
        kept = np.diff(keep,axis=0,prepend=0)
        trim = (m*lower(scores[order],kept)-b)/n
        known = (m*lower(scores[:2],counts[:2])-b)/n
        # Shifting all scores by delta shifts the retained lower endpoint by delta.
        # Reflection across assignments supplies the opposite tail.
        shift = 3/sqrt(n)
        power = (trim + shift*m/n > 0).astype(float) + (trim - shift*m/n > 0)
        stats += np.array([200*naive, -2*read, -2*trim, -2*known, 100*power]) @ prob
    return stats


if __name__ == '__main__':
    # Published entries are only used as validation targets.
    targets = [
        (256,8,3.73,.391,.224,.189,99.45),
        (256,16,15.03,.583,.320,.249,58.64),
        (256,32,78.91,.898,.509,.370,8.71),
        (1024,16,3.38,.268,.113,.095,99.51),
        (1024,32,17.03,.373,.161,.126,62.74),
        (1024,64,79.94,.568,.257,.187,16.28),
        (4096,32,3.45,.188,.056,.048,99.53),
        (4096,64,18.05,.262,.080,.063,65.59),
        (4096,128,81.30,.368,.129,.094,19.38)]
    print('n,b,naive_miss_pct,read_length,trim_length,known_length,trim_power_pct')
    for n,b,*expected in targets:
        actual = check(n,b)
        rounded = [round(float(v),d) for v,d in zip(actual,[2,3,3,3,2])]
        print(n,b,*rounded,sep=',')
        if rounded != expected:
            raise ValueError((n,b,actual,expected))
