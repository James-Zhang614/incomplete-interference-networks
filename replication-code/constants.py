"""Constants quoted in Theorem 4, Section 5 and S1, S7.  Usage: python constants.py"""

import math
import numpy as np
from scipy import integrate
from scipy.optimize import brentq
from scipy.stats import norm

Phi, phi, z = norm.cdf, norm.pdf, norm.ppf


def moments(d, beta, clip):
    """mean and variance of t_d(|G|), t_d(x) = {h(beta d + x) + h(beta d - x)}/2, h(x) = x/clip clipped at +-1; exact by pieces"""
    a = beta * np.asarray(d, float)
    h = lambda x: np.clip(x / clip, -1, 1)
    t = lambda x: (h(a + x) + h(a - x)) / 2
    br = np.sort(np.stack([np.zeros_like(a), np.abs(clip - a), clip + a, np.full_like(a, 40.0)]), 0)
    m = np.zeros_like(a)
    s = np.zeros_like(a)
    for k in range(3):
        l, r = br[k], br[k + 1]
        w = np.maximum(r - l, 1e-300)
        tl, tr = t(l), t(r)
        b = np.where(r > l, (tr - tl) / w, 0.0)
        c = tl - b * l
        P = Phi(r) - Phi(l)
        E1 = phi(l) - phi(r)
        E2 = P + l * phi(l) - r * phi(r)
        m += 2 * (c * P + b * E1)
        s += 2 * (c * c * P + 2 * c * b * E1 + b * b * E2)
    return m, s - m * m


def certificate(beta, clip, rho, lam, N=200000):
    """lower bound of inf_{0<d<=1} {m(d)/d - lam rho v(d)} - 1/(4 lam): m(d)/d does not increase and |v'| <= beta/(2 clip)"""
    d = np.arange(1, N + 1) / N
    m, v = moments(d, beta, clip)
    return (m / d - lam * rho * (v + beta / (2 * clip) / N)).min() - 1 / (4 * lam)


if __name__ == "__main__":
    two = Phi(2.2 - z(0.975)) + Phi(-2.2 - z(0.975))
    one = Phi(1.9 - z(0.95))
    print(
        "two sided: needed probability %.6f, Cantelli gives %.6f, constant %.5f"
        % (two / 0.8, 2.9 / 3.9, certificate(2.2, 0.7, 2.9, 1.59))
    )
    print(
        "one sided: needed probability %.6f, Cantelli gives %.6f, constant %.5f"
        % (one / 0.8, 3.014 / 4.014, certificate(1.9, 0.8, 3.014, 1.29))
    )
    print("length constant %.4f" % z(Phi(1) - 0.025))
    b0 = brentq(lambda b: Phi(b - z(0.975)) + Phi(-b - z(0.975)) - 0.8, 2, 4)
    print("beta_0 %.6f, difference from z.975+z.8 %.1e" % (b0, b0 - z(0.975) - z(0.8)))
    print(
        "limits in (ii): %.4f and %.4f"
        % (2 * math.sqrt(2 / math.pi) * z(0.975), math.sqrt(2 / math.pi) * b0)
    )
    t = lambda q: math.sqrt(2 * math.log(1 / q))
    print(
        "ratios in (i): %.3f and %.3f, without a dominant source %.3f and %.3f"
        % (
            2 * t(0.025) / 0.9,
            (t(0.025) + t(0.2)) / 0.71,
            2 * t(0.025) / (2 * math.sqrt(2 / math.pi) * z(0.975)),
            (t(0.025) + t(0.2)) / (math.sqrt(2 / math.pi) * b0),
        )
    )
    w = np.linspace(1e-4, 0.9499, 200001)
    g = np.linspace(0, 6, 1201)
    k = np.linspace(0, 4, 1601)
    c1 = 2 * integrate.quad(lambda o: 1 - 0.05 / (1 - o), 0, 0.95)[0]
    c2 = 2 * math.sqrt(2) * np.trapezoid([Phi(z(1 - 0.05 / (1 - w)) - s / w).max() for s in g], g)
    c3 = 4 * np.trapezoid(
        [max(0, 1 - (0.05 * np.exp(np.minimum(s / w, 700)) / (1 - w)).min()) for s in k], k
    )
    L = math.log(200)
    u = (2, 4 * math.sqrt(L), 4 * L)
    print("audit lower limits %.3f %.3f %.3f" % (c1, c2, c3))
    print(
        "score weights      %.3f %.3f %.3f, ratios %.2f %.2f %.2f"
        % (*u, u[0] / c1, u[1] / c2, u[2] / c3)
    )
    print("count rule         %.3f %.3f %.3f" % (4, 4 * z(0.99), 4 * math.log(100)))
