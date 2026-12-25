"""School-level product intervals for the Roots invitations (Section 7.1 and S9).

Usage
    python roots_school_intervals.py FILE [--school SCHID] [--stake 0.9]

FILE is the student file of ICPSR 37070, version 2, dataset 1 (.dta, .sav, .csv, .tsv or .rda).
The script rebuilds the two samples, checks every published count, and inverts

    prod_g { 1 + u a (S_g - n_g t) / (n_max (1 + a t)) } <= 40,   a in {-1, 1},

with exact integer arithmetic on a grid of spacing 1e-10.  It also evaluates the expression printed in the
earlier supplement, a S_g - n_g t in the numerator, to show that the two agree only for a = 1.
No individual record is written to disk."""

import argparse, sys
import pandas as pd

EXPECT = {
    "records": 24471,
    "programme rows": 11117,
    "schools": 28,
    "eligible": 1456,
    "invited": 728,
    "own affirmative": 711,
    "own missing": 222,
    "own sum": 238,
    "peer rows": 5709,
    "peer affirmative": 2577,
    "peer missing": 767,
    "peer sum": 271,
}
PAPER = {"Own": (-2.90, 30.31), "Peer": (-17.10, 24.60)}


def load(path):
    p = path.lower()
    if p.endswith(".dta"):
        d = pd.read_stata(path, convert_categoricals=False)
    elif p.endswith(".sav"):
        d = pd.read_spss(path, convert_categoricals=False)
    elif p.endswith((".rda", ".rdata")):
        import pyreadr

        d = next(iter(pyreadr.read_r(path).values()))
    else:
        d = pd.read_csv(path, sep="\t" if p.endswith(".tsv") else ",", low_memory=False)
    d.columns = [str(c).upper() for c in d.columns]
    return d


def number(s):
    return pd.to_numeric(s, errors="coerce")


def samples(d, school):
    need = [school, "ID", "SCHTREAT", "STRB", "TREAT", "WRISTW2"] + [f"ST{k}" for k in range(1, 11)]
    miss = [c for c in need if c not in d.columns]
    if miss:
        near = [c for c in d.columns if "SCH" in c][:20]
        sys.exit(
            f"Columns not found: {miss}. Columns containing SCH: {near}. Use --school to name the school identifier."
        )
    d = d[need].apply(number)
    seen = {"records": len(d)}
    d = d[(d.SCHTREAT == 1) & d.STRB.notna()]
    seen["programme rows"] = len(d)
    seen["schools"] = d[school].nunique()
    el = d[d.STRB > 0]
    seen["eligible"] = len(el)
    seen["invited"] = int((el.TREAT == 1).sum())
    if el.duplicated([school, "ID"]).any():
        sys.exit("Eligible roster numbers are not unique within school.")
    sign = {(a, b): (1 if t == 1 else -1) for a, b, t in zip(el[school], el.ID, el.TREAT)}
    y = lambda x: 1 if x == 1 else 0
    own = [
        (g, sign[g, i] * (2 * y(w) - 1), y(w), pd.isna(w))
        for g, i, w in zip(el[school], el.ID, el.WRISTW2)
    ]
    peer = []
    for r in d[d.STRB == 0].itertuples(index=False):
        r = r._asdict()
        g = r[school]
        for k in range(1, 11):  # first valid eligible nominee other than the pupil
            j = r[f"ST{k}"]
            if pd.isna(j) or j != int(j) or j == r["ID"]:
                continue
            if (g, j) in sign:
                peer.append(
                    (
                        g,
                        sign[g, j] * (2 * y(r["WRISTW2"]) - 1),
                        y(r["WRISTW2"]),
                        pd.isna(r["WRISTW2"]),
                    )
                )
                break
    for name, s in (("own", own), ("peer", peer)):
        if name == "peer":
            seen["peer rows"] = len(s)
        seen[f"{name} affirmative"] = sum(x[2] for x in s)
        seen[f"{name} missing"] = sum(x[3] for x in s)
        seen[f"{name} sum"] = sum(x[1] for x in s)
    return own, peer, seen


def totals(s):
    """list of (S_g, n_g)"""
    t = {}
    for g, v, *_ in s:
        a = t.setdefault(g, [0, 0])
        a[0] += v
        a[1] += 1
    return [tuple(v) for v in t.values()]


def accepted(tot, k, a, u, printed=False, N=10**10):
    """is t = k/N retained by direction a?  u is the stake in thousandths; all quantities are integers"""
    m = max(n for _, n in tot)
    den = 1000 * m * (N + a * k)
    num = 1
    dd = 1
    for S, n in tot:
        c = (a * S * N - n * k) if printed else a * (S * N - n * k)
        num *= den + u * c
        dd *= den
        if num <= 0:
            return True  # possible only for the printed expression
    return num <= 40 * dd


def limits(tot, u, printed=False, N=10**10):
    """smallest and largest retained grid points; in the corrected form each product is monotone in t"""
    out = []
    for a in (1, -1):
        c = round(N * sum(S for S, _ in tot) / sum(n for _, n in tot))
        far = -a * (N - 1)
        if accepted(tot, far, a, u, printed):
            out.append(float(-a))
            continue
        lo, hi = c, far  # lo retained, hi rejected
        while abs(hi - lo) > 1:
            mid = (lo + hi) // 2
            if accepted(tot, mid, a, u, printed):
                lo = mid
            else:
                hi = mid
        out.append(hi / N)  # outward
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--school", default="SCHID")
    ap.add_argument("--stake", type=float, default=0.9)
    o = ap.parse_args()
    own, peer, seen = samples(load(o.file), o.school.upper())
    u = round(1000 * o.stake)
    ok = True
    print("Counts")
    for k, v in EXPECT.items():
        flag = "" if seen.get(k) == v else f"   <-- the paper has {v}"
        ok &= not flag
        print(f"  {k:18s}{seen.get(k)}{flag}")
    for name, s in (("Own", own), ("Peer", peer)):
        t = totals(s)
        L = limits(t, u)
        P = limits(t, u, printed=True)
        lo, hi = PAPER[name]
        same = abs(100 * L[0] - lo) < 0.0101 and abs(100 * L[1] - hi) < 0.0101
        ok &= same
        print(
            f"{name}: {len(t)} schools, largest {max(n for _, n in t)} pupils, estimate {100 * sum(a for a, _ in t) / sum(b for _, b in t):.2f} points"
        )
        print(
            f'  corrected formula   [{100 * L[0]:.4f}, {100 * L[1]:.4f}] points    paper [{lo:.2f}, {hi:.2f}]    {"agrees" if same else "DIFFERS"}'
        )
        print(f"  formula as printed  [{100 * P[0]:.4f}, {100 * P[1]:.4f}] points")
    print(
        "All published values reproduced."
        if ok
        else "Some values differ. Check the file version and the school identifier before changing the paper."
    )
