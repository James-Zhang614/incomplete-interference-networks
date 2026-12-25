"""Prints Table 2, Tables S12 to S15 and the coordinates of Figure 3 from the group-level results in out/.  Table 2 and Figure 3(a), (b)
come from one table of results, written to out/table2.csv.
Standard errors are standard deviations across group means divided by the square root of the number of groups.
Usage: python make_tables.py"""

import numpy as np
import pandas as pd

SHOWN = ["0.000", "0.100", "0.150", "0.200", "0.225", "0.250"]


def small(v):
    return "$<0.001$" if v < 0.0005 else f"{v:.3f}"


def half_up(v, k=1):
    return f"{np.floor(v * 10 ** k + .5 + 1e-9) / 10 ** k:.{k}f}"


def se(d):
    return d.std(ddof=1) / np.sqrt(len(d))


# ---------------------------------------------------------------- one table behind Table 2 and Figure 3(a), (b)
power = pd.read_csv("out/main_power.csv")
length = pd.read_csv("out/main_length.csv")
exact = pd.read_csv("out/main_exact.csv")
taper = pd.read_csv("out/main_taper.csv")
shifts = [c for c in power.columns if c.startswith("0.")]
rows = []


def add(mask, rule, how, len_, p, e):
    r = dict(mask=mask, rule=rule, method=how, length=len_)
    r.update({f"power_{c}": p[c] for c in shifts})
    r.update({f"se_{c}": e[c] for c in shifts})
    rows.append(r)


none = {c: 0.0 for c in shifts}
for _, r in exact.iterrows():
    add(r.setting, r["rule"], "exact", r.length, r[shifts], none)
add(
    "Full",
    "Taper",
    "simulated",
    taper.length[0],
    100 * taper[shifts].mean(),
    100 * se(taper[shifts]),
)
NAMES = {
    "full": ("Optimal, simulated", "Reference", "Adaptive"),
    "mask": ("Trim", "Visible", "Adaptive"),
    "id": ("ID optimal, simulated", "ID Reference", "ID Adaptive"),
}
for (info, b, mask), d in power.groupby(["info", "b", "mask"], sort=False):
    here = lambda t, rule: t[
        (t["info"] == info) & (t["b"] == b) & (t["mask"] == mask) & (t["rule"] == rule)
    ]
    title = "Full" if info == "full" else f"{mask.capitalize()} {b}"
    for rule, name in zip(("Range", "Fixed prediction", "Adaptive"), NAMES[info]):
        p = 100 * here(power, rule)[shifts]
        add(title, name, "simulated", here(length, rule)["length"].mean(), p.mean(), se(p))
table = pd.DataFrame(rows)
table["largest_se_shown"] = table[[f"se_{c}" for c in SHOWN]].max(axis=1)
table.to_csv("out/table2.csv", index=False, float_format="%.6g")

ORDER = (
    ("Full", ("Law", "Optimal", "Taper", "Reference", "Adaptive")),
    ("Hub 256", ("Trim", "Visible", "Adaptive")),
    ("Hub 640", ("Trim", "Visible", "Adaptive", "ID optimal", "ID Reference", "ID Adaptive")),
    ("Uniform 256", ("Trim", "Visible", "Adaptive")),
)
pick = lambda mask, rule: table[(table["mask"] == mask) & (table["rule"] == rule)].iloc[0]
print("Table 2 (last column: largest standard error among the shifts shown)")
for mask, rules in ORDER:
    for k, rule in enumerate(rules):
        r = pick(mask, rule)
        print(
            "&".join(
                [mask if k == 0 else "", rule, f"{r.length:.4f}"]
                + [small(r[f"power_{c}"]) for c in SHOWN]
                + [f"{r.largest_se_shown:.3f}"]
            )
        )
print("\nNo identities, 640 uniform deletions, largest rejection rate:", end=" ")
print(table[table["mask"] == "Uniform 640"][[f"power_{c}" for c in shifts]].max().max())
print("\nStandard errors of the adaptive rule at each shift")
for mask, rule in (("Full", "Adaptive"), ("Hub 256", "Adaptive"), ("Hub 640", "Adaptive")):
    r = pick(mask, rule)
    print(mask, " ".join(f"{float(c):g}:{r[f'se_{c}']:.3f}" for c in shifts))
print("\nFigure 3(a), (b)")
for mask, rule in (
    ("Full", "Law"),
    ("Full", "Optimal"),
    ("Full", "Adaptive"),
    ("Hub 256", "Trim"),
    ("Hub 256", "Visible"),
    ("Hub 256", "Adaptive"),
):
    r = pick(mask, rule)
    print(mask, rule, "".join(f"({float(c):g},{r[f'power_{c}']:.3f})" for c in shifts))

coef = pd.read_csv("out/coef.csv").groupby("coef").mean().drop(columns="group")
print("\nTable S12")
for c, r in coef.iloc[::-1].iterrows():
    a = [half_up(100 * r[k]) for k in ("full_reference", "full_range", "full_adaptive")] + [
        f"{r[k]:.3f}" for k in ("len_full_reference", "len_full_adaptive")
    ]
    a += [half_up(100 * r[k]) for k in ("hub_visible", "hub_range", "hub_adaptive")] + [
        f"{r[k]:.3f}" for k in ("len_hub_visible", "len_hub_range", "len_hub_adaptive")
    ]
    print(f"{c:.3f}", "&".join(a))
print("\nFigure 3(c)")
for k in ("hub_range", "hub_visible", "hub_adaptive"):
    print(k, " ".join(f"({c:g},{100 * v:.3f})" for c, v in coef[k].items()))

source = pd.read_csv("out/source.csv", keep_default_na=False, na_values=["nan", ""])
print("\nTable S13")
for s, d in source.groupby("source", sort=False):
    r = d.drop(columns=["group", "source"]).mean()
    print(
        s,
        "|",
        "&".join(
            [
                "--" if np.isnan(r.residual_rms) else f"{r.residual_rms:.3f}",
                half_up(100 * r.full_15),
                half_up(100 * r.full_20),
                f"{r.len_full:.3f}",
                half_up(100 * r.hub_20),
                half_up(100 * r.hub_25),
                f"{r.len_hub:.3f}",
            ]
        ),
    )

dense = pd.read_csv("out/density.csv")
design = pd.read_csv("out/density_design.csv").set_index("slots")
print("\nTable S14")
cols = ["0.10", "0.15", "0.20", "0.25", "0.30", "0.35", "0.40"]
for s in design.index:
    for rule in ("Adaptive, grid", "Adaptive, historical", "Optimal", "Taper"):
        d = dense[(dense["slots"] == s) & (dense["rule"] == rule)]
        print(
            s,
            design.max_readers[s],
            f"{design['ceil_.8'][s]:.3f}",
            "|",
            rule,
            "|",
            "&".join([f"{d['length'].mean():.3f}"] + [f"{100 * v:.1f}" for v in d[cols].mean()]),
        )
print("\nFigure 3(d)")
for rule in ("Optimal", "Adaptive, grid"):
    d = dense[(dense["slots"] == 2) & (dense["rule"] == rule)]
    print(
        rule, " ".join(f"({float(c):g},{100 * d[c].mean():.3f})" for c in ["0.00", "0.05"] + cols)
    )
print("\nRejections of a true zero, summed over groups")
print(
    (
        256
        * pd.read_csv("out/null.csv")
        .groupby("schedule", sort=False)[["full", "hub256", "id256"]]
        .sum()
    ).to_string()
)

# ---------------------------------------------------------------- the split into folds
two = pd.read_csv("out/split_rules.csv").set_index("group")
a, b = (100 * two[two["rule"] == k].drop(columns="rule") for k in ("reach", "nearest"))
print(
    "\nFirst boundary at or above the target, nearest boundary, paired difference and its standard error (%)"
)
for c in a.columns:
    print(c, *(f"{v:.3f}" for v in (a[c].mean(), b[c].mean(), (b - a)[c].mean(), se((b - a)[c]))))
folds = pd.read_csv("out/split_folds.csv").set_index(["setting", "seed", "rule"])
seeds = pd.read_csv("out/split_seeds.csv")
print("\nTable S15")
for s, d in seeds.groupby("setting", sort=False):
    m = d.groupby(["seed", "rule"]).mean(numeric_only=True).drop(columns="group")
    m["first_fold"] = [folds.loc[(s, *k), "fold1"] for k in m.index]
    m["power"] *= 100
    m["miss_at_zero"] *= 100
    m["se"] = [100 * se(x["power"]) for _, x in d.groupby(["seed", "rule"])]
    one, near = m.loc[(11, "reach")], m.loc[(11, "nearest")]
    rest = m.drop(index=[(11, "reach"), (11, "nearest")])
    wide = d[d["rule"] == "reach"].pivot(index="group", columns="seed", values="power")
    gap = 100 * wide.drop(columns=11).sub(wide[11], axis=0)
    print(s, "seeds", len(rest))
    cols = ["first_fold", "miss_at_zero", "length", "power"]
    print(
        pd.DataFrame(
            {
                "seed 11": one[cols],
                "seed 11, nearest": near[cols],
                "median": rest[cols].median(),
                "smallest": rest[cols].min(),
                "largest": rest[cols].max(),
            }
        ).T.to_string(float_format=lambda v: f"{v:.4f}")
    )
    print("largest standard error of a power", f"{m.se.max():.3f}", end="; ")
    print("largest paired standard error against seed 11", f"{se(gap).max():.3f}")
    print("orders with more power than seed 11:", int((rest.power > one.power).sum()), end="; ")
    print("with a shorter interval:", int((rest.length < one.length).sum()))
    print(
        "correlation of power with the rows in the first fold",
        f"{np.corrcoef(rest.first_fold, rest.power)[0, 1]:.2f}",
    )
    print(rest[cols + ["se"]].to_string(float_format=lambda v: f"{v:.4f}"))

# ---------------------------------------------------------------- the three published values of the adaptive power at 0.15
rec = pd.read_csv("out/reconstruction.csv")
cell = rec.pivot_table(index="group", columns=["signs", "folds", "program"], values="power") * 100
print("\nAdaptive power at 0.15 by signs, cuts and program (grids), with standard errors")
for c in cell.columns:
    print(*c, f"{cell[c].mean():.3f} ({se(cell[c]):.3f})")
print("Paired differences")
for s in ("paper", "reconstruction"):
    for p in ("paper", "reconstruction"):
        d = cell[(s, "nearest", p)] - cell[(s, "reach", p)]
        print(f"nearest minus first boundary, signs {s}, program {p}: {d.mean():.3f} ({se(d):.3f})")
    for f in ("reach", "nearest"):
        d = cell[(s, f, "reconstruction")] - cell[(s, f, "paper")]
        print(
            f"program reconstruction minus paper, signs {s}, folds {f}: {d.mean():.3f} ({se(d):.3f})"
        )
grid = 100 * pd.read_csv("out/grids.csv").set_index("group")
d = grid.refined - grid.paper
print("\nRefined grids")
print(
    f"paper {grid.paper.mean():.3f}, refined {grid.refined.mean():.3f}, difference {d.mean():.3f} ({se(d):.3f})"
)
