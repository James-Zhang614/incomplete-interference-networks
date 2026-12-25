"""runs every simulation of the friendship experiment in order; logs in logs/, results in out/ and design/"""

import subprocess, sys, time, os

os.makedirs("logs", exist_ok=True)
env = dict(os.environ, NP="4")
for name, args in (
    ("design", ["save_design.py"]),
    ("main_power", ["exp_main.py", "power"]),
    ("main_length", ["exp_main.py", "length"]),
    ("exact", ["exact_tails.py"]),
    ("split_rules", ["exp_split.py", "rules"]),
    ("split_seeds", ["exp_split.py", "seeds"]),
    ("reconstruction", ["compare_reconstruction.py"]),
    ("density", ["exp_robust.py", "density"]),
    ("null", ["exp_robust.py", "null"]),
    ("coef", ["exp_robust.py", "coef"]),
    ("source", ["exp_robust.py", "source"]),
    ("tables", ["make_tables.py"]),
):
    t = time.time()
    with open(f"logs/{name}.txt", "w") as f:
        r = subprocess.run([sys.executable, *args], stdout=f, stderr=subprocess.STDOUT, env=env)
    open("logs/queue.txt", "a").write(f"{name} {r.returncode} {time.time()-t:.0f}s\n")
