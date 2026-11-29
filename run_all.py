import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / ".run_all_logs"


class Step:
    def __init__(self, name, target, needs, makes, slow=False):
        self.name = name
        self.target = target
        self.needs = needs
        self.makes = makes
        self.slow = slow

    @property
    def is_notebook(self):
        return self.target.endswith(".ipynb")


STEPS = [
    Step("1. URIEL+ data (Config A input)",
         "milestone_2_data.ipynb",
         needs=[], makes=["data.zip"]),
    Step("2. Uniform PCA, 300 features (Config B input)",
         "config_b_standard_pca.py",
         needs=["data.zip"], makes=["standard_pca.zip"]),
    Step("3. Config A: LangRank on full URIEL+",
         "URIELPlus-LangRank/langrank_uriel_plus_config_a.ipynb",
         needs=["data.zip"], makes=["base_urielplus_reproduction.zip"]),
    Step("4. Config B: LangRank on standard PCA",
         "URIELPlus-LangRank/langrank_uriel_plus_config_b.ipynb",
         needs=["data.zip", "standard_pca.zip"],
         makes=["standard_pca_reproduction.zip"]),
    Step("5. Phylogenetic weights",
         "weights.py",
         needs=[], makes=["phylogenetic_weights/language_weights.csv"]),
    Step("6. Weighted PCA feature selection (all weights x N)",
         "jaccard_analysis/jaccard_analysis.py",
         needs=["data.zip", "phylogenetic_weights/language_weights.csv"],
         makes=["jaccard_analysis/weighted_pca_sweep_output.zip"]),
    Step("7. Config C: LangRank sweep (about 3 h)",
         "URIELPlus-LangRank/langrank_uriel_plus_config_c.py",
         needs=["data.zip", "jaccard_analysis/weighted_pca_sweep_output.zip"],
         makes=["weighted_pca_sweep_results.zip"], slow=True),
    Step("8. Config C plots",
         "plot_sweep.py",
         needs=["weighted_pca_sweep_results.zip"], makes=["sweep_analysis"]),
]


def fail(msg):
    print(f"\nERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def missing(paths):
    return [p for p in paths if not (ROOT / p).exists()]


def command_for(step):
    target = ROOT / step.target
    if step.is_notebook:
        return [
            sys.executable, "-m", "nbconvert",
            "--to", "notebook", "--execute",
            "--output-dir", str(LOG_DIR),
            "--ExecutePreprocessor.timeout=-1",
            "--ExecutePreprocessor.kernel_name=python3",
            str(target),
        ]
    return [sys.executable, str(target)]


def notebook_env():
    import json
    import os
    kernel_dir = LOG_DIR / "jupyter" / "kernels" / "python3"
    kernel_dir.mkdir(parents=True, exist_ok=True)
    (kernel_dir / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher",
                 "-f", "{connection_file}"],
        "display_name": "python3 (run_all)",
        "language": "python",
    }))
    env = os.environ.copy()
    env["JUPYTER_PATH"] = str(LOG_DIR / "jupyter") + os.pathsep + env.get("JUPYTER_PATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def read_table(zip_name, member):
    import zipfile
    import pandas as pd
    with zipfile.ZipFile(ROOT / zip_name) as z, z.open(member) as f:
        df = pd.read_csv(f, index_col=0)
    df.index, df.columns = df.index.str.strip(), df.columns.str.strip()
    return df


def print_summary():
    """
    Print the main results table (mean NDCG@3 over the four tasks).
    """
    import re
    import zipfile
    rows = []

    for label, zip_name, member in [
        ("Config A: full URIEL+ (593 features)", "base_urielplus_reproduction.zip",
         "results_table.csv"),
        ("Config B: standard PCA, N=300", "standard_pca_reproduction.zip",
         "results_table.csv"),
        ("Config C: uniform weights, N=300", "weighted_pca_sweep_results.zip",
         "N_300/uniform/results_table.csv"),
    ]:
        df = read_table(zip_name, member)
        rows.append((label, df.loc[MEAN, ALL], df.loc[MEAN, LANG]))

    best = None
    with zipfile.ZipFile(ROOT / "weighted_pca_sweep_results.zip") as z:
        names = z.namelist()
    for name in names:
        m = re.match(r"^(N_\d+)/([^/]+)/results_table\.csv$", name)
        if m and m.group(2) != "uniform":
            df = read_table("weighted_pca_sweep_results.zip", name)
            if best is None or df.loc[MEAN, ALL] > best[1]:
                best = (f"{m.group(1)}/{m.group(2)}", df.loc[MEAN, ALL], df.loc[MEAN, LANG])
    if best:
        rows.append((f"Config C: best weighted ({best[0]})", best[1], best[2]))

    print("\n" + "=" * 76)
    print("MAIN RESULTS: mean NDCG@3 over DEP/EL/MT/POS (0-100 scale)")
    print("=" * 76)
    print(f"{'Configuration':<52}{'All feats':>11}{'Lang feats':>13}")
    print("-" * 76)
    for label, a, l in rows:
        print(f"{label:<52}{a:>11.1f}{l:>13.1f}")
    print("-" * 76)


ALL, LANG, MEAN = "LangRank (all)", "LangRank (lang feats)", "Mean (4 tasks)"

parser = argparse.ArgumentParser(description=__doc__,
                                    formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--quick", action="store_true",
                    help="skip the 3 h Config C run; reuse the committed "
                            "weighted_pca_sweep_results.zip")
parser.add_argument("--dry-run", action="store_true",
                    help="print the steps without running them")
args = parser.parse_args()

if not args.dry_run:
    for step in STEPS:
        if missing([step.target]):
            fail(f"script not found: {step.target}. "
                    "Run this from the repository root of a complete clone.")
    LOG_DIR.mkdir(exist_ok=True)

start_all = time.time()
for step in STEPS:
    skip = args.quick and step.slow
    print(f"\n=== {step.name} ===")
    if skip:
        print(f"[quick mode] skipping {step.target}; reusing committed results")
        if not args.dry_run and missing(step.makes):
            fail(f"quick mode needs the committed {', '.join(step.makes)} "
                    "but it is missing. Run without --quick instead.")
        continue

    cmd = command_for(step)
    print("$", " ".join(cmd))
    if args.dry_run:
        continue

    absent = missing(step.needs)
    if absent:
        fail(f"step needs {', '.join(absent)}, which does not exist.")

    t0 = time.time()
    result = subprocess.run(cmd, cwd=ROOT,
                            env=notebook_env() if step.is_notebook else None)
    if result.returncode != 0:
        fail(f"{step.target} exited with code {result.returncode}.")
    absent = missing(step.makes)
    if absent:
        fail(f"{step.target} finished but did not produce {', '.join(absent)}.")
    print(f"done in {time.time() - t0:.0f} s -> {', '.join(step.makes)}")

if not args.dry_run:
    print(f"\nAll steps finished in {(time.time() - start_all) / 60:.1f} min.")
    print("Results: base_urielplus_reproduction.zip, standard_pca_reproduction.zip, "
            "weighted_pca_sweep_results.zip, sweep_analysis/")
    print_summary()