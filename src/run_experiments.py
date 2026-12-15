import argparse
import os
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, brier_score_loss, f1_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import STAGES, load_task, nominal_columns, stage_columns
from models import MODEL_NAMES, build_model, tabpfn_available

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SIZES = [50, 100, 250, 500, 1000, 2000, "full"]
TEST_FRACTION = 0.25


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def expected_calibration_error(y_true, p, n_bins=10):
    y_true, p = np.asarray(y_true), np.asarray(p)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y_true[m].mean() - p[m].mean())
    return ece


def evaluate(y_true, p):
    pred = (p >= 0.5).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, p),
        "f1_dropout": f1_score(y_true, pred, zero_division=0),
        "balanced_acc": balanced_accuracy_score(y_true, pred),
        "brier": brier_score_loss(y_true, p),
        "ece": expected_calibration_error(y_true, p),
    }


def log_environment(folder):
    import platform
    from importlib.metadata import PackageNotFoundError, version
    folder.mkdir(parents=True, exist_ok=True)
    lines = [f"python {platform.python_version()}", f"platform {platform.platform()}"]
    for pkg in ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "torch",
                "tabpfn", "ucimlrepo"]:
        try:
            lines.append(f"{pkg} {version(pkg)}")
        except PackageNotFoundError:
            lines.append(f"{pkg} (not installed)")
    try:
        import torch
        lines.append("gpu " + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"))
    except Exception:
        lines.append("gpu unknown")
    (folder / "environment.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(RESULTS / "raw_results.csv"))
    ap.add_argument("--models", nargs="*", default=MODEL_NAMES)
    args = ap.parse_args()

    sizes = SIZES
    if args.quick:
        args.reps, sizes = 2, [50, 250, "full"]
        args.out = str(RESULTS / "quick_results.csv")

    models = list(args.models)
    if "TabPFN" in models and not tabpfn_available():
        warnings.warn("tabpfn is not installed -> TabPFN is skipped. `pip install -r requirements.txt`.")
        models.remove("TabPFN")

    log_environment(Path(args.out).parent)
    X, y = load_task()
    print(f"Data: {X.shape[0]} students, {X.shape[1]} features, dropout rate = {y.mean():.3f}")
    for s in STAGES:
        print(f"  {s}: {len(stage_columns(X.columns, s))} features")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        prev = pd.read_csv(out)
        done = set(zip(prev.rep, prev.n_train.astype(str), prev.stage, prev.model))
        print(f"Resuming: {len(done)} rows already in {out}")

    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    total = args.reps * len(sizes) * len(STAGES) * len(models)
    k = 0
    t_start = time.time()
    for rep in range(args.reps):
        X_pool, X_test, y_pool, y_test = train_test_split(
            X, y, test_size=TEST_FRACTION, stratify=y, random_state=rep)
        for n in sizes:
            n_eff = len(X_pool) if n == "full" else n
            if n_eff < len(X_pool):
                X_tr, _, y_tr, _ = train_test_split(
                    X_pool, y_pool, train_size=n_eff, stratify=y_pool, random_state=1000 + rep)
            else:
                X_tr, y_tr = X_pool, y_pool
            for stage in STAGES:
                cols = stage_columns(X.columns, stage)
                nominal = nominal_columns(cols)
                for name in models:
                    k += 1
                    if (rep, str(n), stage, name) in done:
                        continue
                    set_seed(rep)
                    model = build_model(name, cols, nominal, n_eff, seed=rep)
                    t0 = time.time()
                    model.fit(X_tr[cols], y_tr)
                    fit_s = time.time() - t0
                    p = model.predict_proba(X_test[cols])[:, 1]
                    row = {"rep": rep, "n_train": str(n), "n_train_actual": len(X_tr),
                           "stage": stage, "model": name, "fit_seconds": fit_s,
                           **evaluate(y_test.values, p)}
                    row["best_params"] = str(getattr(model, "best_params_", ""))
                    pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
                    el = time.time() - t_start
                    print(f"[{k}/{total}] rep={rep} n={n} {stage} {name:12s} "
                          f"AUC={row['roc_auc']:.3f} F1={row['f1_dropout']:.3f} "
                          f"({fit_s:.1f}s, elapsed {el/60:.1f} min)", flush=True)
    print(f"Done. Results in {out}")


if __name__ == "__main__":
    main()
