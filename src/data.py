from pathlib import Path

import pandas as pd

UCI_ID = 697
LOCAL_CSV = Path(__file__).resolve().parents[1] / "data" / "data.csv"

NOMINAL_KEYWORDS = ["marital", "application mode", "course", "qualification",
                    "nacionality", "nationality", "occupation"]

STAGES = {
    "S0_enrollment": "Information available at enrollment only (no university grades)",
    "S1_semester1": "Enrollment + 1st-semester academic record",
    "S2_semester2": "Enrollment + 1st- and 2nd-semester academic record",
}


def load_raw() -> pd.DataFrame:
    if LOCAL_CSV.exists():
        df = pd.read_csv(LOCAL_CSV, sep=";")
    else:
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=UCI_ID)
        df = pd.concat([ds.data.features, ds.data.targets], axis=1)
        LOCAL_CSV.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(LOCAL_CSV, sep=";", index=False)
    df.columns = [c.strip() for c in df.columns]
    target_col = [c for c in df.columns if c.lower() == "target"]
    assert target_col, "Could not find the 'Target' column"
    df = df.rename(columns={target_col[0]: "Target"})
    assert set(df["Target"].unique()) <= {"Dropout", "Graduate", "Enrolled"}, df["Target"].unique()
    return df


def stage_columns(columns, stage: str):
    feats = [c for c in columns if c != "Target"]
    low = {c: c.lower() for c in feats}
    sem1 = [c for c in feats if "curricular units 1st sem" in low[c]]
    sem2 = [c for c in feats if "curricular units 2nd sem" in low[c]]
    assert len(sem1) == 6 and len(sem2) == 6, (
        f"Expected 6 curricular-unit columns per semester, got {len(sem1)} / {len(sem2)}")
    base = [c for c in feats if c not in sem1 and c not in sem2]
    if stage == "S0_enrollment":
        return base
    if stage == "S1_semester1":
        return base + sem1
    if stage == "S2_semester2":
        return base + sem1 + sem2
    raise ValueError(stage)


def nominal_columns(columns):
    out = []
    for c in columns:
        lc = c.lower()
        if "grade" in lc:
            continue
        if any(k in lc for k in NOMINAL_KEYWORDS):
            out.append(c)
    return out


def load_task():
    df = load_raw()
    y = (df["Target"] == "Dropout").astype(int)
    X = df.drop(columns=["Target"])
    return X, y
