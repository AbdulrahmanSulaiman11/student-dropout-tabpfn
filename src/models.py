import warnings

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (AdaBoostClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

MODEL_NAMES = ["Majority", "LogReg", "KNN", "SVM", "DecisionTree",
               "RandomForest", "AdaBoost", "HistGB", "TabPFN"]


def _encoder(columns, nominal):
    numeric = [c for c in columns if c not in nominal]
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominal),
        ("num", StandardScaler(), numeric),
    ])


def _knn_grid(n_train):
    max_k = max(1, int(n_train * 2 / 3) - 1)
    ks = [k for k in (3, 5, 11, 21, 41) if k <= max_k] or [1]
    return {"clf__n_neighbors": ks, "clf__weights": ["uniform", "distance"]}


def build_model(name, columns, nominal, n_train, seed):
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    def tuned(steps, grid):
        return GridSearchCV(Pipeline(steps), grid, scoring="roc_auc", cv=inner,
                            n_jobs=-1, error_score="raise")

    if name == "Majority":
        return DummyClassifier(strategy="prior")
    if name == "LogReg":
        return tuned([("prep", _encoder(columns, nominal)),
                      ("clf", LogisticRegression(max_iter=5000, random_state=seed))],
                     {"clf__C": [0.01, 0.1, 1, 10]})
    if name == "KNN":
        return tuned([("prep", _encoder(columns, nominal)), ("clf", KNeighborsClassifier())],
                     _knn_grid(n_train))
    if name == "SVM":
        return tuned([("prep", _encoder(columns, nominal)),
                      ("clf", SVC(kernel="rbf", probability=True, random_state=seed))],
                     {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01]})
    if name == "DecisionTree":
        return tuned([("clf", DecisionTreeClassifier(random_state=seed))],
                     {"clf__max_depth": [2, 4, 6, None], "clf__min_samples_leaf": [1, 5, 20]})
    if name == "RandomForest":
        return tuned([("clf", RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1))],
                     {"clf__max_features": ["sqrt", 0.5], "clf__min_samples_leaf": [1, 5]})
    if name == "AdaBoost":
        return tuned([("clf", AdaBoostClassifier(random_state=seed))],
                     {"clf__n_estimators": [50, 200], "clf__learning_rate": [0.1, 1.0]})
    if name == "HistGB":
        return tuned([("clf", HistGradientBoostingClassifier(random_state=seed))],
                     {"clf__learning_rate": [0.05, 0.1], "clf__max_leaf_nodes": [15, 31],
                      "clf__min_samples_leaf": [5, 20]})
    if name == "TabPFN":
        return make_tabpfn(seed)
    raise ValueError(name)


def tabpfn_available():
    try:
        import tabpfn
        return True
    except Exception:
        return False


def make_tabpfn(seed):
    import torch
    from tabpfn import TabPFNClassifier
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        warnings.warn("TabPFN is running on CPU; this is slow. Use a GPU runtime in Colab.")
    try:
        return TabPFNClassifier(device=device, random_state=seed, ignore_pretraining_limits=True)
    except TypeError:
        return TabPFNClassifier(device=device, random_state=seed)
