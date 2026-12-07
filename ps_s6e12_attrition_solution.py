"""
Kaggle Playground Series S6E12 - Predicting Employee Attrition
Metric: ROC AUC  |  Target: attrition  |  ID: id

HOW TO USE (Kaggle Notebook):
  1. Add the competition data to the notebook ("Add Input" -> playground-series-s6e12).
  2. (Optional but recommended) Add the ORIGINAL dataset the competition was generated from
     (search Kaggle datasets for "employee attrition" - e.g. IBM HR Analytics) and put its
     CSV path in ORIGINAL_PATH below.
  3. Upload this file, then run in a cell:   %run ps_s6e12_attrition_solution.py
     (or paste the whole file into one cell). Turn on GPU for faster XGBoost/CatBoost.
  4. It writes /kaggle/working/submission.csv  -> click "Submit".

The script auto-detects columns, so it works even if the exact feature names differ.
"""

import os, glob, gc, shutil, warnings, time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
ID_COL = "id"
TARGET = "attrition"
N_SPLITS = 5                 # 5 is a good tradeoff; use 10 for final squeeze
SEEDS = [42, 2026]           # more seeds = more stable/higher score (slower)
USE_GPU = shutil.which("nvidia-smi") is not None
ORIGINAL_PATH = None         # e.g. "/kaggle/input/ibm-hr-analytics/WA_Fn-UseC_-HR-Employee-Attrition.csv"
RUN_MODELS = ["lgbm", "xgb", "cat"]   # remove any to save time
OUT_PATH = "/kaggle/working/submission.csv" if os.path.exists("/kaggle/working") else "submission.csv"

# ----------------------------------------------------------------------------
# LOAD DATA
# ----------------------------------------------------------------------------
def find_dir():
    cands = ["/kaggle/input/playground-series-s6e12", "/kaggle/input/competitions/playground-series-s6e12", "."]
    for c in cands:
        if os.path.exists(os.path.join(c, "train.csv")):
            return c
    hits = glob.glob("/kaggle/input/**/train.csv", recursive=True)
    if hits:
        return os.path.dirname(hits[0])
    raise FileNotFoundError("train.csv not found. Add the competition data to your notebook.")

DATA_DIR = find_dir()
train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
print("train", train.shape, "test", test.shape)

# normalise target to 0/1
if train[TARGET].dtype == object:
    m = {"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0, "left": 1, "stayed": 0}
    train[TARGET] = train[TARGET].astype(str).str.strip().str.lower().map(m)
train[TARGET] = train[TARGET].astype(int)
print("target mean:", train[TARGET].mean().round(4))

# Optional: original dataset (often boosts synthetic-data competitions)
orig = None
if ORIGINAL_PATH and os.path.exists(ORIGINAL_PATH):
    orig = pd.read_csv(ORIGINAL_PATH)
    orig.columns = [c.strip() for c in orig.columns]
    low = {c.lower().replace(" ", "_"): c for c in orig.columns}
    tcol = low.get(TARGET)
    if tcol is None:
        print("Original dataset has no matching target column -> ignoring it.")
        orig = None
    else:
        orig = orig.rename(columns={tcol: TARGET})
        if orig[TARGET].dtype == object:
            orig[TARGET] = orig[TARGET].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0})
        # keep only shared columns
        shared = [c for c in train.columns if c in orig.columns and c != ID_COL]
        orig = orig[shared].dropna(subset=[TARGET]).copy()
        orig[TARGET] = orig[TARGET].astype(int)
        print("Original data used:", orig.shape)

# ----------------------------------------------------------------------------
# FEATURE ENGINEERING (generic, schema-agnostic)
# ----------------------------------------------------------------------------
raw_features = [c for c in train.columns if c not in (ID_COL, TARGET)]

full = pd.concat(
    [train.assign(_src="train"), test.assign(_src="test")] + ([orig.assign(_src="orig")] if orig is not None else []),
    ignore_index=True, sort=False,
)

cat_cols = [c for c in raw_features if full[c].dtype == object or str(full[c].dtype) == "category"]
num_cols = [c for c in raw_features if c not in cat_cols]

# low-cardinality numeric -> also provide as categorical (helps CatBoost / interactions)
lowcard_num = [c for c in num_cols if full[c].nunique() <= 20]

# fill categoricals
for c in cat_cols:
    full[c] = full[c].fillna("missing").astype(str)

# frequency encoding (computed on train+test = unsupervised, no leakage of the target)
for c in cat_cols + lowcard_num:
    vc = full[c].value_counts(normalize=True)
    full[f"{c}__freq"] = full[c].map(vc).astype(float)

# numeric-as-category copies
cat_from_num = []
for c in lowcard_num:
    nc = f"{c}__cat"
    full[nc] = full[c].fillna(-999).astype(int).astype(str) if full[c].dropna().apply(float.is_integer).all() else full[c].astype(str)
    cat_from_num.append(nc)

# simple pairwise interactions between top categorical-ish columns (kept small)
inter_base = (cat_cols + cat_from_num)[:8]
inter_cols = []
for i in range(len(inter_base)):
    for j in range(i + 1, len(inter_base)):
        nm = f"{inter_base[i]}__x__{inter_base[j]}"
        full[nm] = full[inter_base[i]] + "_" + full[inter_base[j]]
        inter_cols.append(nm)

# numeric ratios / differences among the strongest-variance numeric columns
big_num = [c for c in num_cols if full[c].nunique() > 20][:8]
for i in range(len(big_num)):
    for j in range(i + 1, len(big_num)):
        a, b = big_num[i], big_num[j]
        full[f"{a}__div__{b}"] = full[a] / (full[b].abs() + 1e-6)
        full[f"{a}__sub__{b}"] = full[a] - full[b]

all_cat = cat_cols + cat_from_num + inter_cols
for c in all_cat:
    full[c] = full[c].astype("category")

feature_cols = [c for c in full.columns if c not in (ID_COL, TARGET, "_src")]
print("n features:", len(feature_cols), "| categorical:", len(all_cat))

is_train = full["_src"] == "train"
is_test = full["_src"] == "test"
is_orig = full["_src"] == "orig"

X = full.loc[is_train, feature_cols].reset_index(drop=True)
y = full.loc[is_train, TARGET].astype(int).reset_index(drop=True)
X_test = full.loc[is_test, feature_cols].reset_index(drop=True)
test_ids = full.loc[is_test, ID_COL].astype(int).values
X_orig = full.loc[is_orig, feature_cols].reset_index(drop=True) if orig is not None else None
y_orig = full.loc[is_orig, TARGET].astype(int).reset_index(drop=True) if orig is not None else None

# ----------------------------------------------------------------------------
# MODELS
# ----------------------------------------------------------------------------
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier


def fit_lgbm(Xtr, ytr, Xva, yva, Xte, seed):
    model = lgb.LGBMClassifier(
        n_estimators=5000, learning_rate=0.02, num_leaves=31, max_depth=-1,
        min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
        reg_alpha=0.5, reg_lambda=2.0, cat_smooth=20, min_data_per_group=50,
        random_state=seed, n_jobs=-1, verbose=-1,
    )
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="auc",
              callbacks=[lgb.early_stopping(200, verbose=False)])
    return model.predict_proba(Xva)[:, 1], model.predict_proba(Xte)[:, 1]


def fit_xgb(Xtr, ytr, Xva, yva, Xte, seed):
    model = xgb.XGBClassifier(
        n_estimators=5000, learning_rate=0.02, max_depth=5, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.5, reg_alpha=0.5, reg_lambda=2.0,
        tree_method="hist", device="cuda" if USE_GPU else "cpu",
        enable_categorical=True, max_cat_to_onehot=8, eval_metric="auc",
        early_stopping_rounds=200, random_state=seed, n_jobs=-1,
    )
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return model.predict_proba(Xva)[:, 1], model.predict_proba(Xte)[:, 1]


def to_cat_df(df):
    d = df.copy()
    for c in all_cat:
        d[c] = d[c].astype(str)
    return d


def fit_cat(Xtr, ytr, Xva, yva, Xte, seed):
    Xtr, Xva, Xte = to_cat_df(Xtr), to_cat_df(Xva), to_cat_df(Xte)
    params = dict(
        iterations=4000, learning_rate=0.04, depth=6, l2_leaf_reg=5,
        loss_function="Logloss", eval_metric="AUC", random_seed=seed,
        od_type="Iter", od_wait=250, verbose=0,
        task_type="GPU" if USE_GPU else "CPU",
    )
    if not USE_GPU:
        params["thread_count"] = -1
    model = CatBoostClassifier(**params, cat_features=all_cat)
    model.fit(Xtr, ytr, eval_set=(Xva, yva), use_best_model=True)
    return model.predict_proba(Xva)[:, 1], model.predict_proba(Xte)[:, 1]


FITTERS = {"lgbm": fit_lgbm, "xgb": fit_xgb, "cat": fit_cat}

# ----------------------------------------------------------------------------
# CROSS-VALIDATION
# ----------------------------------------------------------------------------
oof = {m: np.zeros(len(X)) for m in RUN_MODELS}
preds = {m: np.zeros(len(X_test)) for m in RUN_MODELS}

t0 = time.time()
for seed in SEEDS:
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    for fold, (tr, va) in enumerate(skf.split(X, y)):
        Xtr, ytr = X.iloc[tr], y.iloc[tr]
        Xva, yva = X.iloc[va], y.iloc[va]
        if X_orig is not None:          # original data only ever added to TRAIN folds
            Xtr = pd.concat([Xtr, X_orig], ignore_index=True)
            ytr = pd.concat([ytr, y_orig], ignore_index=True)
        for m in RUN_MODELS:
            p_va, p_te = FITTERS[m](Xtr, ytr, Xva, yva, X_test, seed)
            oof[m][va] += p_va / len(SEEDS)
            preds[m] += p_te / (N_SPLITS * len(SEEDS))
            print(f"seed {seed} fold {fold} {m:5s} AUC={roc_auc_score(yva, p_va):.5f}  [{time.time()-t0:.0f}s]")
        gc.collect()

print("\n=== OOF AUC per model ===")
for m in RUN_MODELS:
    print(f"{m:5s}: {roc_auc_score(y, oof[m]):.5f}")

# ----------------------------------------------------------------------------
# ENSEMBLE (rank-average with optimised weights)
# ----------------------------------------------------------------------------
def rk(a):
    return rankdata(a) / len(a)

oof_r = np.column_stack([rk(oof[m]) for m in RUN_MODELS])
te_r = np.column_stack([rk(preds[m]) for m in RUN_MODELS])

def neg_auc(w):
    w = np.abs(w) / np.abs(w).sum()
    return -roc_auc_score(y, oof_r @ w)

res = minimize(neg_auc, np.ones(len(RUN_MODELS)) / len(RUN_MODELS), method="Nelder-Mead",
               options={"maxiter": 300, "xatol": 1e-4, "fatol": 1e-7})
w = np.abs(res.x) / np.abs(res.x).sum()
print("weights:", dict(zip(RUN_MODELS, w.round(3))))
print(f"Equal-weight OOF AUC: {-neg_auc(np.ones(len(RUN_MODELS))):.5f} | Optimised OOF AUC: {-res.fun:.5f}")

final = te_r @ w
final = (final - final.min()) / (final.max() - final.min() + 1e-12)   # valid probability range [0,1]

sub = pd.DataFrame({ID_COL: test_ids, TARGET: final})
sub.to_csv(OUT_PATH, index=False)
print("\nSaved:", OUT_PATH, sub.shape)
print(sub.head())
