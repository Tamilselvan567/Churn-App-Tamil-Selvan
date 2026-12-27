"""Dataset-independent churn engine. No Streamlit code here, so it can be tested and reused."""
from __future__ import annotations

import csv
import gzip
import io
import re
import warnings
import zipfile

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_HINTS = ("churnlabel", "churn", "attrition", "exited", "cancel", "churned", "left", "isactive")
POSITIVE_WORDS = {"yes", "y", "true", "1", "1.0", "churn", "churned", "left", "exited",
                  "cancelled", "canceled", "attrited", "attritedcustomer", "closed", "lost"}
# Columns that are normally only known AFTER a customer has churned
LEAK_NAMES = re.compile(r"churn|attrition|customer_?\s?status|cancel|exit_?\s?reason|naive_bayes", re.I)
ID_NAMES = re.compile(r"(^|[\s_\-])(id|uuid|guid|email|phone|mobile|name)($|[\s_\-])|[a-z]I[dD]$|^RowNumber$")
BANDS = ("Dangerous", "Watch", "Safe")
MAX_UNPACKED = 1_000_000_000  # refuse archives that expand beyond 1 GB
DATA_TYPES = ("csv", "tsv", "txt", "xlsx", "xls", "xlsm", "json", "parquet")


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def load_table(data: bytes, filename: str) -> pd.DataFrame:
    """Read CSV/TSV/TXT, Excel, JSON or Parquet bytes into a cleaned DataFrame."""
    ext = filename.lower().rsplit(".", 1)[-1]
    if not data:
        raise ValueError("The file is empty.")
    if ext == "gz":
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as handle:
            inner = handle.read(MAX_UNPACKED + 1)
        if len(inner) > MAX_UNPACKED:
            raise ValueError("The compressed file is too large.")
        return load_table(inner, filename[:-3])
    if ext == "zip":
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            files = [i for i in archive.infolist()
                     if i.filename.lower().rsplit(".", 1)[-1] in DATA_TYPES
                     and not i.filename.startswith("__MACOSX")]
            if len(files) != 1:
                raise ValueError("The ZIP must contain exactly one data file.")
            if files[0].file_size > MAX_UNPACKED:
                raise ValueError("The compressed file is too large.")
            return load_table(archive.read(files[0]), files[0].filename)
    if ext in ("xlsx", "xls", "xlsm"):
        df = pd.read_excel(io.BytesIO(data))
    elif ext == "parquet":
        df = pd.read_parquet(io.BytesIO(data))
    elif ext == "json":
        df = pd.read_json(io.BytesIO(data))
    elif ext in ("csv", "tsv", "txt"):
        try:
            data[:200_000].decode("utf-8-sig")
            encoding = "utf-8-sig"
        except UnicodeDecodeError as exc:
            # a multi-byte character cut at the sample boundary is still UTF-8
            encoding = "utf-8-sig" if exc.start > 199_990 else "latin-1"
        sample = data[:20_000].decode(encoding, errors="ignore")
        try:
            sep = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
        except csv.Error:
            sep = "\t" if ext == "tsv" else ","
        df = pd.read_csv(io.BytesIO(data), sep=sep, encoding=encoding, low_memory=False)
    else:
        raise ValueError(f"Unsupported file type: .{ext}")
    return clean_frame(df)


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        raise ValueError("The file has duplicate column names. Please rename them.")
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all").reset_index(drop=True)
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        text = s.astype("string").str.strip().replace("", pd.NA)
        numeric = pd.to_numeric(text.str.replace(",", "", regex=False), errors="coerce")
        # convert "1,234" style columns, but keep codes with leading zeros as text
        if (text.notna().any() and numeric[text.notna()].notna().all()
                and not text.str.match(r"^0\d").fillna(False).any()):
            df[col] = numeric.astype("float64")
        else:
            df[col] = text.astype(object).where(text.notna(), np.nan)
    return compact(df)


def compact(df: pd.DataFrame) -> pd.DataFrame:
    """Shrink memory use without changing any value."""
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        if pd.api.types.is_numeric_dtype(s):
            if s.notna().all() and (s % 1 == 0).all() and s.abs().max() < 2**53:
                df[col] = pd.to_numeric(s.astype("int64"), downcast="integer")
        elif s.nunique() < 0.5 * len(s):
            df[col] = s.astype("category")  # repeated text is stored once
    return df


def profile(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        s = df[col]
        present = s.dropna()
        numeric = pd.api.types.is_numeric_dtype(s)
        rows.append({
            "Column": col,
            "Type": "numeric" if numeric else "text/category",
            "Missing %": round(float(s.isna().mean() * 100), 2),
            "Unique": int(present.nunique()),
            "Example": str(present.iloc[0]) if len(present) else "",
            "Mean": round(float(present.mean()), 3) if numeric and len(present) else np.nan,
            "Min": str(present.min()) if numeric and len(present) else "",
            "Max": str(present.max()) if numeric and len(present) else "",
        })
    return pd.DataFrame(rows)


def guess_target(df: pd.DataFrame) -> str | None:
    usable = sorted((c for c in df.columns if 2 <= df[c].nunique() <= 10), key=lambda c: df[c].nunique())
    for hint in TARGET_HINTS:
        for col in usable:
            if hint in _key(col):
                return col
    return None


def guess_positive(series: pd.Series):
    values = list(series.dropna().unique())
    for v in values:
        if _key(v) in POSITIVE_WORDS or str(v).lower() in POSITIVE_WORDS:
            return v
    return series.value_counts().index[-1]  # otherwise the rarer class


def _single_feature_auc(s: pd.Series, y: np.ndarray) -> float:
    """How well one column alone predicts churn, measured out of fold."""
    if pd.api.types.is_numeric_dtype(s) and s.nunique() > 20:
        x = s.fillna(s.median()).to_numpy(dtype=float)
        auc = roc_auc_score(y, x)
        return max(auc, 1 - auc)
    keys = s.astype(str).to_numpy()
    out = np.zeros(len(y))
    for tr, te in StratifiedKFold(3, shuffle=True, random_state=0).split(keys, y):
        rates = pd.Series(y[tr]).groupby(keys[tr]).mean()
        out[te] = pd.Series(keys[te]).map(rates).fillna(y[tr].mean()).to_numpy()
    return roc_auc_score(y, out)


def suggest_exclusions(df: pd.DataFrame, target: str, y: np.ndarray) -> dict[str, str]:
    """Columns that should not be used for training, with the reason."""
    out: dict[str, str] = {}
    mask = ~np.isnan(y)
    sample = df[mask].sample(min(int(mask.sum()), 20_000), random_state=0)
    ys = pd.Series(y[mask], index=df.index[mask]).loc[sample.index].to_numpy().astype(int)
    for col in df.columns:
        if col == target:
            continue
        s = df[col]
        nunique = s.nunique()
        is_text = not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s))
        whole = not is_text and bool((s.dropna() % 1 == 0).all()) if pd.api.types.is_numeric_dtype(s) else False
        if LEAK_NAMES.search(col):
            out[col] = "leakage: name suggests it is recorded after churn"
        elif nunique <= 1:
            out[col] = "only one value"
        elif ID_NAMES.search(col) and nunique > 0.5 * s.notna().sum():
            out[col] = "identifier / personal data"
        elif (is_text or whole) and nunique > 0.95 * len(df) and len(df) > 50 and _date_like(s) is False:
            out[col] = "unique per row (identifier)"
        elif is_text and nunique > 200 and _date_like(s) is False:
            out[col] = "too many distinct text values"
        elif len(np.unique(ys)) == 2 and min(np.bincount(ys)) >= 10:
            auc = _single_feature_auc(sample[col], ys)
            if auc >= 0.93:
                out[col] = f"likely leakage: predicts churn almost alone (AUC {auc:.2f})"
    return out


def _date_like(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if pd.api.types.is_numeric_dtype(s):
        return False
    head = s.dropna().astype(str).head(200)
    if head.empty or not head.str.contains(r"\d{1,4}[-/]\d{1,2}[-/]\d{1,4}").mean() > 0.9:
        return False
    return bool(_parse_dates(head).notna().mean() > 0.9)


def _parse_dates(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    text = s.astype("string")
    iso = text.str.match(r"^\s*\d{4}-").fillna(False).any()
    # if the second number is ever above 12, the file is month/day/year
    second = pd.to_numeric(text.str.extract(r"^\s*\d{1,2}[-/](\d{1,2})[-/]")[0], errors="coerce")
    month_first = bool((second > 12).any())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=not (iso or month_first), utc=True)


class Preparer(BaseEstimator, TransformerMixin):
    """Remembers the training schema and coerces any later file to match it."""

    def fit(self, X: pd.DataFrame, y=None):
        self.columns_ = list(X.columns)
        self.dates_ = [c for c in X.columns if _date_like(X[c])]
        self.numeric_ = [c for c in X.columns
                         if c not in self.dates_ and pd.api.types.is_numeric_dtype(X[c])]
        self.categorical_ = [c for c in X.columns if c not in self.dates_ + self.numeric_]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for col in self.columns_:
            s = X[col] if col in X else pd.Series(np.nan, index=X.index)
            if col in self.dates_:
                parsed = _parse_dates(s)
                if getattr(parsed.dt, "tz", None) is None:
                    parsed = parsed.dt.tz_localize("UTC")
                out[col] = (parsed - pd.Timestamp("2000-01-01", tz="UTC")).dt.total_seconds() / 86400
            elif col in self.numeric_:
                out[col] = pd.to_numeric(s, errors="coerce").astype("float64")
            else:
                out[col] = s.astype(str).where(s.notna(), np.nan).astype(object)
        return pd.DataFrame(out, index=X.index)


def _build_pipeline(model, prep: Preparer) -> Pipeline:
    numeric = prep.numeric_ + prep.dates_
    transforms = []
    if numeric:
        transforms.append(("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler())]), numeric))
    if prep.categorical_:
        transforms.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing", keep_empty_features=True)),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=30,
                                     sparse_output=False))]), prep.categorical_))
    return Pipeline([("prepare", prep), ("encode", ColumnTransformer(transforms)), ("model", model)])


def _candidates(n: int) -> dict:
    leaf = 5 if n < 2000 else 20
    return {
        "Logistic Regression": LogisticRegression(max_iter=3000),
        "Gradient Boosting": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200,
                                                            min_samples_leaf=leaf, random_state=42),
        "Neural Network": MLPClassifier(hidden_layer_sizes=(64, 32, 16), alpha=1e-2, max_iter=200,
                                        early_stopping=n >= 1000, random_state=42),
    }


def make_labels(series: pd.Series, positive) -> np.ndarray:
    """1.0 = churned, 0.0 = stayed, NaN = unknown."""
    return np.where(series.isna(), np.nan, (series == positive).astype(float))


def train(df: pd.DataFrame, target: str, positive, exclude: list[str] | None = None,
          max_rows: int = 100_000, progress=None) -> dict:
    exclude = set(exclude or [])
    if df[target].nunique() != 2:
        raise ValueError("The churn column must contain exactly two values, for example Yes/No or 1/0.")
    y_all = make_labels(df[target], positive)
    known = ~np.isnan(y_all)
    features = [c for c in df.columns if c != target and c not in exclude]
    if not features:
        raise ValueError("No feature columns left. Include at least one column.")
    X, y = df.loc[known, features], y_all[known].astype(int)
    counts = np.bincount(y, minlength=2)
    if len(y) < 100 or counts.min() < 20:
        raise ValueError(f"Not enough history to learn from: {len(y)} labelled rows "
                         f"({counts[1]} churned, {counts[0]} stayed). Need at least 100 rows "
                         "and 20 of each.")
    if len(y) > max_rows:
        X, _, y, _ = train_test_split(X, y, train_size=max_rows, stratify=y, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    prep = Preparer().fit(X_tr)
    cv = StratifiedKFold(3, shuffle=True, random_state=42)
    board, oof, pipes = [], {}, {}
    candidates = _candidates(len(y_tr))
    for i, (name, model) in enumerate(candidates.items()):
        if progress:
            progress(i / (len(candidates) + 1), f"Testing {name}...")
        pipe = _build_pipeline(model, prep)
        p = cross_val_predict(pipe, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        board.append({"Model": name, "ROC AUC": roc_auc_score(y_tr, p),
                      "PR AUC": average_precision_score(y_tr, p)})
        oof[name], pipes[name] = p, pipe
    board = pd.DataFrame(board).sort_values("PR AUC", ascending=False).reset_index(drop=True)
    best = board.loc[0, "Model"]
    if progress:
        progress(len(candidates) / (len(candidates) + 1), f"Fitting {best} and measuring it...")

    # Threshold is chosen on training folds only, so the test score stays honest
    precision, recall, thresholds = precision_recall_curve(y_tr, oof[best])
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-9, None)
    threshold = float(np.clip(thresholds[int(np.argmax(f1))], 0.05, 0.95))

    pipe = pipes[best].fit(X_tr, y_tr)
    p_te = pipe.predict_proba(X_te)[:, 1]
    pred = (p_te >= threshold).astype(int)
    metrics = {
        "ROC AUC": roc_auc_score(y_te, p_te),
        "Accuracy": accuracy_score(y_te, pred),
        "Precision": precision_score(y_te, pred, zero_division=0),
        "Recall": recall_score(y_te, pred, zero_division=0),
        "F1": f1_score(y_te, pred, zero_division=0),
        "Baseline accuracy (predict no churn)": float(1 - y_te.mean()),
    }
    sample = X_te.sample(min(len(X_te), 2000), random_state=42)
    ys = pd.Series(y_te, index=X_te.index).loc[sample.index]
    imp = permutation_importance(pipe, sample, ys, scoring="roc_auc", n_repeats=3, random_state=42)
    importance = (pd.DataFrame({"Feature": features, "Importance": imp.importances_mean})
                  .sort_values("Importance", ascending=False).reset_index(drop=True))

    typical = {}
    for col in features:
        s = X_tr[col].dropna()
        if s.empty:
            typical[col] = np.nan
        elif col in prep.numeric_:
            typical[col] = float(s.median())
        else:
            typical[col] = s.mode().iloc[0]

    return {"pipeline": pipe, "features": features, "target": target, "positive": positive,
            "threshold": threshold, "best_model": best, "leaderboard": board, "metrics": metrics,
            "confusion": confusion_matrix(y_te, pred, labels=[0, 1]), "importance": importance,
            "typical": typical, "n_train": len(y_tr), "n_test": len(y_te)}


def risk_bands(prob: np.ndarray, watch: float, danger: float) -> np.ndarray:
    return np.select([prob >= danger, prob >= watch], ["Dangerous", "Watch"], default="Safe")


def predict(bundle: dict, df: pd.DataFrame, chunk: int = 50_000) -> np.ndarray:
    """Churn probability for each row, computed in memory-friendly chunks."""
    missing = [c for c in bundle["features"] if c not in df.columns]
    if len(missing) > 0.3 * len(bundle["features"]):
        raise ValueError("This file does not match the trained model. Missing columns: "
                         + ", ".join(missing[:10]))
    if len(df) == 0:
        raise ValueError("The file has no rows.")
    return np.concatenate([
        bundle["pipeline"].predict_proba(df.iloc[i:i + chunk])[:, 1]
        for i in range(0, len(df), chunk)])


def score(bundle: dict, df: pd.DataFrame, watch: float, danger: float,
          chunk: int = 50_000) -> pd.DataFrame:
    """Rows plus probability and risk band, highest risk first."""
    prob = predict(bundle, df, chunk)
    out = df.copy()
    out.insert(0, "Risk Band", risk_bands(prob, watch, danger))
    out.insert(0, "Churn Probability", np.round(prob, 4))
    return out.sort_values("Churn Probability", ascending=False, kind="stable")


def explain(bundle: dict, rows: pd.DataFrame, top_features: int = 10) -> pd.DataFrame:
    """For each customer: how much risk drops if a value is replaced with a typical one."""
    names = [f for f in bundle["importance"]["Feature"].head(top_features)]
    base_rows = rows.reindex(columns=bundle["features"])
    pipe = bundle["pipeline"]
    base = pipe.predict_proba(base_rows)[:, 1]
    effects = {}
    for col in names:
        changed = base_rows.copy()
        typical = bundle["typical"][col]
        changed[col] = pd.Series([typical] * len(changed), index=changed.index)
        effects[col] = base - pipe.predict_proba(changed)[:, 1]
    effects = pd.DataFrame(effects, index=rows.index)
    reasons = []
    for idx, row in effects.iterrows():
        top = row[row > 0.01].nlargest(3)
        reasons.append("; ".join(f"{c} = {base_rows.at[idx, c]}" for c in top.index)
                       or "No single main driver")
    return pd.DataFrame({"Main risk drivers": reasons}, index=rows.index)


def to_safe_csv(df: pd.DataFrame) -> bytes:
    """CSV export that stops spreadsheet programs from running cell text as formulas."""
    out = df.copy()
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].map(
                lambda v: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v)
    return out.to_csv(index=False).encode("utf-8-sig")
