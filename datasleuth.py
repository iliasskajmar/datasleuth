"""DataSleuth: check whether a table can be trusted to train a model."""
import io
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas.api.types import is_integer_dtype, is_numeric_dtype
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import TargetEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# shortcut: scores use a random sample above this size, raise it if rare classes get lost.
MAX_ROWS = 20_000
MIN_ROWS_PER_CLASS = 10
MISSING_WORDS = {"unknown", "missing", "not available", "?", "-", ""}
ORDER = ["PROBLEM", "CHECK", "WARNING"]


@dataclass
class Finding:
    level: str  # one of ORDER
    column: str | None
    message: str
    fix: str


@dataclass
class Report:
    findings: list[Finding] = field(default_factory=list)
    metric: str = ""
    score: float | None = None  # model score with every usable column
    honest_score: float | None = None  # same model without the PROBLEM columns

    def add(self, level, column, message, fix):
        self.findings.append(Finding(level, column, message, fix))
        self.findings.sort(key=lambda f: ORDER.index(f.level))


def load(file):
    """Read a CSV from a binary file. Raises ValueError if it cannot be used."""
    raw = file.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    if not text.strip():
        raise ValueError("This file has no rows.")
    header = text.lstrip().split("\n", 1)[0]
    df = pd.read_csv(io.StringIO(text), sep=max(",;\t|", key=header.count))
    if df.empty:
        raise ValueError("This file has no rows.")
    return df


def investigate(df, target, known_after=()):
    """Return a Report on using `df` to predict `target`.

    known_after: columns whose value only exists once the outcome has happened.
    """
    report = Report()
    df = df.replace([np.inf, -np.inf], np.nan)

    copies = int(df.duplicated().sum())
    if copies:
        report.add("WARNING", None, f"{copies} rows are exact copies of another row.",
                   "Remove them, or the same row can land in both training and test data.")
    for column in df.columns:
        missing = df[column].isna().mean()
        if missing:
            report.add("WARNING", column, f"{missing:.1%} of the values are missing.",
                       "Rows without a target cannot be used." if column == target
                       else "Find out why before filling them in or dropping the column.")
        if not is_numeric_dtype(df[column]):
            words = df[column].astype(str).str.strip().str.lower().isin(MISSING_WORDS).mean()
            if words:
                report.add("WARNING", column, f"{words:.1%} of the values are a word like 'unknown'.",
                           "These are probably missing values in disguise. Check what they mean.")

    df = df.drop_duplicates()
    features = _usable_features(df.drop(columns=target), report)

    rows = df[df[target].notna()]
    rows = rows.sample(min(len(rows), MAX_ROWS), random_state=0)
    y = rows[target]
    # shortcut: a number with more than 20 different values is a quantity, not a category.
    is_quantity = is_numeric_dtype(y) and y.nunique() > 20
    if not is_quantity and not _classes_are_learnable(y, target, report):
        return report

    X = _prepare(rows[features])
    y = y.to_numpy(float) if is_quantity else pd.factorize(y)[0]
    report.metric = "R²" if is_quantity else "ROC AUC"
    certain, strong = (0.95, 0.5) if is_quantity else (0.95, 0.75)

    suspects = set(known_after)
    for column in known_after:
        report.add("PROBLEM", column, "You only know this after the outcome.",
                   "Remove this column: it will not exist when you make a real prediction.")
    for column in features:
        if column in suspects:
            continue
        alone = _score(X[[column]], y, is_quantity, forest=False)
        evidence = f"This column alone predicts the target ({report.metric} {alone:.2f})."
        if alone >= certain:
            suspects.add(column)
            report.add("PROBLEM", column, evidence + " That is almost too good to be true.",
                       "It is probably the answer in disguise. Remove it unless you can explain it.")
        elif alone >= strong:
            report.add("CHECK", column, evidence,
                       "Do you know this value before the outcome? If not, mark it as known after.")

    honest = [c for c in features if c not in suspects]
    if features:
        report.score = _score(X, y, is_quantity, forest=True)
    if honest:
        report.honest_score = (report.score if honest == features
                               else _score(X[honest], y, is_quantity, forest=True))
    return report


def _usable_features(df, report):
    usable = []
    for column in df.columns:
        values = df[column]
        id_number = is_integer_dtype(values) and (
            values.is_monotonic_increasing or re.search(r"(^|[_ -])(id|Id|ID)$|[a-z]I[dD]$", str(column)))
        if values.nunique(dropna=False) <= 1:
            report.add("WARNING", column, "Every row has the same value.",
                       "Remove this column: it carries no information.")
        elif values.is_unique and (id_number or not is_numeric_dtype(values)):
            report.add("WARNING", column, "Every row has a different value, like an ID.",
                       "Remove this column: a model can only memorise it.")
        else:
            usable.append(column)
    return usable


def _classes_are_learnable(y, target, report):
    counts = y.value_counts()
    if len(counts) < 2:
        report.add("PROBLEM", target, "The target needs at least two different values.",
                   "Choose another column to predict, or collect more data.")
        return False
    rarest, count = counts.index[-1], counts.iloc[-1]
    if count < MIN_ROWS_PER_CLASS:
        report.add("PROBLEM", target, f"Only {count} usable rows have the value '{rarest}'.",
                   f"Each value needs at least {MIN_ROWS_PER_CLASS}. Merge or remove rare values.")
        return False
    if count < counts.iloc[0] / 10:
        report.add("WARNING", target, f"'{rarest}' is rare: {count / len(y):.1%} of the rows.",
                   "Do not judge a model by accuracy here. Use ROC AUC, precision and recall.")
    return True


def _prepare(X):
    """Numbers become floats, everything else becomes text. Missing values stay missing."""
    return pd.DataFrame({
        c: X[c].astype(float) if is_numeric_dtype(X[c])
        else X[c].astype(object).map(str, na_action="ignore")
        for c in X.columns
    }, index=X.index)


def _score(X, y, is_quantity, forest):
    """Average score on data the model has not seen (3-fold cross-validation)."""
    # Small groups let the tree memorise noise; large ones blur an exact copy of a skewed number.
    group = max(5, int(len(X) * (0.002 if is_quantity else 0.01)))
    if is_quantity:
        folds, scoring = KFold(3, shuffle=True, random_state=0), "r2"
        model = (RandomForestRegressor(random_state=0, n_jobs=-1) if forest
                 else DecisionTreeRegressor(min_samples_leaf=group, random_state=0))
    else:
        folds, scoring = StratifiedKFold(3, shuffle=True, random_state=0), "roc_auc_ovr"
        model = (RandomForestClassifier(random_state=0, n_jobs=-1) if forest
                 else DecisionTreeClassifier(min_samples_leaf=group, random_state=0))
    text = [c for c in X.columns if not is_numeric_dtype(X[c])]
    # The encoder sits inside the pipeline so it never sees the test fold: no leakage of our own.
    encoder = make_column_transformer((TargetEncoder(cv=folds), text), remainder="passthrough")
    return float(cross_val_score(make_pipeline(encoder, model), X, y, cv=folds, scoring=scoring,
                                 error_score="raise").mean())
