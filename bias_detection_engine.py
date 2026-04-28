import pandas as pd
import numpy as np
import json
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

try:
    from fairlearn.metrics import (
        demographic_parity_difference,
        demographic_parity_ratio,
        equalized_odds_difference,
        MetricFrame
    )
    from fairlearn.reductions import ExponentiatedGradient, DemographicParity
    FAIRLEARN_AVAILABLE = True
except ImportError:
    print("[WARNING] fairlearn not found. Run: pip install fairlearn")
    FAIRLEARN_AVAILABLE = False

import os
import re


# ─────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────

def load_dataset(filepath: str) -> pd.DataFrame:
    """Load any CSV file into a DataFrame."""
    df = pd.read_csv(filepath)
    print(f"\n[DATA] Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"[DATA] Columns: {list(df.columns)}")
    return df


# ─────────────────────────────────────────────
# 2. TARGET COLUMN DETECTION
# ─────────────────────────────────────────────

TARGET_KEYWORDS = [
    "target", "label", "outcome", "output", "class", "y",
    "approved", "hired", "admitted", "granted", "result",
    "default", "fraud", "churn", "income", "salary", "loan",
    "recidivism", "convicted", "risk", "decision", "status"
]

def infer_target_column(df: pd.DataFrame) -> str:
    """Heuristically infer the target/label column."""
    cols_lower = {col: col.lower() for col in df.columns}
    for col, col_l in cols_lower.items():
        for kw in TARGET_KEYWORDS:
            if kw in col_l:
                n_unique = df[col].nunique()
                if n_unique <= 20:
                    print(f"[TARGET] Inferred target column: '{col}' ({n_unique} unique values)")
                    return col
    # Fallback: last column with low cardinality
    for col in reversed(df.columns):
        if df[col].nunique() <= 20:
            print(f"[TARGET] Fallback target column: '{col}'")
            return col
    raise ValueError("Could not infer target column. Please specify it manually.")


# ─────────────────────────────────────────────
# 3. SENSITIVE ATTRIBUTE DETECTION
# ─────────────────────────────────────────────

SENSITIVE_KEYWORDS = [
    "gender", "sex", "race", "ethnicity", "nationality", "religion",
    "age", "disability", "marital", "orientation", "color", "caste",
    "tribe", "citizen", "native", "immigrant", "pregnant", "veteran"
]

def infer_sensitive_attributes(df: pd.DataFrame, target_col: str) -> list:
    """Heuristically detect sensitive/protected attribute columns."""
    found = []
    for col in df.columns:
        if col == target_col:
            continue
        col_l = col.lower()
        for kw in SENSITIVE_KEYWORDS:
            if kw in col_l:
                found.append(col)
                break
    if found:
        print(f"[SENSITIVE] Detected sensitive attributes: {found}")
    else:
        print("[SENSITIVE] No sensitive attributes auto-detected. Using column with lowest cardinality (>1 unique).")
        candidates = [
            c for c in df.columns
            if c != target_col and 1 < df[c].nunique() <= 10
        ]
        if candidates:
            found = [candidates[0]]
            print(f"[SENSITIVE] Fallback sensitive attribute: {found}")
    return found


# ─────────────────────────────────────────────
# 4. PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(
    df: pd.DataFrame,
    target_col: str,
    sensitive_cols: list
) -> tuple:
    """
    Handle missing values, encode categoricals, scale numerics.
    Returns: X, y, sensitive_df, scaler, encoders, feature_names
    """
    df = df.copy()

    # Drop rows where target is missing
    df = df.dropna(subset=[target_col])

    # Separate target
    y_raw = df[target_col].copy()
    X_df = df.drop(columns=[target_col])

    # Keep sensitive columns separately before encoding
    sensitive_df = df[sensitive_cols].copy() if sensitive_cols else pd.DataFrame()

    # Encode target if categorical
    target_encoder = None
    if y_raw.dtype == object or str(y_raw.dtype) == "category":
        target_encoder = LabelEncoder()
        y = pd.Series(target_encoder.fit_transform(y_raw.astype(str)), name=target_col)
        print(f"[PREPROCESS] Target classes: {dict(enumerate(target_encoder.classes_))}")
    else:
        y = y_raw.reset_index(drop=True)
        # Binarize if needed
        if y.nunique() > 2:
            median_val = y.median()
            y = (y > median_val).astype(int)
            print(f"[PREPROCESS] Continuous target binarized at median={median_val:.2f}")

    y = y.reset_index(drop=True)

    # Identify column types
    cat_cols = X_df.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()

    # Fill missing values
    for c in cat_cols:
        X_df[c] = X_df[c].fillna(X_df[c].mode()[0] if not X_df[c].mode().empty else "unknown")
    # Safe numeric conversion
    for c in num_cols:
        X_df[c] = pd.to_numeric(X_df[c], errors='coerce')
        X_df[c] = X_df[c].fillna(X_df[c].median())

    # Encode categoricals
    encoders = {}
    for c in cat_cols:
        le = LabelEncoder()
        X_df[c] = le.fit_transform(X_df[c].astype(str))
        encoders[c] = le

    # Scale numerics
    scaler = StandardScaler()
    if num_cols:
        X_df[num_cols] = scaler.fit_transform(X_df[num_cols])

    X = X_df.reset_index(drop=True)

    # Encode sensitive_df for grouping
    for c in sensitive_df.columns:
        if sensitive_df[c].dtype == object or str(sensitive_df[c].dtype) == "category":
            sensitive_df[c] = LabelEncoder().fit_transform(sensitive_df[c].astype(str))
    sensitive_df = sensitive_df.reset_index(drop=True)

    print(f"[PREPROCESS] Features: {X.shape[1]}, Samples: {X.shape[0]}")
    return X, y, sensitive_df, scaler, encoders, list(X.columns), target_encoder


# ─────────────────────────────────────────────
# 5. MODEL TRAINING
# ─────────────────────────────────────────────

def train_model(X, y, model_type: str = "auto") -> tuple:
    """Train classifier and return model + split data."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if y.nunique() <= 20 else None
    )

    n_samples = len(X_train)
    if model_type == "auto":
        model_type = "logistic" if n_samples < 5000 else "rf"

    if model_type == "logistic":
        model = LogisticRegression(max_iter=1000, random_state=42)
        model_name = "Logistic Regression"
    else:
        model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        model_name = "Random Forest"

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    print(f"\n[MODEL] Trained: {model_name}")
    print(f"[MODEL] Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

    return model, model_name, X_train, X_test, y_train, y_test, y_pred, acc, report


# ─────────────────────────────────────────────
# 6. FAIRNESS METRICS
# ─────────────────────────────────────────────

BIAS_THRESHOLDS = {
    "demographic_parity_difference": 0.1,
    "disparate_impact": 0.8,   # below this = biased
    "equalized_odds_difference": 0.1
}

def compute_fairness_metrics(y_test, y_pred, sensitive_df, sensitive_cols, X_test_index):
    if not FAIRLEARN_AVAILABLE:
        return {}, {}

    results = {}
    for col in sensitive_cols:
        if col not in sensitive_df.columns:
            continue

        s_attr = sensitive_df.loc[X_test_index, col].reset_index(drop=True)
        y_t = y_test.reset_index(drop=True)
        y_p = pd.Series(y_pred).reset_index(drop=True)

        # Skip if fewer than 2 unique groups in test set
        if s_attr.nunique() < 2:
            print(f"[FAIRNESS] Skipping '{col}' — only 1 group in test set")
            continue

        try:
            dpd = demographic_parity_difference(y_t, y_p, sensitive_features=s_attr)
            dpr = demographic_parity_ratio(y_t, y_p, sensitive_features=s_attr)
            eod = equalized_odds_difference(y_t, y_p, sensitive_features=s_attr)
        except Exception as e:
            print(f"[FAIRNESS] Could not compute metrics for '{col}': {e}")
            continue

        group_rates = {}
        for grp in s_attr.unique():
            mask = s_attr == grp
            rate = y_p[mask].mean()
            group_rates[str(grp)] = round(float(rate), 4)

        results[col] = {
            "demographic_parity_difference": round(float(dpd), 4),
            "disparate_impact_ratio": round(float(dpr), 4),
            "equalized_odds_difference": round(float(eod), 4),
            "group_positive_rates": group_rates
        }

    return results

def assess_bias(metrics: dict) -> dict:
    """Determine bias level and disadvantaged groups."""
    assessments = {}
    for col, m in metrics.items():
        issues = []
        risk = "Low"

        dpd = abs(m["demographic_parity_difference"])
        dpr = m["disparate_impact_ratio"]
        eod = abs(m["equalized_odds_difference"])

        if dpd > BIAS_THRESHOLDS["demographic_parity_difference"]:
            issues.append(f"Demographic parity difference = {dpd:.3f} (threshold: {BIAS_THRESHOLDS['demographic_parity_difference']})")
            risk = "High" if dpd > 0.2 else "Medium"

        if dpr < BIAS_THRESHOLDS["disparate_impact"]:
            issues.append(f"Disparate impact ratio = {dpr:.3f} (threshold: ≥{BIAS_THRESHOLDS['disparate_impact']} — 80% rule violation)")
            risk = "High"

        if eod > BIAS_THRESHOLDS["equalized_odds_difference"]:
            issues.append(f"Equalized odds difference = {eod:.3f} (threshold: {BIAS_THRESHOLDS['equalized_odds_difference']})")
            if risk == "Low":
                risk = "Medium"

        # Identify disadvantaged group
        rates = m["group_positive_rates"]
        if rates:
            disadvantaged = min(rates, key=rates.get)
            advantaged = max(rates, key=rates.get)
        else:
            disadvantaged = advantaged = "unknown"

        assessments[col] = {
            "risk_level": risk,
            "bias_detected": len(issues) > 0,
            "issues": issues,
            "disadvantaged_group": disadvantaged,
            "advantaged_group": advantaged,
            "suggested_actions": generate_suggestions(risk, issues)
        }

    return assessments


def generate_suggestions(risk: str, issues: list) -> list:
    """Human-readable remediation suggestions."""
    suggestions = []
    if risk == "High":
        suggestions.append("URGENT: Apply bias mitigation before deploying this model.")
        suggestions.append("Consider Exponentiated Gradient or Adversarial Debiasing.")
        suggestions.append("Audit training data for historical underrepresentation.")
    elif risk == "Medium":
        suggestions.append("Review training data composition for the sensitive attribute.")
        suggestions.append("Apply reweighing or resampling to balance group outcomes.")
        suggestions.append("Consider fairness constraints during model training.")
    else:
        suggestions.append("Model appears fair on measured metrics. Continue monitoring.")

    if any("80%" in i for i in issues):
        suggestions.append("Disparate impact violates the 4/5ths rule — high legal risk in hiring/lending contexts.")

    return suggestions


# ─────────────────────────────────────────────
# 7. BIAS MITIGATION
# ─────────────────────────────────────────────

def mitigate_bias(X_train, X_test, y_train, y_test, sensitive_df, sensitive_cols):
    """Apply Exponentiated Gradient mitigation and return new predictions."""
    if not FAIRLEARN_AVAILABLE or not sensitive_cols:
        print("[MITIGATION] Skipped (fairlearn unavailable or no sensitive cols)")
        return None, None

    col = sensitive_cols[0]
    if col not in sensitive_df.columns:
        return None, None

    s_train = sensitive_df.loc[X_train.index, col].reset_index(drop=True)
    s_test = sensitive_df.loc[X_test.index, col].reset_index(drop=True)

    base_clf = LogisticRegression(max_iter=1000, random_state=42)
    mitigator = ExponentiatedGradient(base_clf, constraints=DemographicParity(), eps=0.01)

    try:
        mitigator.fit(X_train, y_train, sensitive_features=s_train)
        y_pred_mitigated = mitigator.predict(X_test)
        acc_mitigated = accuracy_score(y_test, y_pred_mitigated)
        print(f"[MITIGATION] Exponentiated Gradient applied. New accuracy: {acc_mitigated:.4f}")
        return mitigator, y_pred_mitigated
    except Exception as e:
        print(f"[MITIGATION] Failed: {e}")
        return None, None


# ─────────────────────────────────────────────
# 8. SAVE ARTIFACTS
# ─────────────────────────────────────────────

def save_artifacts(model, scaler, encoders, target_encoder, output_dir: str = "."):
    """Persist model and preprocessing objects."""
    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(model, os.path.join(output_dir, "model.pkl"))
    joblib.dump(scaler, os.path.join(output_dir, "scaler.pkl"))
    joblib.dump(encoders, os.path.join(output_dir, "encoders.pkl"))
    if target_encoder:
        joblib.dump(target_encoder, os.path.join(output_dir, "target_encoder.pkl"))
    print(f"\n[SAVE] Artifacts saved to '{output_dir}/'")


# ─────────────────────────────────────────────
# 9. PREDICT ON NEW DATA
# ─────────────────────────────────────────────

def predict_new(
    new_data: dict,
    model_path: str = "model.pkl",
    scaler_path: str = "scaler.pkl",
    encoders_path: str = "encoders.pkl",
    feature_names: list = None
) -> dict:
    """
    Predict on a single new record.
    new_data: dict of {column_name: value}
    """
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    encoders = joblib.load(encoders_path)

    row = pd.DataFrame([new_data])

    for col, le in encoders.items():
        if col in row.columns:
            val = str(row[col].iloc[0])
            if val in le.classes_:
                row[col] = le.transform([val])
            else:
                row[col] = -1  # unseen category

    num_cols = [c for c in row.select_dtypes(include=[np.number]).columns]
    if num_cols:
        row[num_cols] = scaler.transform(row[num_cols])

    if feature_names:
        for c in feature_names:
            if c not in row.columns:
                row[c] = 0
        row = row[feature_names]

    prediction = int(model.predict(row)[0])
    proba = model.predict_proba(row)[0].tolist() if hasattr(model, "predict_proba") else None

    return {"prediction": prediction, "probabilities": proba}


# ─────────────────────────────────────────────
# 10. STRUCTURED REPORT + JSON
# ─────────────────────────────────────────────

def build_report(
    model_name, acc, classification_rep,
    fairness_metrics, bias_assessments,
    acc_before=None, acc_after=None,
    metrics_before=None, metrics_after=None
) -> dict:
    """Compile all results into a structured dict."""
    overall_risk = "Low"
    for col, a in bias_assessments.items():
        r = a["risk_level"]
        if r == "High":
            overall_risk = "High"
        elif r == "Medium" and overall_risk != "High":
            overall_risk = "Medium"

    report = {
        "model": {
            "name": model_name,
            "accuracy": round(acc, 4),
            "classification_report": classification_rep
        },
        "fairness": {
            "metrics": fairness_metrics,
            "assessments": bias_assessments,
            "overall_risk": overall_risk
        }
    }

    if acc_before is not None and acc_after is not None:
        report["mitigation"] = {
            "technique": "Exponentiated Gradient (DemographicParity)",
            "accuracy_before": round(acc_before, 4),
            "accuracy_after": round(acc_after, 4),
            "metrics_before": metrics_before,
            "metrics_after": metrics_after
        }

    return report


def print_report(report: dict):
    """Pretty-print structured fairness report."""
    print("\n" + "═"*60)
    print("  FAIRNESS AUDIT REPORT")
    print("═"*60)

    m = report["model"]
    print(f"\n  MODEL: {m['name']}")
    print(f"  ACCURACY: {m['accuracy']:.4f}")

    f = report["fairness"]
    print(f"\n  OVERALL RISK LEVEL: ► {f['overall_risk']} ◄")

    for col, assessment in f["assessments"].items():
        print(f"\n  ─── Sensitive Attribute: '{col}' ───")
        print(f"  Risk Level       : {assessment['risk_level']}")
        print(f"  Bias Detected    : {assessment['bias_detected']}")
        print(f"  Disadvantaged Grp: Group {assessment['disadvantaged_group']}")
        if assessment["issues"]:
            print("  Issues Found:")
            for issue in assessment["issues"]:
                print(f"    • {issue}")
        print("  Suggested Actions:")
        for action in assessment["suggested_actions"]:
            print(f"    → {action}")

    metrics = f["metrics"]
    if metrics:
        print("\n  FAIRNESS METRICS:")
        for col, m_vals in metrics.items():
            print(f"  [{col}]")
            print(f"    Demographic Parity Diff : {m_vals['demographic_parity_difference']}")
            print(f"    Disparate Impact Ratio  : {m_vals['disparate_impact_ratio']}")
            print(f"    Equalized Odds Diff     : {m_vals['equalized_odds_difference']}")
            print(f"    Group Positive Rates    : {m_vals['group_positive_rates']}")

    if "mitigation" in report:
        mit = report["mitigation"]
        print(f"\n  MITIGATION ({mit['technique']}):")
        print(f"    Accuracy Before : {mit['accuracy_before']:.4f}")
        print(f"    Accuracy After  : {mit['accuracy_after']:.4f}")

    print("\n" + "═"*60)


# ─────────────────────────────────────────────
# 11. MAIN PIPELINE
# ─────────────────────────────────────────────

def run_fairness_audit(
    filepath: str,
    target_col: str = None,
    sensitive_cols: list = None,
    model_type: str = "auto",
    output_dir: str = "fairness_audit_output",
    apply_mitigation: bool = True
) -> dict:
    """
    Full fairness audit pipeline.

    Parameters:
        filepath        : Path to CSV dataset
        target_col      : Target column name (auto-detected if None)
        sensitive_cols  : List of sensitive attribute columns (auto-detected if None)
        model_type      : 'logistic', 'rf', or 'auto'
        output_dir      : Directory to save model artifacts
        apply_mitigation: Whether to apply bias mitigation

    Returns:
        dict: Full structured audit report (also printed + saved as JSON)
    """
    # Load
    df = load_dataset(filepath)

    # Detect target
    if target_col is None:
        target_col = infer_target_column(df)

    # Detect sensitive attributes
    if sensitive_cols is None:
        sensitive_cols = infer_sensitive_attributes(df, target_col)

    # Preprocess
    X, y, sensitive_df, scaler, encoders, feature_names, target_encoder = preprocess(
        df, target_col, sensitive_cols
    )

    # Train model
    (model, model_name, X_train, X_test, y_train,
     y_test, y_pred, acc, cls_report) = train_model(X, y, model_type)

    # Fairness metrics — BEFORE mitigation
    metrics_before = compute_fairness_metrics(
        y_test, y_pred, sensitive_df, sensitive_cols, X_test.index
    )
    bias_assessments = assess_bias(metrics_before)

    # Mitigation
    mitigated_model = None
    metrics_after = None
    acc_after = None

    if apply_mitigation and FAIRLEARN_AVAILABLE and sensitive_cols:
        mitigated_model, y_pred_mit = mitigate_bias(
            X_train, X_test, y_train, y_test, sensitive_df, sensitive_cols
        )
        if y_pred_mit is not None:
            acc_after = accuracy_score(y_test, y_pred_mit)
            metrics_after = compute_fairness_metrics(
                y_test, y_pred_mit, sensitive_df, sensitive_cols, X_test.index
            )

    # Build report
    report = build_report(
        model_name, acc, cls_report,
        metrics_before, bias_assessments,
        acc_before=acc if acc_after is not None else None,
        acc_after=acc_after,
        metrics_before=metrics_before,
        metrics_after=metrics_after
    )

    # Print
    print_report(report)

    # Save artifacts
    save_artifacts(model, scaler, encoders, target_encoder, output_dir)

    # Save JSON report
    report_path = os.path.join(output_dir, "fairness_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"[SAVE] JSON report saved to '{report_path}'")

    return report


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    # ── Google Colab / demo: auto-generate sample dataset if no file given ──
    if len(sys.argv) < 2:
        print("[DEMO] No dataset path provided. Generating synthetic dataset...")
        np.random.seed(42)
        n = 1000
        demo_df = pd.DataFrame({
            "age": np.random.randint(22, 65, n),
            "gender": np.random.choice(["Male", "Female"], n, p=[0.55, 0.45]),
            "race": np.random.choice(["White", "Black", "Hispanic", "Asian"], n),
            "education_years": np.random.randint(8, 20, n),
            "hours_per_week": np.random.randint(20, 60, n),
            "income": (
                (np.random.rand(n) > 0.55).astype(int) *
                (np.random.rand(n) > 0.30).astype(int)
            )
        })
        # Introduce bias: Males get income=1 more often
        male_mask = demo_df["gender"] == "Male"
        demo_df.loc[male_mask, "income"] = (np.random.rand(male_mask.sum()) > 0.35).astype(int)
        demo_df.loc[~male_mask, "income"] = (np.random.rand((~male_mask).sum()) > 0.65).astype(int)

        demo_path = "demo_income_dataset.csv"
        demo_df.to_csv(demo_path, index=False)
        filepath = demo_path
    else:
        filepath = sys.argv[1]

    report = run_fairness_audit(
        filepath=filepath,
        target_col=None,          # auto-detect
        sensitive_cols=None,      # auto-detect
        model_type="auto",
        output_dir="fairness_audit_output",
        apply_mitigation=True
    )

    print("\n[DONE] Full JSON report:")
    print(json.dumps(report, indent=2, default=str))