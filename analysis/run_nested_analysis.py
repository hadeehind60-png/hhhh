#!/usr/bin/env python3
"""Reanalyse respondent-level survey data; never manufactures study observations.

This script compares regression pipelines with nested cross-validation,
corrected paired comparisons and held-out permutation importance. Inputs are
supplied locally. See ../README.md for execution instructions.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, ParameterGrid, RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

FEATURES = [
    "artificial_intelligence", "cybersecurity", "big_data",
    "digital_infrastructure", "digital_leadership",
]
TARGET = "environmental_performance"
MODEL_ORDER = ["OLS", "Ridge", "SVR_RBF", "Random_Forest", "Gradient_Boosting"]
MODEL_LABELS = {
    "OLS": "Multiple Linear Regression", "Ridge": "Ridge Regression",
    "SVR_RBF": "SVR (RBF)", "Random_Forest": "Random Forest",
    "Gradient_Boosting": "Gradient Boosting",
}


def json_ready(value):
    """Write strict JSON, with undefined numeric values represented as null."""
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_ready(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(json_ready(value), indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def holm_adjust(p_values):
    """Holm's step-down adjustment; undefined tests remain in the family size."""
    p = np.asarray(p_values, dtype=float)
    # Treat undefined p values as 1 for adjustment, then restore undefined values.
    # This conservatively retains the prespecified four-comparison family.
    invalid = ~np.isfinite(p)
    work = np.where(invalid, 1.0, p)
    order = np.argsort(work, kind="stable")
    ranked = np.minimum(1.0, (len(p) - np.arange(len(p))) * work[order])
    adjusted = np.empty_like(work)
    adjusted[order] = np.maximum.accumulate(ranked)
    adjusted[invalid] = np.nan
    return adjusted


def corrected_resampled_test(differences, test_train_ratios):
    """Approximate two-sided corrected t test on paired outer-fold MSE losses.

    d_i = MSE_other,i - MSE_Ridge,i; positive values favour Ridge.
    SE = sqrt((1/J + mean(n_test,i/n_train,i)) * sample_variance(d)).
    The mean ratio handles unequal fold sizes (74 is not divisible by 5).
    This is an approximate repeated-k-fold adaptation, not an exact test.
    """
    d = np.asarray(differences, dtype=float)
    ratios = np.asarray(test_train_ratios, dtype=float)
    if len(d) < 2 or len(d) != len(ratios) or not np.isfinite(d).all():
        raise ValueError("The corrected test requires at least two paired finite losses.")
    j = len(d)
    mean_d = float(d.mean())
    variance = float(d.var(ddof=1))
    ratio = float(ratios.mean())
    se = float(np.sqrt((1.0 / j + ratio) * variance))
    result = dict(n_paired_folds=j, df=j - 1, mean_mse_other_minus_ridge=mean_d,
                  sample_variance_of_differences=variance,
                  mean_test_train_ratio=ratio, corrected_se=se)
    if se <= np.finfo(float).eps:
        # A degenerate empirical variance cannot support this t approximation.
        result.update(t_statistic=np.nan, p_two_sided=np.nan,
                      ci95_low=np.nan, ci95_high=np.nan,
                      test_status="undefined_zero_variance")
    else:
        t_stat = mean_d / se
        critical = float(stats.t.ppf(0.975, df=j - 1))
        result.update(t_statistic=t_stat,
                      p_two_sided=float(2.0 * stats.t.sf(abs(t_stat), df=j - 1)),
                      ci95_low=mean_d - critical * se,
                      ci95_high=mean_d + critical * se, test_status="approximate")
    return result


def model_specs(seed, smoke=False):
    """Fixed reanalysis grids; nothing is selected using outer-test results."""
    scaled = lambda model: Pipeline([("scale", StandardScaler()), ("model", model)])
    specs = {
        "OLS": (scaled(LinearRegression()), {}),
        "Ridge": (scaled(Ridge()), {"model__alpha": np.logspace(-4, 4, 17).tolist()}),
        "SVR_RBF": (scaled(SVR(kernel="rbf")), {
            "model__C": [0.1, 1.0, 10.0, 100.0],
            "model__gamma": ["scale", 0.01, 0.1, 1.0],
            "model__epsilon": [0.05, 0.1, 0.2],
        }),
        "Random_Forest": (Pipeline([("model", RandomForestRegressor(
            n_estimators=200, max_features=1.0, random_state=seed, n_jobs=1))]), {
                "model__max_depth": [2, 4, None],
                "model__min_samples_leaf": [2, 5],
        }),
        "Gradient_Boosting": (Pipeline([("model", GradientBoostingRegressor(
            loss="squared_error", min_samples_leaf=3, random_state=seed))]), {
                "model__n_estimators": [50, 150],
                "model__learning_rate": [0.03, 0.1],
                "model__max_depth": [1, 2],
        }),
    }
    if smoke:
        specs["Ridge"][1]["model__alpha"] = [0.1, 10.0]
        specs["SVR_RBF"][1].update(model__C=[0.1, 1.0], model__gamma=["scale"],
                                     model__epsilon=[0.1])
        specs["Random_Forest"][0].set_params(model__n_estimators=10)
        specs["Random_Forest"][1].update(model__max_depth=[2],
                                           model__min_samples_leaf=[2, 5])
        specs["Gradient_Boosting"][1].update(model__n_estimators=[10],
                                               model__learning_rate=[0.1],
                                               model__max_depth=[1, 2])
    return specs


def load_data(args):
    path = args.data.resolve()
    if path.suffix.lower() == ".csv":
        raw = pd.read_csv(path, sep=args.delimiter, encoding="utf-8-sig")
    elif path.suffix.lower() in {".xlsx", ".xlsm"}:
        sheet = int(args.sheet) if str(args.sheet).isdigit() else args.sheet
        raw = pd.read_excel(path, sheet_name=sheet, engine="openpyxl")
    else:
        raise ValueError("Use a CSV or XLSX file; export SPSS data to either format.")
    if args.column_map:
        mapping = json.loads(args.column_map.read_text(encoding="utf-8-sig"))
        if not isinstance(mapping, dict) or set(mapping) - set(FEATURES + [TARGET, "respondent_id"]):
            raise ValueError("Column-map keys must be the documented canonical column names.")
    else:
        mapping = {}
    names = {canonical: mapping.get(canonical, canonical) for canonical in FEATURES + [TARGET]}
    if len(set(names.values())) != len(names):
        raise ValueError("Predictors and target must use different source columns.")
    missing = [col for col in names.values() if col not in raw.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    data = raw[list(names.values())].rename(columns={v: k for k, v in names.items()})
    data = data.apply(pd.to_numeric, errors="raise")
    if len(data) != args.expected_n:
        raise ValueError(f"Expected {args.expected_n} rows, found {len(data)}. Check the original data; "
                         "use --expected-n only when the analysis sample is intentionally different.")
    if data.isna().any().any() or not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("Missing or non-finite values found. No rows are silently dropped or imputed.")
    if (data.lt(1) | data.gt(5)).any().any():
        raise ValueError("Composite means must be on the documented 1–5 scale.")
    if data[TARGET].nunique() < 2:
        raise ValueError("The target is constant; R² and predictive comparisons are not meaningful.")
    id_name = mapping.get("respondent_id", "respondent_id")
    if id_name in raw.columns:
        ids = raw[id_name]
        if ids.isna().any() or ids.astype(str).duplicated().any():
            raise ValueError("respondent_id must be non-missing and unique.")
        if ids.astype(str).str.strip().eq("").any():
            raise ValueError("respondent_id cannot be empty.")
        id_note = "Unique input respondent IDs validated; exported logs use row positions only."
    else:
        id_note = "No respondent_id column supplied; one independent respondent per row must be confirmed."
    findings = {
        "n_rows": len(data), "expected_n": args.expected_n,
        "features": FEATURES, "target": TARGET, "column_mapping": names,
        "missing_values": 0, "nonfinite_values": 0, "range_check": "all values in [1, 5]",
        "constant_predictors": [col for col in FEATURES if data[col].nunique() == 1],
        "duplicate_six_value_rows": int(data.duplicated().sum()), "respondent_id_check": id_note,
        "data_mean": data.mean().to_dict(), "data_sample_sd": data.std(ddof=1).to_dict(),
        "canonical_data_sha256": hashlib.sha256(data.to_csv(index=False).encode()).hexdigest(),
        "assumptions_not_verified_by_code": [
            "Data are authentic respondent records with correctly coded composite means.",
            "Rows represent independent respondents, without unmodelled grouping or repeated measurements.",
            "Predictor items and target items are disjoint; reverse coding follows the original questionnaire.",
        ],
    }
    return data, findings


def scores(y_true, prediction):
    mse = float(mean_squared_error(y_true, prediction))
    # Do not replace an undefined R² by an artificial finite score.
    r2 = float(r2_score(y_true, prediction, force_finite=False)) if np.var(y_true) > 0 else np.nan
    return dict(r2=r2, mae=float(mean_absolute_error(y_true, prediction)), mse=mse, rmse=math.sqrt(mse))


def save_csv(output, name, rows, mode):
    df = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.insert(0, "analysis_mode", mode)
    df.to_csv(output / name, index=False, float_format="%.12g", encoding="utf-8-sig")


def run(args):
    started = time.perf_counter()
    if args.smoke:
        args.repeats, args.inner_folds, args.permutations = 1, 2, 3
    if args.outer_folds < 2 or args.inner_folds < 2 or args.repeats < 1 or args.permutations < 1:
        raise ValueError("Folds must be >= 2; repetitions and permutations must be >= 1.")
    if not 0 <= args.seed < 2**31 or args.n_jobs == 0:
        raise ValueError("Use 0 <= seed < 2**31 and a nonzero n_jobs value.")
    data, validation = load_data(args)
    if len(data) // args.outer_folds < 2:
        raise ValueError("Every outer test fold must have at least two observations.")
    smallest_outer_train = len(data) - math.ceil(len(data) / args.outer_folds)
    if smallest_outer_train // args.inner_folds < 2:
        raise ValueError("Every inner validation fold must have at least two observations.")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("The output folder is not empty. Choose a fresh folder to preserve earlier runs.")
    output.mkdir(parents=True, exist_ok=True)
    mode = "SMOKE_TEST_NOT_FOR_PUBLICATION" if args.smoke else "REQUESTED_REANALYSIS"
    seed32 = lambda offset: int((args.seed + offset) % (2**32 - 1))
    specs = model_specs(args.seed, args.smoke)
    manifest = {
        "status": "running", "analysis_mode": mode,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "source_data_filename": args.data.name, "source_data_sha256": sha256(args.data),
        "analysis_script_sha256": sha256(__file__),
        "python_version": platform.python_version(), "platform": platform.platform(),
        "package_versions": {name: importlib.metadata.version(name) for name in
                             ["numpy", "pandas", "scipy", "scikit-learn", "openpyxl", "joblib", "threadpoolctl"]},
        "configuration": vars(args), "inner_selection_metric": "negative mean squared error",
        "primary_comparison_metric": "paired outer-test mean squared error",
        "comparison_reference": "Ridge", "multiplicity_family": "four Ridge-versus-other comparisons",
        "corrected_test": {
            "alternative": "two-sided", "difference": "MSE_other - MSE_Ridge (positive favours Ridge)",
            "variance_formula": "(1/J + mean(n_test/n_train)) * sample_variance(d)",
            "degrees_of_freedom": "J - 1", "multiplicity_adjustment": "Holm",
            "intervals": "approximate pairwise 95% intervals, not multiplicity-adjusted",
            "qualification": "Approximate repeated-k-fold adaptation; fold results are dependent.",
        },
        "grids": {name: grid for name, (_, grid) in specs.items()},
        "base_estimator_parameters": {name: estimator.get_params(deep=True) for name, (estimator, _) in specs.items()},
        "grid_candidate_counts": {name: len(ParameterGrid(grid)) for name, (_, grid) in specs.items()},
        "provenance_note": "New documented reanalysis; does not reproduce the unspecified original Table 5 split.",
        "interpretation": [
            "Outer-fold SD is descriptive variability, not a standard error or confidence interval.",
            "Non-significant model differences do not establish equivalence.",
            "Ridge comparisons are exploratory because Ridge was selected after earlier results were seen.",
            "Permutation importance describes this fitted pipeline and may be affected by correlated predictors.",
            "This survey target is perceived environmental performance, not measured plant emissions or energy.",
        ],
    }
    # Estimator instances themselves are not JSON serializable; retain their repr
    # in addition to all primitive base parameters and exact package versions.
    for parameters in manifest["base_estimator_parameters"].values():
        for key, value in list(parameters.items()):
            if not isinstance(value, (str, int, float, bool, type(None), list, tuple, dict)):
                parameters[key] = repr(value)
        if "steps" in parameters:
            parameters["steps"] = [(name, repr(est)) for name, est in parameters["steps"]]
    write_json(output / "run_manifest.json", manifest)
    write_json(output / "data_validation.json", validation)
    X, y = data[FEATURES], data[TARGET].to_numpy()
    outer = list(RepeatedKFold(n_splits=args.outer_folds, n_repeats=args.repeats,
                               random_state=args.seed).split(X, y))
    # All models receive the exact same materialized outer and inner partitions.
    partitions, fold_metrics, predictions, tuning_rows, permutation_rows = [], [], [], [], []
    fit_rows, ridge_coefficient_rows = [], []
    warnings_record = []
    try:
        with warnings.catch_warnings(record=True) as recorded, threadpool_limits(limits=1):
            warnings.simplefilter("always")
            for split_id, (train, test) in enumerate(outer):
                repeat_id = split_id // args.outer_folds + 1
                fold_id = split_id % args.outer_folds + 1
                inner_seed = seed32(10000 + split_id)
                inner = list(KFold(n_splits=args.inner_folds, shuffle=True,
                                   random_state=inner_seed).split(X.iloc[train], y[train]))
                partitions.append({
                    "split_id": split_id, "repeat": repeat_id, "fold": fold_id,
                    "outer_train_row_indices_0based": train.tolist(),
                    "outer_test_row_indices_0based": test.tolist(), "inner_seed": inner_seed,
                    "inner_folds": [{"train_row_indices_0based": train[it].tolist(),
                                     "validation_row_indices_0based": train[iv].tolist()}
                                    for it, iv in inner],
                })
                for name in MODEL_ORDER:
                    estimator, grid = specs[name]
                    estimator = clone(estimator)
                    if name in {"Random_Forest", "Gradient_Boosting"}:
                        estimator.set_params(model__random_state=seed32(20000 + split_id))
                    model_start = time.perf_counter()
                    if grid:
                        search = GridSearchCV(estimator, grid, scoring="neg_mean_squared_error",
                                              cv=inner, refit=True, n_jobs=args.n_jobs,
                                              error_score="raise", return_train_score=False)
                        search.fit(X.iloc[train], y[train])
                        fitted, best_params = search.best_estimator_, search.best_params_
                        inner_mse = -float(search.best_score_)
                        for candidate_id, params in enumerate(search.cv_results_["params"]):
                            record = dict(split_id=split_id, repeat=repeat_id, fold=fold_id,
                                          model=name, candidate_id=candidate_id,
                                          params=json.dumps(params, sort_keys=True),
                                          mean_inner_mse=-search.cv_results_["mean_test_score"][candidate_id],
                                          sd_inner_mse=search.cv_results_["std_test_score"][candidate_id],
                                          selected=(candidate_id == search.best_index_))
                            for inner_id in range(args.inner_folds):
                                record[f"inner_fold_{inner_id + 1}_mse"] = -search.cv_results_[f"split{inner_id}_test_score"][candidate_id]
                            tuning_rows.append(record)
                    else:
                        fitted = estimator.fit(X.iloc[train], y[train])
                        best_params, inner_mse = {}, np.nan
                    prediction = fitted.predict(X.iloc[test])
                    metric = scores(y[test], prediction)
                    fold_metrics.append(dict(split_id=split_id, repeat=repeat_id, fold=fold_id,
                                             model=name, n_train=len(train), n_test=len(test), **metric))
                    fit_rows.append(dict(split_id=split_id, model=name,
                                         selected_parameters=json.dumps(best_params, sort_keys=True),
                                         inner_selection_mse=inner_mse,
                                         elapsed_seconds=time.perf_counter() - model_start))
                    for row, truth, pred in zip(test, y[test], prediction):
                        predictions.append(dict(split_id=split_id, repeat=repeat_id, fold=fold_id,
                                                model=name, row_index_0based=int(row),
                                                observed=float(truth), predicted=float(pred)))
                    if name == "Ridge":
                        # Positive importance is an INCREASE in held-out MSE after
                        # shuffling one predictor, never training-set importance.
                        perm = permutation_importance(fitted, X.iloc[test], y[test],
                                                      scoring="neg_mean_squared_error",
                                                      n_repeats=args.permutations,
                                                      random_state=seed32(30000 + split_id), n_jobs=args.n_jobs)
                        for feature_id, feature in enumerate(FEATURES):
                            for permutation_id, increase in enumerate(perm.importances[feature_id]):
                                permutation_rows.append(dict(split_id=split_id, repeat=repeat_id,
                                                             fold=fold_id, feature=feature,
                                                             permutation=permutation_id + 1,
                                                             increase_in_test_mse=float(increase)))
                            scaler = fitted.named_steps["scale"]
                            ridge_coefficient_rows.append(dict(
                                split_id=split_id, feature=feature,
                                coefficient_per_scaled_predictor=float(fitted.named_steps["model"].coef_[feature_id]),
                                training_scaler_mean=float(scaler.mean_[feature_id]),
                                training_scaler_scale=float(scaler.scale_[feature_id])))
                    print(f"[{split_id + 1}/{len(outer)}] {name}: outer MSE={metric['mse']:.6f}", flush=True)
            warnings_record = list(dict.fromkeys(f"{w.category.__name__}: {w.message}" for w in recorded))

        folds = pd.DataFrame(fold_metrics)
        summary = []
        for name in MODEL_ORDER:
            group = folds.loc[folds.model == name]
            record = dict(model=name, model_label=MODEL_LABELS[name], n_outer_folds=len(group),
                          n_finite_r2=int(np.isfinite(group.r2).sum()))
            for metric in ["r2", "mae", "rmse", "mse"]:
                values = group[metric].to_numpy()
                # Do not silently discard undefined fold R² values in a headline mean.
                record[f"mean_outer_{metric}"] = float(values.mean()) if np.isfinite(values).all() else np.nan
                record[f"sd_outer_{metric}"] = float(values.std(ddof=1)) if np.isfinite(values).all() else np.nan
            summary.append(record)
        comparisons = []
        ridge = folds.loc[folds.model == "Ridge"].set_index("split_id").sort_index()
        for other in [name for name in MODEL_ORDER if name != "Ridge"]:
            rival = folds.loc[folds.model == other].set_index("split_id").sort_index()
            if not ridge.index.equals(rival.index):
                raise RuntimeError("Unpaired outer-fold results; statistical comparison stopped.")
            result = corrected_resampled_test(rival.mse.to_numpy() - ridge.mse.to_numpy(),
                                               ridge.n_test.to_numpy() / ridge.n_train.to_numpy())
            comparisons.append(dict(reference="Ridge", other_model=other, **result))
        adjusted = holm_adjust([row["p_two_sided"] for row in comparisons])
        for row, p_holm in zip(comparisons, adjusted):
            row["p_holm_four_comparisons"] = p_holm
            row["reject_at_0_05"] = bool(p_holm < 0.05) if np.isfinite(p_holm) else None
        permutation_raw = pd.DataFrame(permutation_rows)
        importance_folds = permutation_raw.groupby(["split_id", "repeat", "fold", "feature"],
                                                   as_index=False).agg(
            mean_increase_in_test_mse=("increase_in_test_mse", "mean"),
            permutation_sd=("increase_in_test_mse", "std"))
        importance_summary = importance_folds.groupby("feature", as_index=False).agg(
            mean_increase_in_test_mse=("mean_increase_in_test_mse", "mean"),
            sd_across_outer_fold_means=("mean_increase_in_test_mse", "std"),
            n_outer_folds=("mean_increase_in_test_mse", "count"))
        importance_summary = importance_summary.sort_values("mean_increase_in_test_mse", ascending=False)
        # Pooled out-of-fold predictions form one complete prediction set per
        # repeat. These metrics differ from the unweighted mean of fold metrics.
        per_repeat = []
        predictions_df = pd.DataFrame(predictions)
        for (repeat_id, name), group in predictions_df.groupby(["repeat", "model"]):
            if len(group) != len(data) or group.row_index_0based.nunique() != len(data):
                raise RuntimeError("A repeat is not a complete out-of-fold prediction set.")
            per_repeat.append(dict(repeat=repeat_id, model=name,
                                   **scores(group.observed.to_numpy(), group.predicted.to_numpy())))
        exports = {
            "table5_nested_results.csv": summary,
            "paired_corrected_tests.csv": comparisons,
            "ridge_permutation_importance.csv": importance_summary,
            "outer_fold_metrics.csv": fold_metrics,
            "outer_predictions.csv": predictions_df,
            "inner_grid_results.csv": tuning_rows,
            "selected_parameters.csv": fit_rows,
            "ridge_permutation_by_fold.csv": importance_folds,
            "ridge_permutation_raw.csv": permutation_raw,
            "ridge_coefficients_and_training_scalers.csv": ridge_coefficient_rows,
            "pooled_oof_metrics_per_repeat.csv": per_repeat,
        }
        for name, rows in exports.items():
            save_csv(output, name, rows, mode)
        write_json(output / "partitions.json", partitions)
        manifest.update(status="complete", completed_utc=datetime.now(timezone.utc).isoformat(),
                        elapsed_seconds=time.perf_counter() - started, warnings=warnings_record,
                        output_files=list(exports) + ["partitions.json", "data_validation.json", "run_manifest.json"])
        write_json(output / "run_manifest.json", manifest)
        print(f"Completed {mode}. Results: {output}", flush=True)
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}",
                        elapsed_seconds=time.perf_counter() - started)
        write_json(output / "run_manifest.json", manifest)
        raise


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="Authentic respondent-level CSV/XLSX file")
    parser.add_argument("--output", type=Path, required=True, help="New or empty output directory")
    parser.add_argument("--column-map", type=Path, help="Optional JSON mapping canonical names to existing columns")
    parser.add_argument("--sheet", default="0", help="Excel sheet name or zero-based index (default 0)")
    parser.add_argument("--delimiter", default=",", help="CSV delimiter (default comma)")
    parser.add_argument("--expected-n", type=int, default=74, help="Expected analysed respondents (default 74)")
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--permutations", type=int, default=30)
    parser.add_argument("--n-jobs", type=int, default=1, help="Grid/permutation workers; -1 uses available CPUs")
    parser.add_argument("--smoke", action="store_true", help="Tiny validation run, marked NOT FOR PUBLICATION")
    return parser.parse_args()


if __name__ == "__main__":
    try:
        run(parse_args())
    except Exception as exc:
        print(f"ANALYSIS STOPPED: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
