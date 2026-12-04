#!/usr/bin/env python3
"""Validate and score a survey workbook without changing the input file.

The output directory contains PRIVATE respondent data. Keep it outside the
public source repository. Input validation and column mappings are defined
in this script; repository-level instructions are in ../README.md.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from scipy import stats

DATA_SHEET = "إدخال البيانات"
GUIDE_SHEET = "دليل الفقرات"
N_EXPECTED = 74
DIMENSIONS = [
    ("digital_infrastructure", "Digital infrastructure", "التحتية الرقمية"),
    ("digital_leadership", "Digital leadership", "القيادة الرقمية"),
    ("artificial_intelligence", "Artificial intelligence", "الذكاء الاصطناعي"),
    ("big_data", "Big data", "البيانات الضخمة"),
    ("cybersecurity", "Cybersecurity", "الأمن السيبراني"),
    ("resource_reduction", "Resource reduction", "استهلاك الموارد"),
    ("air_emission_reduction", "Air-emission reduction", "انبعاثات الهواء"),
    ("waste_reduction", "Polluting-waste reduction", "المخلفات الملوثة"),
    ("energy_conservation", "Energy conservation", "استهلاك الطاقة"),
    ("hazardous_material_reduction", "Hazardous-material reduction", "الخطرة"),
]
FEATURE_ORDER = ["artificial_intelligence", "cybersecurity", "big_data",
                 "digital_infrastructure", "digital_leadership"]
ABBREVIATIONS = ["DI", "DL", "AI", "BD", "CS"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")


def normalize_arabic(value):
    value = str(value or "").translate(str.maketrans("أإآى", "اااي"))
    value = re.sub(r"[\u064b-\u065f\u0670\u0640]", "", value)
    return re.sub(r"[\s\W_]+", "", value, flags=re.UNICODE)


def read_verified_workbook(path):
    wb = load_workbook(path, read_only=True, data_only=False)
    try:
        if DATA_SHEET not in wb or GUIDE_SHEET not in wb:
            raise ValueError("Expected Arabic data and questionnaire-guide sheets are missing.")
        rows = list(wb[DATA_SHEET].iter_rows(values_only=True))
        guide = list(wb[GUIDE_SHEET].iter_rows(values_only=True))
        if len(rows) < 77 or len(guide) < 51:
            raise ValueError("Incomplete data sheet or 50-item questionnaire guide.")
        # Equality punctuation is removed by normalization.
        key = normalize_arabic(rows[1][0])
        if "5اتفقتماما" not in key or "1لااتفقاطلاقا" not in key:
            raise ValueError("The supplied 1–5 response-key labels were not found in A2.")
        headers = rows[2]
        mapping = []
        for item in range(1, 51):
            code, label, anchor = DIMENSIONS[(item - 1) // 5]
            col = item + 5  # zero-based: item 1 is G, item 50 is BD.
            entry = guide[item]
            if entry[0] != item or not isinstance(entry[2], str) or not entry[2].strip():
                raise ValueError(f"Missing/misnumbered questionnaire wording for item {item}.")
            match = re.search(r"ف\s*(\d+)", str(headers[col]))
            if not match or int(match.group(1)) != item:
                raise ValueError(f"Data header item number disagrees at item {item}.")
            if any(normalize_arabic(anchor) not in normalize_arabic(v)
                   for v in (headers[col], entry[1])):
                raise ValueError(f"Dimension labels disagree for item {item}.")
            mapping.append({"item": item, "column": get_column_letter(col + 1),
                            "dimension": code, "dimension_label": label,
                            "guide_dimension_ar": str(entry[1]),
                            "wording_ar": entry[2], "reverse_scored": False})
        ids = [row[0] for row in rows[3:77]]
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               or not float(v).is_integer() for v in ids):
            raise ValueError("Respondent IDs must be integers.")
        ids = [int(v) for v in ids]
        if len(ids) != N_EXPECTED or set(ids) != set(range(1, N_EXPECTED + 1)):
            raise ValueError("Expected exactly 74 distinct questionnaire IDs, 1–74.")
        for row in rows[77:]:
            if row and isinstance(row[0], (int, float)):
                raise ValueError("An additional numbered respondent occurs outside rows 4–77.")
        raw = [list(row[6:56]) for row in rows[3:77]]
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               for row in raw for v in row):
            raise ValueError("All 3,700 responses must be numeric values, not blanks/formulas/text.")
        values = np.asarray(raw, dtype=float)
        if values.shape != (74, 50) or not np.isfinite(values).all():
            raise ValueError("The complete 74 by 50 finite response matrix is required.")
        if np.any((values < 1) | (values > 5) | (values != np.floor(values))):
            raise ValueError("Responses must be integers from 1 through 5.")
        return ids, values, mapping
    finally:
        wb.close()


def cronbach_alpha(values):
    k = values.shape[1]
    total_var = float(values.sum(axis=1).var(ddof=1))
    if total_var <= 0:
        raise ValueError("Cronbach alpha is undefined for a constant total score.")
    return float(k / (k - 1) * (1 - values.var(axis=0, ddof=1).sum() / total_var))


def ols_audit(x, y, predictor_names, model_id, outcome):
    design = np.column_stack([np.ones(len(y)), x])
    n, n_parameters = design.shape
    if np.linalg.matrix_rank(design) != n_parameters:
        raise ValueError(f"Rank-deficient design in {model_id}; inspect the data.")
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ coef
    sse = float(residual @ residual)
    sst = float(np.sum((y - y.mean()) ** 2))
    df_model, df_resid = n_parameters - 1, n - n_parameters
    if sst <= 0 or sse <= 0:
        raise ValueError(f"Degenerate outcome/residual variance in {model_id}.")
    r2 = 1 - sse / sst
    mse = sse / df_resid
    se = np.sqrt(np.diag(mse * np.linalg.inv(design.T @ design)))
    t_value = coef / se
    p_value = 2 * stats.t.sf(np.abs(t_value), df_resid)
    f_value = (r2 / df_model) / ((1 - r2) / df_resid)
    critical_t = stats.t.ppf(.975, df_resid)
    coefficient_rows = []
    for i, name in enumerate(["intercept"] + predictor_names):
        coefficient_rows.append({
            "model_id": model_id, "outcome": outcome, "predictor": name,
            "B": float(coef[i]), "SE": float(se[i]), "t": float(t_value[i]),
            "p": float(p_value[i]), "ci95_low": float(coef[i] - critical_t * se[i]),
            "ci95_high": float(coef[i] + critical_t * se[i]),
            "standardized_beta": None if i == 0 else float(coef[i] * design[:, i].std(ddof=1) / y.std(ddof=1)),
            "significant_nominal_05": bool(p_value[i] < .05),
        })
    model = {"model_id": model_id, "outcome": outcome, "n": n,
             "df_model": df_model, "df_resid": df_resid, "R2": float(r2),
             "adjusted_R2": float(1 - (1 - r2) * (n - 1) / df_resid),
             "F": float(f_value), "model_p": float(stats.f.sf(f_value, df_model, df_resid)),
             "residual_MSE": float(mse),
             "significant_slopes": "; ".join(f"{r['predictor']}={r['B']:.3f}" for r in coefficient_rows[1:] if r["significant_nominal_05"]) or "None at p<.05"}
    return model, coefficient_rows


def run(input_path, output_path):
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if output_path.exists() and any(output_path.iterdir()):
        raise ValueError("Choose a new or empty output directory; existing files are never overwritten.")
    source_hash = sha256(input_path)
    ids, raw, mapping = read_verified_workbook(input_path)
    dimension_means = raw.reshape(74, 10, 5).mean(axis=2)
    scores = pd.DataFrame(dimension_means, columns=[d[0] for d in DIMENSIONS])
    scores.insert(0, "respondent_id", ids)
    scores["digital_transformation"] = raw[:, :25].mean(axis=1)
    scores["environmental_performance"] = raw[:, 25:].mean(axis=1)
    ordered = ["respondent_id"] + FEATURE_ORDER + ["environmental_performance", "digital_transformation"] + [d[0] for d in DIMENSIONS[5:]]
    scores = scores[ordered]
    dt = scores["digital_transformation"].to_numpy()
    ep = scores["environmental_performance"].to_numpy()
    descriptive = []
    for code, label in [("digital_transformation", "Digital transformation (overall)"), *[(d[0], d[1]) for d in DIMENSIONS[:5]], ("environmental_performance", "Environmental performance (overall)"), *[(d[0], d[1]) for d in DIMENSIONS[5:]]]:
        v = scores[code].to_numpy()
        descriptive.append({"variable": code, "label": label, "n": len(v),
                            "mean": float(v.mean()), "sample_SD": float(v.std(ddof=1)),
                            "min": float(v.min()), "max": float(v.max())})
    reliability = [{"scale": name, "n_respondents": 74, "n_items": data.shape[1],
                    "cronbach_alpha_raw_items": cronbach_alpha(data)}
                   for name, data in [("digital_transformation", raw[:, :25]),
                                      ("environmental_performance", raw[:, 25:]),
                                      ("full_instrument", raw)]]
    correlations = []
    for name in [d[0] for d in DIMENSIONS[:5]] + ["digital_transformation"]:
        r, p = stats.pearsonr(scores[name].to_numpy(), ep)
        correlations.append({"predictor": name, "outcome": "environmental_performance",
                             "n": 74, "r": float(r), "two_sided_p": float(p)})
    models, coefficients = [], []
    for i, (_, label, _) in enumerate(DIMENSIONS[5:]):
        model, coef = ols_audit(dimension_means[:, :5], dimension_means[:, i + 5],
                                ABBREVIATIONS, f"table4_dimension_{i + 1}", label)
        models.append(model); coefficients.extend(coef)
    for x, names, model_id in [(dt, ["DT"], "table4_overall_single_DT"),
                               (dimension_means[:, :5], ABBREVIATIONS, "matched_five_predictor_overall_comparator")]:
        model, coef = ols_audit(x, ep, names, model_id, "Overall environmental performance")
        models.append(model); coefficients.extend(coef)
    patterns = defaultdict(list)
    for position, row in enumerate(raw):
        patterns[tuple(int(v) for v in row)].append(position)
    group_rows, duplicate_groups = [], []
    for group_number, positions in enumerate(patterns.values(), 1):
        group_id = f"pattern_{group_number:03d}"
        if len(positions) > 1:
            duplicate_groups.append({"group_id": group_id, "respondent_ids": [ids[p] for p in positions]})
        group_rows.extend({"row_position": p, "respondent_id": ids[p],
                           "exact_50_item_pattern_group": group_id, "group_size": len(positions)} for p in positions)
    group_rows.sort(key=lambda r: r["row_position"])
    # Sensitivity only: retain the first recorded row for each complete 50-item
    # vector. The primary CSV above continues to contain every questionnaire.
    first_pattern_positions = [positions[0] for positions in patterns.values()]
    unique_pattern_scores = scores.iloc[first_pattern_positions].copy()
    output_path.mkdir(parents=True, exist_ok=True)
    frames = {
        "respondent_composites.csv": scores,
        "unique_pattern_composites.csv": unique_pattern_scores,
        "respondent_pattern_groups.csv": pd.DataFrame(group_rows),
        "questionnaire_mapping.csv": pd.DataFrame(mapping),
        "descriptive_statistics.csv": pd.DataFrame(descriptive),
        "reliability.csv": pd.DataFrame(reliability),
        "pearson_correlations.csv": pd.DataFrame(correlations),
        "table4_model_statistics.csv": pd.DataFrame(models),
        "table4_coefficients.csv": pd.DataFrame(coefficients),
    }
    for filename, frame in frames.items():
        frame.to_csv(output_path / filename, index=False, encoding="utf-8", float_format="%.17g")
    results = {"descriptive_statistics": descriptive, "reliability": reliability,
               "pearson_correlations": correlations, "regression_models": models,
               "regression_coefficients": coefficients}
    write_json(output_path / "audit_results.json", results)
    manifest = {
        "status": "complete", "analysis_mode": "AUTHENTIC_SURVEY_INGESTION_AND_AUDIT",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_filename": input_path.name, "input_sha256": source_hash,
        "script_sha256": sha256(__file__), "data_sheet": DATA_SHEET,
        "guide_sheet": GUIDE_SHEET, "data_rows": [4, 77], "item_columns": "G:BD",
        "n_respondents": 74, "n_items": 50, "n_missing_items": 0,
        "reverse_scored_items": [], "primary_observations_retained": 74,
        "n_unique_full_response_patterns": len(patterns),
        "duplicate_pattern_groups_PRIVATE": duplicate_groups,
        "sensitivity_n": len(first_pattern_positions),
        "sensitivity_first_record_positions_PRIVATE": first_pattern_positions,
        "sensitivity_status": "unique_pattern_composites.csv retains the first recorded row per exact complete item-response vector. The primary respondent_composites.csv retains all validated rows. This ingestion script does not run model evaluation; use run_nested_analysis.py with --expected-n set to sensitivity_n from this private manifest. This is a first-pattern-occurrence sensitivity, not grouped cross-validation or a claim of erroneous duplicate entry.",
        "scoring": "Unweighted mean per five-item dimension; unweighted mean per 25-item construct. All supplied guide statements positively keyed. No imputation, reverse scoring or synthetic records. No primary-analysis rows deleted; the explicitly separate sensitivity input retains first pattern occurrences only.",
        "validation": "Verified 74 distinct IDs 1–74, 3,700 integer responses 1–5, all 50 item numbers, dimension labels in both source headers and guide, and nonempty guide wording.",
        "privacy": "Output directory contains PRIVATE respondent-level composites, group identifiers and audit metadata. Exclude the entire output directory from a public code archive unless aggregate files are separately reviewed.",
        "source_cautions": ["The existing summary worksheet has incorrect EP item ranges; none of its formulas/caches were used.", "Existing summary SD formulas pool individual cells; this audit uses respondent-composite sample SDs.", "Identical response patterns are retained as distinct recorded questionnaire IDs; no claim is made that they are erroneous duplicate entries.", "OLS coefficient tests are conventional, nominal and two-sided; no multiplicity correction is applied to descriptive hypothesis tables.", "The matched five-predictor overall model is explicitly separate from the original single-composite-DT Table 4 model."],
        "software": {"python": platform.python_version(), **{name: importlib.metadata.version(name) for name in ["numpy", "pandas", "scipy", "openpyxl"]}},
        "output_sha256": {p.name: sha256(p) for p in sorted(output_path.iterdir()) if p.is_file()},
        "source_workbook_unchanged": source_hash == sha256(input_path),
    }
    if not manifest["source_workbook_unchanged"]:
        raise RuntimeError("Source workbook changed during inspection; review provenance.")
    write_json(output_path / "ingestion_manifest.json", manifest)
    print(json.dumps({"status": "complete", "output": str(output_path.resolve()),
                      "n": 74, "unique_patterns": len(patterns),
                      "alpha": {r["scale"]: r["cronbach_alpha_raw_items"] for r in reliability}}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Original supplied survey XLSX.")
    parser.add_argument("--output", required=True, type=Path, help="New or empty PRIVATE output directory.")
    args = parser.parse_args()
    run(args.input.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
