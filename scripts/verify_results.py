"""Audit the published CSVs and both bundled snapshots with Python's standard library.

Run with python scripts/verify_results.py. No model, reviews or network are needed.
Confidence intervals and agreement are checked for consistency, not re-estimated.
"""

import csv
import json
import math
from itertools import product
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
KEYS = {
    "summary": "model", "bootstrap": "model", "classes": "model aspect label",
    "aspects": "model aspect", "folds": "model fold", "subsets": "model scope",
    "agreement": "phase aspect task", "ablation": "stage", "polarity": "stage label",
    "sensitivity": "metric left right",
}
TEXT = (set(" ".join(KEYS.values()).split()) - {"fold"}) | {"control"}
COUNTS = set(("n n_train n_test fold cells tp fp fn n_pairs n_exact support predicted "
              "missed spurious wrong_polarity n_three unanimous").split())
ASPECTS = "rasa_produk harga_nilai pelayanan tempat_suasana akses_fasilitas kemasan_pengiriman".split()
LABELS = "POSITIF NEGATIF NETRAL CAMPURAN".split()
ABSENT = "TIDAK_DISEBUT"
SCOPES = "product_confirmed shop_context_only multi all_six_valid".split()
STAGES = dict(zip("ABCDE", ("learned_queries", "semantic_queries", "semantic_queries_adjusted",
                            "balanced", "balanced_adjusted")))
CONTROLS = {"A": "A", "B": "A", "C": "B", "D": "B", "E": "D"}
PAIRS = ["E M10", "D M10", "D B", "E C", "E D", "B A"]


def require(ok, context):
    if not ok:
        raise ValueError(context)


def equal(actual, expected, context):
    if not math.isclose(actual, expected, abs_tol=1e-10, rel_tol=1e-12):
        raise ValueError(f"{context}: found {actual}, expected {expected}")


def ratio(a, b):
    return a / b if b else 0.0


def load():
    raw, index = {"source": "bundled"}, {}
    for name, keys in KEYS.items():
        raw[name], index[name] = [], {}
        with (ROOT / "results" / f"{name}.csv").open(encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh, strict=True)
            require(len(reader.fieldnames) == len(set(reader.fieldnames)), f"{name}: duplicate headers")
            for line, row in enumerate(reader, 2):
                require(None not in row and None not in row.values(), f"{name}:{line} malformed row")
                for field, value in row.items():
                    if field not in TEXT:
                        row[field] = float(value)
                        require(math.isfinite(row[field]), f"{name}:{line} invalid {field}")
                        if field in COUNTS:
                            require(row[field].is_integer() and row[field] >= 0, f"{name}:{line} {field}")
                key = tuple(row[k] for k in keys.split())
                require(key not in index[name], f"{name}: duplicate {key}")
                index[name][key] = row
                raw[name].append(row)
    return raw, index


def grid(db):
    models = {m[:3]: m for m, in db["summary"]}
    require(set(models) == {f"M{i:02}" for i in range(1, 12)}, "Expected models M01 to M11")
    names = list(models.values())
    phases = ["UTAMA", "PILOT"]
    expected = {
        "summary": product(names), "bootstrap": product(names),
        "classes": product(names, ASPECTS, LABELS + [ABSENT]),
        "aspects": product(names, ASPECTS), "folds": product(names, range(1, 6)),
        "subsets": product(names, SCOPES), "ablation": product(STAGES.values()),
        "polarity": product([*STAGES, "M10"], LABELS),
        "agreement": list(product(phases, ASPECTS, ["state", "presence"]))
                     + list(product(phases, ["scope"], ["nominal"])),
        "sensitivity": [(k, *p.split()) for p in PAIRS for k in ("micro", "macro24")],
    }
    for name, combos in expected.items():
        require(set(db[name]) == set(combos), f"{name}: missing or unexpected row keys")
    return models


def score(row, tag):
    """Changing a polarity creates two pair errors but only one incorrect cell."""
    tp, fp, fn = row["tp"], row["fp"], row["fn"]
    n, cells, complete = row["n"], row["cells"], row["n_exact"]
    require(0 <= complete <= n and n + 5 * complete <= cells <= 5 * n + complete, tag + " mask")
    require(tp + max(fp, fn) <= cells and 0 <= row["n_pairs"] <= 24, tag + " counts")
    require(all(0 <= row[k] <= 1 for k in ("accuracy", "f1_macro", "exact")), tag + " range")
    for k, v in {"p_micro": ratio(tp, tp + fp), "r_micro": ratio(tp, tp + fn),
                 "f1_micro": ratio(2 * tp, 2 * tp + fp + fn),
                 "hamming": ratio(fp + fn, 4 * cells)}.items():
        equal(row[k], v, tag + " " + k)
    hits = round(row["accuracy"] * cells)
    exact = round(row["exact"] * complete)
    equal(row["accuracy"] * cells, hits, tag + " cell hits")
    equal(row["exact"] * complete, exact, tag + " exact hits")
    wrong = fp + fn - (cells - hits)
    require(0 <= wrong <= min(fp, fn) and complete - exact <= cells - hits, tag + " errors")
    equal(row["f1_aspect"], ratio(2 * (tp + wrong), 2 * tp + fp + fn), tag + " F1 aspect")
    return [n, cells, tp, fp, fn, complete, hits, exact, wrong]


def population(row):
    return row["n"], row["cells"], row["n_exact"], row["n_pairs"], row["tp"] + row["fn"]


def check_groups(db, name, ref, summary):
    for table, keys in (("folds", range(1, 6)), ("subsets", SCOPES)):
        records = [db[table][name, k] for k in keys]
        vectors = []
        for key, row in zip(keys, records):
            tag = f"{name} {table} {key}"
            vectors.append(score(row, tag))
            require(population(row) == population(db[table][ref, key]), tag + " gold totals")
            if table == "folds":
                require(row["n"] == row["n_test"] == summary["n"] - row["n_train"], tag)
            if key == "all_six_valid":
                require(row["n"] == row["n_exact"] == summary["n_exact"], tag)
                equal(row["exact"], summary["exact"], tag + " exact")
            if key == "multi":
                require(row["tp"] + row["fn"] >= 2 * row["n"], tag + " cardinality")
        if table == "folds":
            for k in ("fit_s", "infer_ms", "ram_mib", "gpu_mib"):
                values = [r[k] for r in records]
                require(min(values) >= 0, name + " " + k)
                equal(summary[k], (max if k.endswith("_mib") else fmean)(values), name + " " + k)
        else:
            vectors = vectors[:2]  # Only products and shop context partition the full cohort.
        require(list(map(sum, zip(*vectors))) == score(summary, name), name + " pooled " + table)


def check_classes(db, name, ref, summary):
    macro, actual, predicted, correct = [], 0, 0, 0
    cells = hits = detected = 0
    for aspect in ASPECTS:
        tag = name + " " + aspect
        group = db["aspects"][name, aspect]
        missing = db["classes"][name, aspect, ABSENT]
        support = pred = tp = 0
        for label in LABELS + [ABSENT]:
            r = db["classes"][name, aspect, label]
            a, p, t = r["support"], r["predicted"], r["tp"]
            require(t <= min(a, p) and a == db["classes"][ref, aspect, label]["support"], tag + " " + label)
            f1 = ratio(2 * t, a + p)
            equal(r["f1"], f1, tag + " " + label)
            if label != ABSENT:
                support, pred, tp = support + a, pred + p, tp + t
                if a:
                    macro.append(f1)
        size = support + missing["support"]
        require(size == pred + missing["predicted"] <= summary["n"], tag + " size")
        missed = missing["predicted"] - missing["tp"]
        overlap = support - missed
        for k, value in {"support": support, "missed": missed, "spurious": pred - overlap,
                         "wrong_polarity": overlap - tp, "f1_pair": ratio(2 * tp, support + pred),
                         "f1_aspect": ratio(2 * overlap, support + pred)}.items():
            equal(group[k], value, tag + " " + k)
        actual, predicted, correct = actual + support, predicted + pred, correct + tp
        cells, hits, detected = cells + size, hits + tp + missing["tp"], detected + overlap
    for k, value in {"tp": correct, "fp": predicted - correct, "fn": actual - correct,
                     "cells": cells, "n_pairs": len(macro), "accuracy": hits / cells,
                     "f1_micro": ratio(2 * correct, actual + predicted), "f1_macro": fmean(macro),
                     "f1_aspect": ratio(2 * detected, actual + predicted)}.items():
        equal(summary[k], value, name + " pooled class " + k)


def interval(low, value, high, tag, floor=-1):
    # Descriptive check for this release, not a property of every percentile interval.
    require(floor <= low <= value <= high <= 1, tag + " interval or point estimate")


def check_comparisons(db, models):
    main = {k: db["summary"][name,] for k, name in models.items()}
    for key, row in main.items():
        b = db["bootstrap"][models[key],]
        delta = main["M11"]["f1_micro"] - row["f1_micro"]
        equal(b["delta_M11"], delta, key + " bootstrap delta")
        interval(b["low"], row["f1_micro"], b["high"], key, 0)
        interval(b["delta_low"], delta, b["delta_high"], key + " delta")
        if key == "M11":
            require(b["delta_low"] == b["delta_high"] == 0, "M11 self-comparison")
    stages = {k: db["ablation"][v,] for k, v in STAGES.items()}
    stages["M10"] = main["M10"]
    metrics = "n cells tp fp fn p_micro r_micro f1_micro f1_macro n_pairs f1_aspect n_exact exact hamming accuracy"
    for k in metrics.split():
        equal(stages["E"][k], main["M11"][k], "E versus M11 " + k)
    for stage, row in stages.items():
        require(population(row) == population(main["M11"]), stage + " population")
        score(row, stage)
        if stage != "M10":
            control = CONTROLS[stage]
            require(row["control"] == STAGES[control], stage + " control")
            delta = row["f1_micro"] - stages[control]["f1_micro"]
            interval(row["step_low"], delta, row["step_high"], stage + " ablation")
        pol = [db["polarity"][stage, label] for label in LABELS]
        for label, line in zip(LABELS, pol):
            tag = stage + " " + label
            t, a, p = line["tp"], line["support"], line["predicted"]
            for k, v in {"fp": p-t, "fn": a-t, "precision": ratio(t, p),
                         "recall": ratio(t, a), "f1": ratio(2*t, a+p)}.items():
                equal(line[k], v, tag + " " + k)
            if stage != "M10":
                equal(row["recall_" + label], line["recall"], tag + " ablation recall")
            for k in (["support", "predicted", "tp"] if stage in ("M10", "E") else ["support"]):
                name = models["M10" if stage == "M10" else "M11"]
                equal(line[k], sum(db["classes"][name, a, label][k] for a in ASPECTS), tag + " " + k)
        for k in ("tp", "fp", "fn"):
            equal(sum(line[k] for line in pol), row[k], stage + " polarity " + k)
    for (metric, left, right), r in db["sensitivity"].items():
        field = "f1_micro" if metric == "micro" else "f1_macro"
        delta = stages[left][field] - stages[right][field]
        interval(r["lower"], delta, r["upper"], f"{metric} {left}-{right}")


def check_cbi(summary):
    costs = [[math.log1p(r["fit_s"]), math.log1p(r["infer_ms"]),
              math.log1p(r["ram_mib"] + r["gpu_mib"])] for r in summary]
    bounds = [(min(c), max(c)) for c in zip(*costs)]
    for row, vector in zip(summary, costs):
        eff = fmean((hi - x) / max(1e-12, hi - lo) for x, (lo, hi) in zip(vector, bounds))
        for w, k in ((.5, "cbi_50"), (.7, "cbi"), (.9, "cbi_90")):
            equal(row[k], w * row["f1_micro"] + (1 - w) * eff, row["model"] + " " + k)


def check_agreement(rows):
    for (phase, aspect, task), r in rows.items():
        tag = f"{phase} {aspect} {task}"
        interval(r["low"], r["alpha"], r["high"], tag)
        require(r["unanimous"] <= r["n_three"] <= r["n"] <= rows[phase, "scope", "nominal"]["n"], tag)
        if task == "state":
            p = rows[phase, aspect, "presence"]
            require((p["n"], p["n_three"]) == (r["n"], r["n_three"]), tag + " denominators")
            require(p["unanimous"] >= r["unanimous"], tag + " collapsed labels")
        if task == "nominal":
            require(r["n"] == r["n_three"] == {"PILOT": 50, "UTAMA": 1950}[phase], tag + " phase size")


def main():
    raw, db = load()
    models = grid(db)
    for name in models.values():
        summary = db["summary"][name,]
        check_classes(db, name, models["M01"], summary)
        check_groups(db, name, models["M01"], summary)
    check_cbi(raw["summary"])
    check_comparisons(db, models)
    check_agreement(db["agreement"])
    for relative in ("api/_data/aggregate.json", "site/aggregate.json"):
        copy = json.loads((ROOT / relative).read_text(encoding="utf-8"))
        require(copy == raw, relative + " differs from CSV data")
    print(f"OK: {len(db)} tables, {sum(map(len, db.values()))} rows, {len(models)} models, 2 JSON snapshots.")
    print("Intervals and agreement checked for consistency only. No resampling or retraining.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError, csv.Error, ZeroDivisionError) as exc:
        raise SystemExit(f"Audit failed: {exc}") from None
