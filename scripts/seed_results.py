"""Build the public aggregate snapshot locally. Use --push only for a trusted Supabase project."""

import argparse
import base64
import csv
import json
import math
import os
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "api" / "_data" / "aggregate.json"
METRICS = "n cells tp fp fn p_micro r_micro f1_micro f1_macro n_pairs f1_aspect n_exact exact hamming accuracy"
COST = "fit_s infer_ms ram_mib gpu_mib"
TABLES = {
    "summary": (11, f"model {METRICS} {COST} cbi_50 cbi cbi_90"),
    "aspects": (66, "model aspect support f1_aspect f1_pair missed spurious wrong_polarity"),
    "ablation": (5, f"stage control {METRICS} step_low step_high recall_POSITIF recall_NEGATIF recall_NETRAL recall_CAMPURAN"),
    "polarity": (24, "stage label support predicted tp fp fn precision recall f1"),
    "agreement": (26, "phase aspect task n n_three unanimous alpha low high"),
    "bootstrap": (11, "model low high delta_M11 delta_low delta_high"),
    "classes": (330, "model aspect label support predicted tp f1"),
    "folds": (55, f"model fold n_train n_test {COST} {METRICS}"),
    "sensitivity": (12, "metric left right lower upper"),
    "subsets": (44, f"model scope {METRICS}"),
}
STAGES = "learned_queries semantic_queries semantic_queries_adjusted balanced balanced_adjusted".split()
SHORT = "A B C D E M10".split()
DIMENSIONS = {
    "model": [
        "M01 TF-IDF + LR", "M02 TF-IDF + SVM", "M03 TF-IDF + Ridge",
        "M04 TF-IDF + CNB", "M05 TF-IDF + Extra Trees", "M06 mBERT + LR",
        "M07 XLM-R + LR", "M08 IndoBERTweet + LR", "M09 IndoBERT P2 + LR",
        "M10 IndoBERT P2 FT", "M11 IndoBERT P2 + AspectGate",
    ],
    "aspect": "rasa_produk harga_nilai pelayanan tempat_suasana akses_fasilitas kemasan_pengiriman scope".split(),
    "label": "POSITIF NEGATIF NETRAL CAMPURAN TIDAK_DISEBUT".split(),
    "stage": STAGES + SHORT, "control": STAGES,
    "scope": "product_confirmed shop_context_only multi all_six_valid".split(),
    "phase": ["UTAMA", "PILOT"], "task": ["nominal", "state", "presence"],
    "metric": ["micro", "macro24"], "left": SHORT, "right": SHORT,
}


def parse(field, raw):
    if field in DIMENSIONS:
        if raw not in DIMENSIONS[field]:
            raise ValueError("Unrecognized categorical value")
        return raw
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("Expected finite number")
    return int(value) if value.is_integer() else value


def snapshot(directory):
    """Reject new fields, unexpected text and incomplete tables before writing any output."""
    data = {}
    for name, (count, columns) in TABLES.items():
        fields = columns.split()
        identifiers = [k for k in fields if k in DIMENSIONS or k == "fold"]
        rows, seen = [], set()
        with (directory / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, strict=True)
            if reader.fieldnames != fields:
                raise ValueError(f"Unexpected schema in {name}.csv")
            for raw in reader:
                if None in raw or None in raw.values():
                    raise ValueError(f"Column count mismatch in {name}.csv")
                try:
                    row = {key: parse(key, raw[key]) for key in fields}
                except ValueError:
                    raise ValueError(f"Invalid aggregate at {name}.csv line {reader.line_num}") from None
                key = tuple(row[k] for k in identifiers)
                if key in seen:
                    raise ValueError(f"Duplicate key in {name}.csv")
                seen.add(key)
                rows.append(row)
        if len(rows) != count:
            raise ValueError(f"Expected {count} rows in {name}.csv")
        data[name] = rows
    return data


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def push(data):
    url = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
    key = os.environ.get("SUPABASE_SECRET_KEY") or os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
    if not re.fullmatch(r"https://[a-z0-9-]+\.supabase\.co", url) or not key:
        raise SystemExit("Set SUPABASE_URL to the hosted project URL and provide its server-side seed key.")
    headers = {"apikey": key, "Content-Type": "application/json",
               "Prefer": "resolution=merge-duplicates,return=minimal"}
    if not key.startswith("sb_secret_"):
        try:
            claims = json.loads(base64.urlsafe_b64decode(key.split(".")[1] + "=="))
            if claims.get("role") != "service_role":
                raise ValueError
        except (IndexError, AttributeError, ValueError):
            raise SystemExit("Use a Supabase secret or legacy service_role key for seeding.") from None
        headers["Authorization"] = "Bearer " + key
    body = json.dumps({"id": "milktea-v1", "payload": data}, allow_nan=False).encode()
    request = Request(url + "/rest/v1/milktea_results?on_conflict=id", body, headers, method="POST")
    try:
        with build_opener(NoRedirect()).open(request, timeout=20) as response:
            print(f"Supabase upsert completed (HTTP {response.status}).")
    except HTTPError as exc:
        raise SystemExit(f"Supabase rejected the request (HTTP {exc.code}). Check migration and credentials.") from None
    except (URLError, OSError):
        raise SystemExit("Supabase could not be reached. Check network and project URL.") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--push", action="store_true", help="Also upsert the public snapshot to Supabase.")
    args = parser.parse_args()
    data = snapshot(ROOT / "results")
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"source": "bundled", **data}, allow_nan=False, separators=(",", ":"))
    BUNDLE.write_bytes((text + "\n").encode())
    static = ROOT / "site" / "aggregate.json"
    static.parent.mkdir(parents=True, exist_ok=True)
    static.write_bytes(BUNDLE.read_bytes())
    print(f"Built {BUNDLE.relative_to(ROOT)} from {sum(map(len, data.values()))} aggregate rows.")
    if args.push:
        push(data)


if __name__ == "__main__":
    main()
