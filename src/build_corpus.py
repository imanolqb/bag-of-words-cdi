"""Construye el corpus limpio a partir de los JSON de data/raw y genera la auditoría.

Uso:  python src/build_corpus.py

Salidas:
  data/processed/corpus.csv.gz          una fila por DOI único, con la columna
                                       excluded_reason ("" = se usa en el corpus)
  results/audit/audit.json             recuentos y motivos de exclusión
  results/audit/counts_by_year.csv     artículos por revista y año (corpus final)

Criterio (decidido con el autor): una revista solo contiene los artículos cuyo
DOI pertenece a esa revista. Lo demás (Pattern Recognition Letters, capítulos de
libro, ESWA: X) se marca como "other_venue" y se conserva para el análisis de
sensibilidad.
"""
from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np
import pandas as pd

from common import JOURNAL_NAMES, PROCESSED_DIR, RAW_DIR, RESULTS_DIR, save_json

FOLDERS = {
    1: ("1 Applied Ergonomics", "apergo"),
    2: ("2 Neural Networks", "neunet"),
    3: ("3 Expert Systems with Applications", "eswa"),
    5: ("5 Pattern Recognition", "patcog"),
}
NON_RESEARCH = re.compile(
    r"^(retraction notice|corrigendum|erratum|editorial|guest editorial|preface|"
    r"title page|introduction$|in memoriam|expression of concern)", re.I)


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def main() -> None:
    rows = []
    for jid, (folder, prefix) in FOLDERS.items():
        for path in sorted((RAW_DIR / folder).glob("*.json")):
            file_year = int(re.search(r"(20\d\d)", path.name).group(1))
            for art in json.load(open(path, encoding="utf-8")):
                doi = (art.get("doi") or "").strip().lower()
                m = re.match(r"10\.1016/j\.([a-z]+)\.", doi)
                kws = art.get("keywords") or []
                rows.append({
                    "journal_id": jid,
                    "doi": doi,
                    "doi_venue": m.group(1) if m else ("book" if "/b978" in doi else "other"),
                    "expected_venue": prefix,
                    "journal_field": (art.get("journal") or "").strip(),
                    "year": int(str(art.get("year") or file_year)),
                    "file_year": file_year,
                    "title": (art.get("title") or "").strip(),
                    "abstract": (art.get("abstract") or "").strip(),
                    "keywords": "; ".join(k.strip() for k in kws if k and k.strip()),
                    "n_keywords": len(kws),
                })
    raw = pd.DataFrame(rows)
    n_raw = len(raw)

    # 1) Duplicados exactos por DOI (aparecen dentro de los mismos ficheros).
    dup_doi = raw.duplicated("doi", keep="first")
    df = raw[~dup_doi].copy()
    df["title_norm"] = df["title"].map(norm)
    df["abstract_norm"] = df["abstract"].map(norm)

    reason = pd.Series("", index=df.index)
    reason[df["doi_venue"] != df["expected_venue"]] = "other_venue"
    missing = (df["title"] == "") | (df["abstract"] == "") | (df["abstract"].str.lower() == "unknown")
    reason[missing] = "missing_title_or_abstract"
    reason[(reason == "") & df["title"].str.match(NON_RESEARCH)] = "non_research_item"
    reason[(reason == "") & ~df["year"].between(2020, 2024)] = "out_of_range_year"
    # 2) Duplicados de contenido con DOI distinto (mismo título o mismo resumen):
    #    se conserva el más antiguo.
    df = df.assign(excluded_reason=reason).sort_values(["year", "doi"])
    ok = df["excluded_reason"] == ""
    dup_title = ok & df["title_norm"].duplicated(keep="first") & ok
    tmp = df[ok]
    dup_content = tmp["title_norm"].duplicated(keep="first") | tmp["abstract_norm"].duplicated(keep="first")
    df.loc[dup_content[dup_content].index, "excluded_reason"] = "duplicate_content"
    del dup_title

    df = df.sort_values(["journal_id", "year", "doi"]).reset_index(drop=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DIR / "corpus.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})

    final = df[df["excluded_reason"] == ""]
    counts = pd.crosstab(final["journal_id"], final["year"], margins=True, margins_name="Total")
    out = RESULTS_DIR / "audit"
    out.mkdir(parents=True, exist_ok=True)
    counts.to_csv(out / "counts_by_year.csv")
    supplied = df[df["excluded_reason"].isin(["", "other_venue"])]
    pd.crosstab(supplied["journal_id"], supplied["year"], margins=True,
                margins_name="Total").to_csv(out / "counts_by_year_as_supplied.csv")

    venue = pd.crosstab(df["journal_id"], df["doi_venue"])
    audit = {
        "n_raw_rows": n_raw,
        "n_duplicate_doi_rows": int(dup_doi.sum()),
        "n_unique_doi": int(len(df)),
        "excluded_by_reason": df["excluded_reason"].replace("", "kept").value_counts().to_dict(),
        "excluded_by_reason_and_journal": {
            str(k): v for k, v in df[df.excluded_reason != ""].groupby(
                ["excluded_reason", "journal_id"]).size().unstack(fill_value=0).to_dict("index").items()},
        "doi_venue_by_folder": {str(k): {kk: int(vv) for kk, vv in v.items() if vv}
                                for k, v in venue.to_dict("index").items()},
        "n_final": int(len(final)),
        "final_by_journal": {f"{k} {JOURNAL_NAMES[k]}": int(v)
                             for k, v in final["journal_id"].value_counts().sort_index().items()},
        "year_field_differs_from_file": int((final["year"] != final["file_year"]).sum()),
        "keywords_mean_per_article": float(final["n_keywords"].mean()),
        "keywords_literally_in_title_or_abstract": float(final.apply(
            lambda r: np.mean([k.lower() in (r["title"] + " " + r["abstract"]).lower()
                               for k in r["keywords"].split("; ")]) if r["keywords"] else 0.0, axis=1).mean()),
        "articles_without_keywords": int((final["n_keywords"] == 0).sum()),
        "most_common_keywords": Counter(k for s in final["keywords"] for k in s.split("; ") if k).most_common(15),
    }
    save_json(audit, out / "audit.json")
    print(json.dumps({k: audit[k] for k in ("n_raw_rows", "n_duplicate_doi_rows", "excluded_by_reason", "n_final")}, indent=1))
    print(counts)


if __name__ == "__main__":
    main()
