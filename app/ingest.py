"""Ingest 100 common drug labels from openFDA (with official DailyMed URLs).

Usage:
    python -m app.ingest                # ingest all 100 drugs into MongoDB
    python -m app.ingest --skip-existing # only ingest drugs not yet stored
    python -m app.ingest --limit 10     # ingest first 10 drugs
    python -m app.ingest --dry-run      # fetch & chunk only (no DB/embeddings)
"""
import argparse
import time
import requests
from app.chunking import chunk_text, clean_text
from app.db import connect, next_seq_block
from app.embed import embed

DRUGS = [
    # Original 40
    "ibuprofen", "acetaminophen", "aspirin", "naproxen", "metformin",
    "amoxicillin", "azithromycin", "ciprofloxacin", "doxycycline", "cephalexin",
    "atorvastatin", "simvastatin", "rosuvastatin", "lisinopril", "losartan",
    "amlodipine", "metoprolol", "hydrochlorothiazide", "furosemide", "warfarin",
    "clopidogrel", "apixaban", "omeprazole", "pantoprazole", "famotidine",
    "cetirizine", "loratadine", "diphenhydramine", "montelukast", "albuterol",
    "fluticasone", "prednisone", "levothyroxine", "insulin glargine", "sertraline",
    "escitalopram", "fluoxetine", "gabapentin", "tramadol", "ondansetron",
    # Pain, migraine & muscle (6)
    "diclofenac sodium", "meloxicam", "celecoxib", "ketorolac tromethamine",
    "cyclobenzaprine", "sumatriptan",
    # Antibiotics, antifungals & antivirals (10)
    "clarithromycin", "nitrofurantoin", "metronidazole", "clindamycin",
    "sulfamethoxazole and trimethoprim", "fluconazole", "acyclovir",
    "valacyclovir", "oseltamivir phosphate", "terbinafine",
    # Allergy, cold, cough & respiratory (9)
    "fexofenadine", "levocetirizine dihydrochloride", "dextromethorphan",
    "guaifenesin", "oxymetazoline", "budesonide", "benzonatate",
    "pseudoephedrine", "hydroxyzine",
    # Stomach, GI & nausea (8)
    "esomeprazole", "lansoprazole", "sucralfate", "loperamide",
    "bismuth subsalicylate", "docusate sodium", "polyethylene glycol 3350",
    "meclizine",
    # Heart, blood pressure, cholesterol & blood (9)
    "carvedilol", "propranolol", "atenolol", "valsartan", "spironolactone",
    "diltiazem", "pravastatin", "ezetimibe", "rivaroxaban",
    # Diabetes, gout & urology (6)
    "glipizide", "glimepiride", "sitagliptin phosphate", "empagliflozin",
    "allopurinol", "tamsulosin",
    # Mental health, sleep & nerve (7)
    "duloxetine", "venlafaxine", "bupropion", "trazodone", "buspirone",
    "pregabalin", "amitriptyline",
    # Topical & skin (5)
    "hydrocortisone", "mupirocin", "ketoconazole", "clotrimazole", "bacitracin",
]

SECTIONS = [
    "boxed_warning",
    "indications_and_usage",
    "dosage_and_administration",
    "contraindications",
    "warnings",
    "warnings_and_cautions",
    "adverse_reactions",
    "drug_interactions",
    "pregnancy",
    "pregnancy_or_breast_feeding",
    "use_in_specific_populations",
    "do_not_use",
    "ask_doctor",
    "stop_use",
    "overdosage",
]

OPENFDA_URL = "https://api.fda.gov/drug/label.json"


def fetch_label(drug: str) -> dict:
    """Fetch one label JSON from openFDA, trying exact generic name then fallback."""
    queries = [
        f'openfda.generic_name.exact:"{drug.upper()}"',
        f'openfda.generic_name:"{drug.upper()}"',
    ]
    last_err = None
    for q in queries:
        try:
            resp = requests.get(
                OPENFDA_URL, params={"search": q, "limit": 1}, timeout=30
            )
            if resp.status_code == 404:
                continue
            resp.raise_for_status()
            results = resp.json().get("results", [])
            if results:
                return results[0]
        except requests.RequestException as exc:
            last_err = exc
    raise RuntimeError(f"No openFDA label found for {drug!r} ({last_err})")


def extract_chunks(label: dict) -> tuple[str, list[tuple[str, str]]]:
    """Extract DailyMed URL and (section, chunk_text) pairs from an openFDA record."""
    set_id = label.get("set_id", "")
    url = (
        f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={set_id}"
        if set_id
        else "https://dailymed.nlm.nih.gov/"
    )
    rows: list[tuple[str, str]] = []
    for section in SECTIONS:
        raw_parts = label.get(section)
        if not raw_parts:
            continue
        cleaned = clean_text(" ".join(raw_parts))
        for chunk in chunk_text(cleaned):
            rows.append((section, chunk))
    return url, rows


def main():
    parser = argparse.ArgumentParser(description="Ingest openFDA drug labels.")
    parser.add_argument("--limit", type=int, default=len(DRUGS))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true", help="Skip drugs already in MongoDB")
    parser.add_argument("--delay", type=float, default=0.25, help="Seconds between API calls")
    args = parser.parse_args()

    selected = DRUGS[: max(0, args.limit)]
    conn = None if args.dry_run else connect()
    existing = set(conn.chunks.distinct("drug")) if (conn is not None and args.skip_existing) else set()

    ok_count, total_chunks, skipped = 0, 0, []
    for drug in selected:
        if drug in existing:
            print(f"[HAVE] {drug}: already ingested")
            continue
        try:
            label = fetch_label(drug)
        except Exception as exc:
            print(f"[SKIP] {drug}: {exc}")
            skipped.append(drug)
            continue

        url, rows = extract_chunks(label)
        if not rows:
            print(f"[SKIP] {drug}: no usable sections found")
            skipped.append(drug)
            continue

        if args.dry_run:
            print(f"[DRY ] {drug}: {len(rows)} chunks -> {url}")
        else:
            vectors = embed([f"{drug} {s}: {c}" for s, c in rows])
            ids = next_seq_block(conn, "chunks", len(rows))
            docs = [
                {
                    "id": chunk_id,
                    "drug": drug,
                    "section": section,
                    "url": url,
                    "content": content,
                    "embedding": vec,
                }
                for chunk_id, (section, content), vec in zip(ids, rows, vectors)
            ]
            conn.chunks.delete_many({"drug": drug})
            conn.chunks.insert_many(docs)
            print(f"[ OK ] {drug}: {len(rows)} chunks")

        ok_count += 1
        total_chunks += len(rows)
        time.sleep(args.delay)

    print(
        f"\nDone: {ok_count}/{len(selected)} drugs ingested, "
        f"{total_chunks} chunks total, {len(skipped)} skipped."
    )
    if skipped:
        print("Skipped drugs:", ", ".join(skipped))


if __name__ == "__main__":
    main()
