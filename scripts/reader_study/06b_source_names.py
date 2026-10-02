"""Name the document each cited source comes from, for display in the Jotform.

The case files only keep a source's (cleaned) text and its document number, so
the name is recovered here: the raw retrieved text is taken from the answering
results CSV (by question_id and document number), matched exactly to its chunk
in the vector store, and the chunk's metadata gives the document:

  - guideline:   document_title, looked up in the names file for a display name
  - book:        book_title, looked up in the names file; with `chapters: true`
                 the chapter is found from the text's position in the book file
  - case report: title, journal and year, straight from the metadata (prefixed
                 "Case report:" unless the title already says it is one)

Writes <input-dir>/source_names.json, keyed like file_urls.json
("group_01/case_03_source_2" -> {"kind": ..., "name": ...}). Stops with a list of
problems if any source can't be matched or a document has no display name, so
the form never silently shows a raw file name.

    python scripts/reader_study/06b_source_names.py \\
        --input-dir reader_studies/gastroenterology/ranking/4_final \\
        --results-csv results/gastroenterology/results_llama4_gastroenterology_ranked_choice.csv \\
        --results-csv results/gastroenterology/results_llama4_gastroenterology_pubmed_ranked_choice.csv \\
        --chroma-path chromadbs/gastroenterology \\
        --names-file configs/reader_study/source_names_gastroenterology.yaml
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import chromadb
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PREFIX_LEN = 300       # fallback match on the first characters, if the exact text isn't found
BATCH = 5000

csv.field_size_limit(sys.maxsize)


def load_retrieved(csv_paths: list[Path]) -> dict[str, list[str]]:
    """question_id -> retrieved documents (raw text, in document-number order)."""
    docs: dict[str, list[str]] = {}
    for path in csv_paths:
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                qid = row["question_id"].strip()
                if qid in docs:
                    raise SystemExit(f"question_id {qid} appears in more than one results CSV; can't tell them apart")
                docs[qid] = json.loads(row["retrieved_documents"])
    return docs


def load_chunks(chroma_path: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    """Every chunk in every collection: text -> metadata, and first PREFIX_LEN chars -> metadata."""
    client = chromadb.PersistentClient(path=str(chroma_path))
    exact: dict[str, dict] = {}
    prefix: dict[str, dict] = {}
    for col in client.list_collections():
        coll = client.get_collection(col if isinstance(col, str) else col.name)
        for off in range(0, coll.count(), BATCH):
            got = coll.get(limit=BATCH, offset=off, include=["documents", "metadatas"])
            for text, meta in zip(got["documents"], got["metadatas"]):
                exact.setdefault(text, meta)
                prefix.setdefault(text[:PREFIX_LEN], meta)
    return exact, prefix


class ChapterFinder:
    """Chapter of a text passage in a book file ("# CHAPTER N" followed by "# <title>")."""

    HEADING = re.compile(r"^# CHAPTER (\d+)\s*\n+# (.+)$", re.M)

    def __init__(self):
        self.books: dict[str, tuple[str, list[tuple[int, str]]]] = {}

    def find(self, file_path: str, text: str) -> str | None:
        if file_path not in self.books:
            md = (REPO_ROOT / file_path).read_text(encoding="utf-8")
            chapters = [(m.start(), f"Chapter {m.group(1)}: {m.group(2).strip()}") for m in self.HEADING.finditer(md)]
            self.books[file_path] = (md, chapters)
        md, chapters = self.books[file_path]
        pos = md.find(text[:PREFIX_LEN].strip())
        if pos < 0:
            return None
        before = [name for start, name in chapters if start <= pos]
        return before[-1] if before else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input-dir", type=Path, required=True, help="4_final folder with group_*/group_*.json")
    ap.add_argument("--results-csv", type=Path, action="append", required=True,
                    help="answering results CSV(s) the cases came from (repeat for each)")
    ap.add_argument("--chroma-path", type=Path, required=True)
    ap.add_argument("--names-file", type=Path, required=True)
    args = ap.parse_args()

    names = yaml.safe_load(args.names_file.read_text(encoding="utf-8"))
    guideline_names: dict[str, str] = names.get("guidelines") or {}
    book_names: dict[str, dict] = names.get("books") or {}

    print("Loading retrieved documents ...")
    retrieved = load_retrieved(args.results_csv)
    print(f"Loading chunks from {args.chroma_path} ...")
    exact, prefix = load_chunks(args.chroma_path)
    chapters = ChapterFinder()

    out: dict[str, dict] = {}
    problems: list[str] = []
    for gpath in sorted(args.input_dir.glob("group_*/group_*.json")):
        group = gpath.parent.name
        for case in json.loads(gpath.read_text(encoding="utf-8")):
            qid = str(case["question_id"])
            docs = retrieved.get(qid)
            for src in case["used_sources"]:
                key = f"{group}/case_{case['case_index']:02d}_source_{src['document_id']}"
                n = int(src["document_id"])
                if docs is None or not 1 <= n <= len(docs):
                    problems.append(f"{key}: q={qid} document {n} not in the results CSVs")
                    continue
                raw = str(docs[n - 1])
                meta = exact.get(raw) or prefix.get(raw[:PREFIX_LEN])
                if meta is None:
                    problems.append(f"{key}: no matching chunk in the vector store")
                    continue

                if meta.get("source") == "case_report" or meta.get("pmid"):
                    parts = [meta.get("title", "").strip().rstrip(".")]
                    tail = ", ".join(str(x) for x in (meta.get("journal"), meta.get("year")) if x)
                    # no "Case report:" prefix when the title already says so ("...: a case report")
                    label = "" if "case report" in parts[0].lower() else "Case report: "
                    out[key] = {"kind": "case_report",
                                "name": f"{label}{parts[0]}." + (f" {tail}." if tail else "")}
                elif meta.get("book_title"):
                    book = book_names.get(meta["book_title"])
                    if not book:
                        problems.append(f"{key}: book {meta['book_title']!r} has no entry in {args.names_file.name}")
                        continue
                    name = book["name"]
                    if book.get("chapters"):
                        ch = chapters.find(meta["file_path"], raw)
                        if ch is None:
                            problems.append(f"{key}: chapter not found in {meta['file_path']}")
                            continue
                        name += f" — {ch}"
                    out[key] = {"kind": "book", "name": name}
                else:
                    title = meta.get("document_title")
                    if title not in guideline_names:
                        problems.append(f"{key}: guideline {title!r} has no entry in {args.names_file.name}")
                        continue
                    out[key] = {"kind": "guideline", "name": guideline_names[title]}

    if problems:
        print(f"\n{len(problems)} source(s) could not be named:")
        for p in problems:
            print(f"  {p}")
        raise SystemExit(1)

    dest = args.input_dir / "source_names.json"
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    kinds: dict[str, int] = {}
    for v in out.values():
        kinds[v["kind"]] = kinds.get(v["kind"], 0) + 1
    print(f"\nNamed {len(out)} sources ({', '.join(f'{n} {k}' for k, n in sorted(kinds.items()))}) -> {dest}")


if __name__ == "__main__":
    main()
