#!/usr/bin/env python3
"""
Build the ChromaDB retrieval index from guideline and textbook markdown.

Collections are created in a single persistent ChromaDB:
  - eadv_guidelines         : {data_dir}/EADV/{condition}/{document_title}/vlm/*.md
  - books                   : {data_dir}/books/{book_title}/vlm/*.md
  - ophthalmology_guidelines: {data_dir}/Ophthalmology/{document_title}/{document_title}/vlm/*.md
  - ophthalmology_book      : {data_dir}/OphthalmologyBooks/{book_title}/vlm/*.md
  - gastroenterology_guidelines: {data_dir}/Gastroenterology/{document_title}/{document_title}/vlm/*.md
  - urology_guidelines      : {data_dir}/Urology_2025/{document_title}/{document_title}/vlm/*.md

Use --corpora to build only a subset (e.g. an ophthalmology-only index into its
own --chroma-path, without touching or re-embedding the dermatology corpus).
gastroenterology and urology are opt-in (not built by default) and each belongs
in its own --chroma-path, so the three specialties never share a ChromaDB:

  python build_index.py --chroma-path chromadb_opht \\
                        --corpora ophthalmology_guidelines ophthalmology_book

  python build_index.py --chroma-path chromadb_gastro --corpora gastroenterology

  python build_index.py --chroma-path chromadb_uro --corpora urology

Case reports are a further collection, added separately by ingest_case_reports.py.

The defaults reproduce the index used in the paper (Snowflake arctic-embed-l-v2.0
into ./chromadbs/dermatology), which is also what the retrieval configs in
configs/retrieval/ point at. Every setting is overridable so the same script can build the small demo
index described in the README:

  python build_index.py --data-dir demo/corpus --chroma-path demo/chromadb_demo \\
                        --embed-model sentence-transformers/all-MiniLM-L6-v2 \\
                        --device cpu

IMPORTANT: --embed-model must match the `embed_model` in the retrieval config that
queries this index. Querying an index with a different embedding model silently
returns meaningless neighbours.
"""

import argparse
from pathlib import Path
from typing import Dict, List

import chromadb
from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

# ── Defaults (the paper's configuration) ───────────────────────────────────────

DEFAULT_DATA_DIR    = "./Data"
DEFAULT_CHROMA_PATH = "./chromadbs/dermatology"
DEFAULT_EMBED_MODEL = "Snowflake/snowflake-arctic-embed-l-v2.0"
DEFAULT_BATCH_SIZE  = 2      # lower if the GPU OOMs; large embedders are memory-heavy

# ── Embedding model ─────────────────────────────────────────────────────────────

def get_embed_model(
    model_name: str,
    device: str,
    batch_size: int,
    query_instruction: str | None = None,
) -> HuggingFaceEmbedding:
    """
    Documents are always encoded without a prefix; `query_instruction` only affects
    query-time encoding, so leave it unset unless the retrieval side sets the same one.
    """
    return HuggingFaceEmbedding(
        model_name=model_name,
        query_instruction=query_instruction,
        trust_remote_code=True,
        device=device,
        embed_batch_size=batch_size,
    )

# ── Document loaders ────────────────────────────────────────────────────────────

def load_eadv_documents(data_dir: Path) -> List[Document]:
    """
    Load .md files from {data_dir}/EADV.
    Path pattern: EADV/{condition}/{document_title}/vlm/<file>.md
    Metadata attached: source, condition, document_title, file_path.
    """
    docs: List[Document] = []
    root = data_dir / "EADV"

    for md_file in sorted(root.rglob("*.md")):
        parts = md_file.relative_to(root).parts
        # Expect exactly: (condition, document_title, "vlm", filename)
        if len(parts) != 4 or parts[2] != "vlm":
            continue

        condition, document_title = parts[0], parts[1]
        docs.append(Document(
            text=md_file.read_text(encoding="utf-8", errors="replace"),
            metadata={
                "source":         "eadv",
                "condition":      condition,
                "document_title": document_title,
                "file_path":      str(md_file),
            },
            # file_path is noisy in the embedded text; keep it for filtering only
            excluded_embed_metadata_keys=["file_path"],
            excluded_llm_metadata_keys=["file_path"],
        ))

    print(f"EADV   : {len(docs)} documents loaded")
    return docs


def load_flat_guideline_documents(data_dir: Path, subdir: str, source_label: str, log_label: str) -> List[Document]:
    """
    Load .md files from {data_dir}/{subdir}.
    Path pattern: {subdir}/{document_title}/.../vlm/<file>.md
    (the repeated document_title level(s) are MinerU's own output nesting when
    run with -o {subdir}/{document_title} once per PDF; unlike EADV/ there's
    no per-condition grouping directory here). The nesting depth isn't
    consistent across documents, so only the leading title and the trailing
    vlm/<file>.md are required — anything redundant in between is ignored.
    Metadata attached: source, document_title, file_path.
    """
    docs: List[Document] = []
    root = data_dir / subdir

    for md_file in sorted(root.rglob("*.md")):
        parts = md_file.relative_to(root).parts
        # Expect: (document_title, ..., "vlm", filename)
        if len(parts) < 3 or parts[-2] != "vlm":
            continue

        document_title = parts[0]
        docs.append(Document(
            text=md_file.read_text(encoding="utf-8", errors="replace"),
            metadata={
                "source":         source_label,
                "document_title": document_title,
                "file_path":      str(md_file),
            },
            excluded_embed_metadata_keys=["file_path"],
            excluded_llm_metadata_keys=["file_path"],
        ))

    print(f"{log_label}: {len(docs)} documents loaded")
    return docs


def load_ophthalmology_documents(data_dir: Path) -> List[Document]:
    return load_flat_guideline_documents(data_dir, "Ophthalmology", "ophthalmology_guideline", "Ophthalmology")


def load_gastroenterology_documents(data_dir: Path) -> List[Document]:
    return load_flat_guideline_documents(data_dir, "Gastroenterology", "gastroenterology_guideline", "Gastroenterology")


def load_urology_documents(data_dir: Path) -> List[Document]:
    return load_flat_guideline_documents(data_dir, "Urology_2025", "urology_guideline", "Urology")


def load_books_documents(data_dir: Path) -> List[Document]:
    """
    Load .md files from {data_dir}/books.
    Path pattern: books/{book_title}/vlm/<file>.md
    Metadata attached: source, book_title, file_path.
    """
    docs: List[Document] = []
    root = data_dir / "books"

    for md_file in sorted(root.rglob("*.md")):
        parts = md_file.relative_to(root).parts
        # Expect exactly: (book_title, "vlm", filename)
        if len(parts) != 3 or parts[1] != "vlm":
            continue

        book_title = parts[0]
        docs.append(Document(
            text=md_file.read_text(encoding="utf-8", errors="replace"),
            metadata={
                "source":     "book",
                "book_title": book_title,
                "file_path":  str(md_file),
            },
            excluded_embed_metadata_keys=["file_path"],
            excluded_llm_metadata_keys=["file_path"],
        ))

    print(f"Books  : {len(docs)} documents loaded")
    return docs


def load_ophthalmology_book_documents(data_dir: Path) -> List[Document]:
    """
    Load .md files from {data_dir}/OphthalmologyBooks.
    Path pattern: OphthalmologyBooks/{book_title}/.../vlm/<file>.md
    Kept separate from books/ so an ophthalmology-only index doesn't require
    building (or re-embedding) the dermatology textbook collection.

    Same variable-depth path handling as load_urology_book_documents: Khurana
    was converted as {title}/vlm/<file>.md, but MinerU run as `-o {title}` from
    inside the books directory (Kanski, 2026-10-10) gives
    {title}/{title}/vlm/<file>.md, which an exact-depth match would skip.

    Metadata attached: source, document_title, book_title, file_path.
    document_title duplicates book_title for the same reason as in
    load_urology_book_documents.
    """
    docs: List[Document] = []
    root = data_dir / "OphthalmologyBooks"

    for md_file in sorted(root.rglob("*.md")):
        parts = md_file.relative_to(root).parts
        # Expect: (book_title, ..., "vlm", filename)
        if len(parts) < 3 or parts[-2] != "vlm":
            continue

        book_title = parts[0]
        docs.append(Document(
            text=md_file.read_text(encoding="utf-8", errors="replace"),
            metadata={
                "source":         "ophthalmology_book",
                "document_title": book_title,
                "book_title":     book_title,
                "file_path":      str(md_file),
            },
            excluded_embed_metadata_keys=["file_path", "book_title"],
            excluded_llm_metadata_keys=["file_path", "book_title"],
        ))

    print(f"Ophthalmology books: {len(docs)} documents loaded")
    return docs


def load_urology_book_documents(data_dir: Path) -> List[Document]:
    """
    Load .md files from {data_dir}/UrologyBooks.
    Path pattern: UrologyBooks/{book_title}/.../vlm/<file>.md

    The nesting depth is NOT fixed at three parts the way books/ and
    OphthalmologyBooks/ are: MinerU run once per PDF with
    -o UrologyBooks/{title} repeats the title level, so the path here is
    {title}/{title}/vlm/<file>.md. Requiring an exact depth would match
    nothing and leave an empty collection behind, so only the leading title
    and the trailing vlm/<file>.md are required — as in
    load_flat_guideline_documents.

    Metadata attached: source, document_title, book_title, file_path.
    document_title duplicates book_title on purpose. The retrieval and
    citation code reads document_title (the guideline collections set it),
    and a book chunk that only carried book_title would come back with
    document_title = None wherever the two collections are searched together.
    """
    docs: List[Document] = []
    root = data_dir / "UrologyBooks"

    for md_file in sorted(root.rglob("*.md")):
        parts = md_file.relative_to(root).parts
        # Expect: (book_title, ..., "vlm", filename)
        if len(parts) < 3 or parts[-2] != "vlm":
            continue

        book_title = parts[0]
        docs.append(Document(
            text=md_file.read_text(encoding="utf-8", errors="replace"),
            metadata={
                "source":         "urology_book",
                "document_title": book_title,
                "book_title":     book_title,
                "file_path":      str(md_file),
            },
            excluded_embed_metadata_keys=["file_path", "book_title"],
            excluded_llm_metadata_keys=["file_path", "book_title"],
        ))

    print(f"Urology books: {len(docs)} documents loaded")
    return docs


def load_gastroenterology_book_documents(data_dir: Path) -> List[Document]:
    """
    Load .md files from {data_dir}/GastroenterologyBooks.

    Same variable-depth path handling as load_urology_book_documents: MinerU
    run as `-o {title}` from inside the books directory repeats the title
    level, giving {title}/{title}/vlm/<file>.md.
    """
    docs: List[Document] = []
    root = data_dir / "GastroenterologyBooks"

    for md_file in sorted(root.rglob("*.md")):
        parts = md_file.relative_to(root).parts
        # Expect: (book_title, ..., "vlm", filename)
        if len(parts) < 3 or parts[-2] != "vlm":
            continue

        book_title = parts[0]
        docs.append(Document(
            text=md_file.read_text(encoding="utf-8", errors="replace"),
            metadata={
                "source":         "gastroenterology_book",
                "document_title": book_title,
                "book_title":     book_title,
                "file_path":      str(md_file),
            },
            excluded_embed_metadata_keys=["file_path", "book_title"],
            excluded_llm_metadata_keys=["file_path", "book_title"],
        ))

    print(f"Gastroenterology books: {len(docs)} documents loaded")
    return docs

# ── Collection builder ──────────────────────────────────────────────────────────

def build_collection(
    documents: List[Document],
    collection_name: str,
    chroma_client: chromadb.PersistentClient,
    embed_model: HuggingFaceEmbedding,
    rebuild: bool = True,
) -> VectorStoreIndex | None:
    if rebuild:
        try:
            chroma_client.delete_collection(collection_name)
            print(f"  Dropped existing collection '{collection_name}'")
        except Exception:
            pass

    if not documents:
        # Retrieval scripts call get_collection() unconditionally, so the collection
        # must exist even when this source contributes nothing (e.g. a demo corpus
        # with no textbook content).
        chroma_client.get_or_create_collection(collection_name)
        print(f"  No documents found — created empty collection '{collection_name}'.\n")
        return None

    # Split each document on markdown headers; inherits document metadata
    nodes = MarkdownNodeParser().get_nodes_from_documents(documents)
    print(f"  {len(nodes)} nodes after markdown splitting")

    # Tag each node with its position within its source document
    doc_counters: Dict[str, int] = {}
    for node in nodes:
        fp = node.metadata.get("file_path", "")
        node.metadata["chunk_index"] = doc_counters.get(fp, 0)
        doc_counters[fp] = doc_counters.get(fp, 0) + 1

    chroma_collection = chroma_client.get_or_create_collection(collection_name)
    vector_store      = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context   = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True,
    )
    print(f"  Collection '{collection_name}' ready.\n")
    return index

# ── Entry point ─────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                   help=f"Corpus root containing EADV/, books/, Ophthalmology/, Gastroenterology/ "
                        f"and Urology_2025/ (default: {DEFAULT_DATA_DIR})")
    p.add_argument("--chroma-path", default=DEFAULT_CHROMA_PATH,
                   help=f"Persistent ChromaDB directory (default: {DEFAULT_CHROMA_PATH})")
    p.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL,
                   help=f"HuggingFace embedding model (default: {DEFAULT_EMBED_MODEL})")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                   help="Device for the embedding pass (default: cuda)")
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                   help=f"Embedding batch size (default: {DEFAULT_BATCH_SIZE})")
    p.add_argument("--guidelines-collection", default="eadv_guidelines",
                   help="Collection name for EADV/ (default: eadv_guidelines)")
    p.add_argument("--books-collection", default="books",
                   help="Collection name for books/ (default: books)")
    p.add_argument("--ophthalmology-collection", default="ophthalmology_guidelines",
                   help="Collection name for Ophthalmology/ (default: ophthalmology_guidelines)")
    p.add_argument("--ophthalmology-book-collection", default="ophthalmology_book",
                   help="Collection name for OphthalmologyBooks/ (default: ophthalmology_book)")
    p.add_argument("--gastroenterology-collection", default="gastroenterology_guidelines",
                   help="Collection name for Gastroenterology/ (default: gastroenterology_guidelines)")
    p.add_argument("--urology-collection", default="urology_guidelines",
                   help="Collection name for Urology_2025/ (default: urology_guidelines)")
    p.add_argument("--urology-book-collection", default="urology_book",
                   help="Collection name for UrologyBooks/ (default: urology_book)")
    p.add_argument("--gastroenterology-book-collection", default="gastroenterology_book",
                   help="Collection name for GastroenterologyBooks/ (default: gastroenterology_book)")
    p.add_argument("--corpora", nargs="+",
                   choices=["books", "eadv", "ophthalmology_guidelines", "ophthalmology_book",
                            "gastroenterology", "gastroenterology_book", "urology", "urology_book"],
                   default=["books", "eadv", "ophthalmology_guidelines", "ophthalmology_book"],
                   help="Which corpora to build this run (default: all four dermatology/ophthalmology "
                        "corpora; gastroenterology and urology are opt-in via --corpora)")
    p.add_argument("--query-instruction", default=None,
                   help="Optional query-side instruction prefix; leave unset to match "
                        "the retrieval scripts, which encode queries without a prefix.")
    p.add_argument("--no-rebuild", action="store_true",
                   help="Append to existing collections instead of dropping them first")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        raise SystemExit(f"Corpus directory not found: {data_dir}")

    embed_model = get_embed_model(
        args.embed_model, args.device, args.batch_size, args.query_instruction
    )
    chroma_client = chromadb.PersistentClient(path=args.chroma_path)
    rebuild = not args.no_rebuild

    # (corpus key, label, loader, collection name)
    registry = [
        ("books",                    "Dermatology books",      load_books_documents,              args.books_collection),
        ("eadv",                     "EADV guidelines",        load_eadv_documents,                args.guidelines_collection),
        ("ophthalmology_guidelines", "Ophthalmology guidelines", load_ophthalmology_documents,      args.ophthalmology_collection),
        ("ophthalmology_book",       "Ophthalmology books",    load_ophthalmology_book_documents,  args.ophthalmology_book_collection),
        ("gastroenterology",         "Gastroenterology guidelines", load_gastroenterology_documents, args.gastroenterology_collection),
        ("urology",                  "Urology guidelines",     load_urology_documents,             args.urology_collection),
        ("urology_book",             "Urology books",          load_urology_book_documents,        args.urology_book_collection),
        ("gastroenterology_book",    "Gastroenterology books", load_gastroenterology_book_documents, args.gastroenterology_book_collection),
    ]

    for key, label, loader, collection_name in registry:
        if key not in args.corpora:
            continue
        print(f"=== {label} ===")
        build_collection(
            loader(data_dir),
            collection_name,
            chroma_client,
            embed_model,
            rebuild=rebuild,
        )

    print(f"Done. ChromaDB written to: {args.chroma_path}")


if __name__ == "__main__":
    main()
