# ChromaDB stores

Persistent retrieval indexes are grouped by clinical specialty:

```text
chromadbs/
├── dermatology/
├── gastroenterology/
├── ophthalmology/
└── urology/
```

`dermatology/` is the database formerly named `chromadb_snowflakev2`. Its name
referred to the Snowflake embedding model, whereas the other databases were
named by specialty. The specialty-based layout keeps storage paths independent
of a replaceable model choice.

Each specialty directory is a self-contained persistent Chroma database and
may hold multiple collections. The database contents are local, large, and
ignored by Git; this README remains version controlled.
