# Item generation

Reader-study item builders are grouped by the provenance of their source
material. Code and generated data intentionally live in separate trees.

## Pipelines

- `pubmed_cases/` transforms open-access case reports into either diagnosis-only
  or paired diagnosis/next-investigation items.
- `medqa/` preserves an existing MedQA diagnosis question and generates the
  paired next-investigation question.
- `common/` contains integrations shared across sources.

The corresponding local artifacts live below:

```text
data/
├── pubmed_cases/<specialty>/{raw,intermediate,generated,review}/
└── medqa/<specialty>/{generated,review}/
```

Those data directories are ignored because they contain large corpora,
generated records, and local review outputs. Configuration files under
`configs/` hold the canonical paths.

Run the PubMed paired-item pipeline from the repository root:

```bash
item_generation/pubmed_cases/run_pipeline.sh --config configs/item_generation/pubmed_paired_items_gastroenterology.yaml
```
