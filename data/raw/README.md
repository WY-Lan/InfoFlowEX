# Raw data

Place the downloaded Zenodo BIE-Corpus release here, or provide one or more JSONL files to `scripts/prepare_corpus.py`. No fabricated examples are included in this repository.

Each input JSONL row can use this portable format:

```json
{"id":"...","text":"...","entities":[{"text":"EGFR","label":"Gene"}],"relations":[],"source":"BC5CDR","split":"train","domain":"genes_and_proteins"}
```

The importer also accepts common aliases (`span`/`mention`, `type`/`entity_type`, `start`/`end`, `head`/`tail`).
