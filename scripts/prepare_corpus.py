#!/usr/bin/env python3
"""Align BIE-Corpus-PA records and export LlamaFactory + NER/RE benchmarks."""
from __future__ import annotations
import argparse, json, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from infoflowex.alignment import OntologyAligner, alignment_report
from infoflowex.data import read_jsonl, write_jsonl, to_alpaca, make_benchmark


def iter_inputs(paths):
    for path in paths:
        p=Path(path)
        for file in sorted(p.glob("*.jsonl")) if p.is_dir() else [p]:
            yield from read_jsonl(file)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", nargs="+", required=True, help="one or more JSONL files/directories containing BIE-Corpus-PA records")
    ap.add_argument("--output-dir", default="data/processed")
    ap.add_argument("--lexical-only", action="store_true", help="skip CODER/sentence-transformers and use deterministic lexical alignment")
    ap.add_argument("--negative-schemas", type=int, default=2)
    args=ap.parse_args()
    out=Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    records=list(iter_inputs(args.input))
    if not records: raise SystemExit("No JSONL records found")
    raw=[r.as_dict() for r in records]
    for row in raw:
        for entity in row.get("entities", []): entity["source_label"]=entity.get("label", "Unknown")
    aligned=OntologyAligner().align_records(raw, use_embeddings=not args.lexical_only)
    write_jsonl(aligned, out/"bie_corpus.jsonl")
    aligned_records=[]
    from infoflowex.data import record_from_dict
    aligned_records=[record_from_dict(x,i) for i,x in enumerate(aligned)]
    by_split={"train":[],"validation":[],"test":[]}
    for i,r in enumerate(aligned_records): by_split.setdefault(r.split,[]).append(to_alpaca(r, negative_schema_count=args.negative_schemas, seed=i))
    # Holdout aliases are accepted, but LlamaFactory only trains on train by default.
    for split, rows in by_split.items(): write_jsonl(rows, out/f"instruction_{split}.jsonl")
    ner,recs=make_benchmark(aligned_records)
    write_jsonl(ner, out/"ner_bench.jsonl"); write_jsonl(recs, out/"re_bench.jsonl")
    report=alignment_report(aligned)
    report["records"]=len(aligned); report["splits"]={k:len(v) for k,v in by_split.items()}; report["entities"]=sum(len(r.entities) for r in aligned_records); report["relations"]=sum(len(r.relations) for r in aligned_records)
    (out/"alignment_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,default=dict),encoding="utf-8")
    print(json.dumps({"records":report["records"],"entities":report["entities"],"relations":report["relations"],"splits":report["splits"],"output":str(out)},ensure_ascii=False,indent=2))

if __name__=="__main__": main()
