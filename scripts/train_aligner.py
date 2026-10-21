#!/usr/bin/env python3
"""Train frozen biomedical embeddings plus the ontology MLP classifier."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from infoflowex.alignment import OntologyAligner
from infoflowex.schema import ENTITY_SCHEMAS, resolve_schema

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--input',required=True); ap.add_argument('--model',default='GanjinZero/UMLSBert_ENG'); ap.add_argument('--epochs',type=int,default=20); args=ap.parse_args()
    rows=[json.loads(x) for x in Path(args.input).read_text(encoding='utf-8').splitlines() if x.strip()]
    allowed={s.name for s in ENTITY_SCHEMAS}; texts=[]; labels=[]
    for row in rows:
        label=resolve_schema(str(row.get('label',row.get('type','Unknown'))))
        if label in allowed: texts.append(str(row['text'])); labels.append(label)
    if not texts: raise SystemExit('No valid rows; labels must resolve to the 25 entity schemas')
    OntologyAligner(model_name=args.model).fit_mlp(texts,labels,epochs=args.epochs)
    print(json.dumps({'rows':len(texts),'classes':{x:labels.count(x) for x in sorted(set(labels))},'model':args.model},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
