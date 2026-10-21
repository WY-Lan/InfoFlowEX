#!/usr/bin/env python3
"""Evaluate JSONL predictions with strict NER/RE F1 and bootstrap CI."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
from infoflowex.metrics import strict_f1, relation_f1, bootstrap_ci

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--gold",required=True); ap.add_argument("--pred",required=True); ap.add_argument("--task",choices=["ner","re"],default="ner"); ap.add_argument("--bootstrap",type=int,default=1000); args=ap.parse_args()
    gold=[json.loads(x) for x in Path(args.gold).read_text(encoding="utf-8").splitlines() if x.strip()]
    pred=[json.loads(x) for x in Path(args.pred).read_text(encoding="utf-8").splitlines() if x.strip()]
    field="entities" if args.task=="ner" else "relations"
    result=(strict_f1 if args.task=="ner" else relation_f1)([x.get(field,[]) for x in gold],[x.get(field,[]) for x in pred])
    per_sample=[]
    for g,p in zip(gold,pred):
        one=(strict_f1 if args.task=="ner" else relation_f1)([[*g.get(field,[])]],[[*p.get(field,[])]])
        per_sample.append(one["macro_f1"])
    result["bootstrap_95_ci"]=bootstrap_ci(per_sample,n_resamples=args.bootstrap)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
