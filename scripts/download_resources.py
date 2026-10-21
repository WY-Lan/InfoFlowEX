#!/usr/bin/env python3
"""Download the public BIE-Corpus release from Zenodo with checksum checks.

Zenodo may return multiple assets; use --list first and select an asset with
--file. Restricted MedDX-MD8 records are intentionally not downloadable here.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
from urllib.request import Request, urlopen

API = "https://zenodo.org/api/records/20843433"

def get_json(url):
    with urlopen(Request(url, headers={"User-Agent":"InfoFlowEX/0.1"}), timeout=60) as r: return json.load(r)

def download(url, target, checksum=None):
    algorithm, expected = (checksum.split(":", 1) if checksum and ":" in checksum else ("sha256", checksum))
    h=hashlib.new(algorithm); target.parent.mkdir(parents=True,exist_ok=True)
    with urlopen(Request(url, headers={"User-Agent":"InfoFlowEX/0.1"}), timeout=120) as r, target.open("wb") as f:
        while chunk:=r.read(1024*1024): f.write(chunk); h.update(chunk)
    digest=h.hexdigest()
    if expected and expected != digest: raise RuntimeError(f"{algorithm} checksum mismatch: expected {expected}, got {digest}")
    return digest

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--output-dir",default="data/raw"); ap.add_argument("--list",action="store_true"); ap.add_argument("--file",help="exact Zenodo filename to download"); args=ap.parse_args()
    record=get_json(API); files=record.get("files",[])
    if args.list or not args.file:
        print(json.dumps([{"key":f.get("key"),"size":f.get("size"),"checksum":f.get("checksum"),"url":f.get("links",{}).get("self")} for f in files],indent=2))
        if not args.file: return
    choices=[f for f in files if f.get("key")==args.file]
    if not choices: raise SystemExit(f"File not found. Run --list; available: {[f.get('key') for f in files]}")
    f=choices[0]; target=Path(args.output_dir)/f["key"]; digest=download(f["links"]["self"],target,f.get("checksum")); print(json.dumps({"path":str(target),"sha256":digest},indent=2))
if __name__=="__main__": main()
