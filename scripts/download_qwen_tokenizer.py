#!/usr/bin/env python3
"""Fetch only the pinned public Qwen tokenizer/config files, never model weights."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
EXPECTED = {
    "tokenizer.json": (12807982,"5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
    "tokenizer_config.json": (16710,"316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8"),
    "chat_template.jinja": (7756,"a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"),
    "config.json": (3161,"ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670"),
}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/".cache/qwen35_4b_tokenizer")
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args(argv)
    out=args.output.resolve()
    if not out.is_relative_to(ROOT/".cache") or any(p.is_symlink() for p in (args.output,*args.output.parents)):
        raise ValueError("Tokenizer cache must be inside this project's .cache without symlinks")
    if not args.verify_only: out.mkdir(parents=True,exist_ok=True)
    files=[]
    for name,(size,sha) in EXPECTED.items():
        path=out/name
        url=f"https://huggingface.co/Qwen/Qwen3.5-4B/resolve/{REVISION}/{name}"
        if not path.exists() and not args.verify_only:
            with urllib.request.urlopen(url,timeout=45) as response: raw=response.read(size+1)
            if len(raw)!=size or hashlib.sha256(raw).hexdigest()!=sha:
                raise ValueError("Downloaded tokenizer bytes differ from the pinned source inventory")
            with path.open("xb") as handle: handle.write(raw)
        if not path.is_file() or path.stat().st_size!=size or hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            raise ValueError("Missing or changed tokenizer file: "+name)
        files.append({"path":name,"bytes":size,"sha256":sha,"url":url})
    manifest={"model_id":"Qwen/Qwen3.5-4B","revision":REVISION,"tokenizer_only":True,
              "model_weights_downloaded":False,"files":files}
    target=out/"source_manifest.json"
    if target.exists():
        if json.loads(target.read_text())!=manifest: raise ValueError("Existing tokenizer manifest differs")
    elif args.verify_only: raise ValueError("Tokenizer provenance manifest is missing")
    else:
        with target.open("x") as handle: json.dump(manifest,handle,indent=2);handle.write("\n")
    print(json.dumps({"status":"verified","files":len(files),"bytes":sum(v[0] for v in EXPECTED.values()),"model_weights_downloaded":False}))
    return 0


if __name__=="__main__": raise SystemExit(main())
