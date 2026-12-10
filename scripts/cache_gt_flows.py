#!/usr/bin/env python3
"""Create original GT-only RAFT caches once, without extra quality evaluation."""
import argparse
from pathlib import Path
import sys
import numpy as np
PHASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PHASE))
from vsrkit.io import DATASETS,STORE,cache_key,read_seq
from vsrkit.temporal import reference_flows

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset",required=True,choices=sorted(DATASETS))
    ap.add_argument("--device",default="cuda")
    a=ap.parse_args()
    cfg=DATASETS[a.dataset]
    if cfg["class"]!="FR":raise ValueError("GT flow creation requires FR")
    for seq in cfg["seqs"]:
        path=STORE/"cache/flows"/cache_key(a.dataset)/f"{seq}.npz"
        if path.exists():
            print("reuse original GT flow",path,flush=True)
            continue
        names,gt=read_seq(STORE/"data"/cfg["gt"].format(seq=seq))
        flows=reference_flows(gt,a.device)
        print("cwd:",Path.cwd(),"writing",path,flush=True)
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_name(path.stem+".part.npz")
        np.savez(temporary,flow=np.stack([f["flow"] for f in flows]),
                 mask=np.stack([f["mask"] for f in flows]),mag=np.stack([f["mag"] for f in flows]))
        temporary.replace(path)
        print(a.dataset,seq,len(names),"GT flow cache complete",flush=True)
if __name__=="__main__":main()
