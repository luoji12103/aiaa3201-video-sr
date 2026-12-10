#!/usr/bin/env python3
"""Score aligned PNG sequences; temporal pairs never cross sequence boundaries."""
import argparse,csv,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vsrkit.io import read_seq
from vsrkit import metrics as M,temporal as T

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--sr",type=Path,required=True);p.add_argument("--gt",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--device",default="cpu");p.add_argument("--metrics",nargs="+",choices=["psnr","ssim","lpips","temporal","dists","grid","fid"],default=["psnr","ssim","lpips","temporal","dists","grid","fid"]);a=p.parse_args()
 seqs=[Path(".")] if list(a.gt.glob("*.png")) else sorted({p.parent.relative_to(a.gt) for p in a.gt.rglob("*.png")})
 rows=[];outputs=[];references=[]
 for seq in seqs:
  ns,sr=read_seq(a.sr/seq);ng,gt=read_seq(a.gt/seq)
  if ns!=ng or any(x.shape!=y.shape for x,y in zip(sr,gt)):raise ValueError("frame names or shapes differ")
  row={"seq":seq.as_posix(),"n_frames":len(sr)}
  for metric,fn in [("psnr",M.psnr),("ssim",M.ssim)]:
   if metric in a.metrics:row[metric+"_y"]=float(np.mean([fn(x,y) for x,y in zip(sr,gt)]))
  if "lpips" in a.metrics:row["lpips"]=float(np.mean([M.lpips_dist(x,y,device=a.device) for x,y in zip(sr,gt)]))
  if "dists" in a.metrics:row["dists"]=float(np.mean([M.dists_dist(x,y,device=a.device) for x,y in zip(sr,gt)]))
  if "temporal" in a.metrics:row.update(T.signed_tlpips(sr,gt,a.device))
  if "grid" in a.metrics:row.update(M.grid_k(sr,gt))
  if "fid" in a.metrics:outputs.extend(sr);references.extend(gt)
  rows.append(row)
 aggregate={"seq":"ALL","n_frames":sum(r["n_frames"] for r in rows)}
 for k in rows[0]:
  if k not in ("seq","n_frames","n_pairs"):
   aggregate[k]=float(np.average([r[k] for r in rows],weights=[r["n_frames"] for r in rows]))
 if "temporal" in a.metrics:
  aggregate["n_pairs"]=sum(r["n_pairs"] for r in rows)
  for k in ("tlpips","signed_d_sr_minus_d_gt"):aggregate[k]=float(np.average([r[k] for r in rows],weights=[r["n_pairs"] for r in rows]))
 if "grid" in a.metrics:
  for k in (1,2,3):aggregate[f"grid_{k}"]=aggregate[f"grid_raw_{k}"]/aggregate[f"gt_grid_raw_{k}"]
 if "fid" in a.metrics:aggregate["fid"]=M.fid_from_features(M.inception_features(outputs,device=a.device),M.inception_features(references,device=a.device))
 rows.append(aggregate);a.output.parent.mkdir(parents=True,exist_ok=True)
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with a.output.open("w",newline="") as f:
  writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
 print(a.output)
if __name__=="__main__":main()
