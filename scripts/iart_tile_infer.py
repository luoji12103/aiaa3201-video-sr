#!/usr/bin/env python3
"""IART x4 inference: full time context per tile, aligned origins and feathering."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vsrkit.io import read_seq, write_frame

def dependencies(vendor, basicsr):
 import types,importlib,logging,ast,torch
 root=basicsr/"basicsr"
 # Bypass unrelated training auto-imports; all called architecture code is upstream.
 for name,path in [('basicsr',root),('basicsr.archs',root/'archs'),('basicsr.utils',root/'utils'),('basicsr.ops',root/'ops'),('archs',vendor/'archs')]:
  m=types.ModuleType(name);m.__path__=[str(path)];sys.modules[name]=m
 sys.modules['basicsr.utils'].get_root_logger=logging.getLogger
 # PSRT imports ConvResidualBlocks; load that upstream class alone, avoiding unused EDVR.
 util=importlib.import_module('basicsr.archs.arch_util')
 tree=ast.parse((root/'archs/basicvsr_arch.py').read_text())
 node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ConvResidualBlocks')
 m=types.ModuleType('basicsr.archs.basicvsr_arch')
 m.__dict__.update(torch=torch,nn=torch.nn,make_layer=util.make_layer,ResidualBlockNoBN=util.ResidualBlockNoBN)
 exec(compile(ast.Module(body=[node],type_ignores=[]),'BasicSR/basicvsr_arch.py','exec'),m.__dict__)
 sys.modules[m.__name__]=m

def positions(n, tile, overlap):
    if n<=tile: return [0]
    step=tile-overlap
    points=list(range(0,n-tile+1,step))
    end=((n-tile+7)//8)*8
    if points[-1]!=end: points.append(end)
    return points

def feather(starts, k, n, tile):
    start=starts[k]; end=min(start+tile,n); length=(end-start)*4
    w=np.ones(length,np.float32)
    if k:
        overlap=(min(starts[k-1]+tile,n)-start)*4
        if overlap>0: w[:overlap]*=np.arange(1,overlap+1,dtype=np.float32)/(overlap+1)
    if k+1<len(starts):
        overlap=(end-starts[k+1])*4
        if overlap>0: w[-overlap:]*=np.arange(overlap,0,-1,dtype=np.float32)/(overlap+1)
    return w

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--input-dir",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True)
 p.add_argument("--iart-source",type=Path,required=True);p.add_argument("--basicsr-source",type=Path,required=True)
 p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--spynet",type=Path,required=True)
 p.add_argument("--tile-hw",type=int,nargs=2,default=[184,320]);p.add_argument("--overlap",type=int,default=32)
 p.add_argument("--device",default="cuda");a=p.parse_args()
 if a.output_dir.exists():p.error("output directory already exists")
 th,tw=a.tile_hw
 if any(v%8 for v in (th,tw,a.overlap)) or not 0<a.overlap<min(th,tw):p.error("tiles/overlap must be multiples of 8, with 0 < overlap < tile")
 import torch
 import torch.nn.functional as TF
 dependencies(a.iart_source,a.basicsr_source)
 from archs.iart_arch import IART
 model=IART(mid_channels=64,embed_dim=120,depths=[6,6,6],num_heads=[6,6,6],window_size=[3,8,8],num_frames=3,cpu_cache_length=100,is_low_res_input=True,spynet_path=str(a.spynet))
 ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True);model.load_state_dict(ck.get("params",ck),strict=True);model=model.eval().to(a.device)
 names,lr=read_seq(a.input_dir);h,w=lr[0].shape[:2]
 ys=positions(h,th,a.overlap);xs=positions(w,tw,a.overlap)
 x=torch.from_numpy(np.stack(lr)).permute(0,3,1,2).float().div(255)[None]
 acc=np.zeros((len(lr),h*4,w*4,3),np.float32);weights=np.zeros((h*4,w*4),np.float32)
 with torch.inference_mode():
  for iy,sy in enumerate(ys):
   for ix,sx in enumerate(xs):
    bh,bw=min(th,h-sy),min(tw,w-sx);z=x[:,:,:,sy:sy+bh,sx:sx+bw].contiguous().to(a.device)
    ph,pw=(-bh)%8,(-bw)%8
    if ph or pw:z=TF.pad(z.flatten(0,1),(0,pw,0,ph),mode="reflect").view(1,len(lr),3,bh+ph,bw+pw)
    model.is_mirror_extended=False
    y=model(z)[0,:,:,:bh*4,:bw*4].permute(0,2,3,1).float().cpu().numpy()
    weight=feather(ys,iy,h,th)[:,None]*feather(xs,ix,w,tw)[None,:]
    acc[:,sy*4:(sy+bh)*4,sx*4:(sx+bw)*4]+=y*weight[None,:,:,None]
    weights[sy*4:(sy+bh)*4,sx*4:(sx+bw)*4]+=weight
    print("tile",sy,sx,bh,bw,flush=True)
 if not np.all(weights>0):raise ValueError("uncovered pixels")
 acc/=weights[None,:,:,None]
 for name,im in zip(names,acc):write_frame(a.output_dir/name,np.rint(np.clip(im,0,1)*255).astype(np.uint8))
if __name__=="__main__":main()
