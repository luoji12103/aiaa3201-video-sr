"""Part 3 learned frequency fusers, extracted from the evaluated source.

Architecture and arithmetic are retained. The arm belongs to each model and is
saved with checkpoints; no process-global arm or runtime monkeypatch is used.
"""
from __future__ import annotations
import numpy as np

def build_fuser(arm="a1"):
 import torch,torch.nn as nn
 class B(nn.Module):
  def __init__(s,i,o):
   super().__init__();s.n=nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.ReLU(),nn.Conv2d(o,o,3,padding=1),nn.ReLU())
  def forward(s,x):return s.n(x)
 class N(nn.Module):
  def __init__(s):
   super().__init__();s.a=B(7,24);s.d1=nn.Conv2d(24,40,3,2,1);s.b=B(40,40)
   s.d2=nn.Conv2d(40,56,3,2,1);s.c=B(56,56);s.u1=nn.ConvTranspose2d(56,40,4,2,1)
   s.e=B(80,40);s.u2=nn.ConvTranspose2d(40,24,4,2,1);s.f=B(48,24);s.o=nn.Conv2d(24,10,1)
   nn.init.zeros_(s.o.weight);s.o.bias.data[0]=-8.;s.o.bias.data[1:4]=-1.38629436
   s.o.bias.data[4:7]=-2.944439;s.o.bias.data[7:]=-8.
  def forward(s,x):
   a=s.a(x);b=s.b(s.d1(a));c=s.c(s.d2(b));y=s.e(torch.cat([s.u1(c),b],1))
   return s.o(s.f(torch.cat([s.u2(y),a],1)))
 if arm not in ("a1", "a2", "a3"): raise ValueError("unknown fuser arm")
 m=N(); m.arm=arm
 if arm=="a3":
  m.o=nn.Conv2d(24,4,1); nn.init.zeros_(m.o.weight)
  m.o.bias.data[:]=torch.tensor([-1.38629436,-2.944439,-8.,-8.])
 return m

def haar(x):
 v=x;bands=[]
 for _ in range(3):
  a=v[...,::2,::2];b=v[...,::2,1::2];c=v[...,1::2,::2];d=v[...,1::2,1::2]
  bands.append([(a-b+c-d)/2,(a+b-c-d)/2,(a-b-c+d)/2]);v=(a+b+c+d)/2
 return v,bands

def ihaar(ll,bs):
 import torch
 v=ll
 for lh,hl,hh in bs[::-1]:
  z=torch.empty(v.shape[0],v.shape[1],v.shape[-2]*2,v.shape[-1]*2,device=v.device,dtype=v.dtype)
  z[...,::2,::2]=(v+lh+hl+hh)/2;z[...,::2,1::2]=(v-lh+hl-hh)/2
  z[...,1::2,::2]=(v+lh-hl-hh)/2;z[...,1::2,1::2]=(v-lh-hl+hh)/2;v=z
 return v

def blur(x,sigma):
 import torch,torch.nn.functional as F
 radius=int(np.ceil(3*sigma));v=torch.arange(-radius,radius+1,device=x.device,dtype=x.dtype)
 k=torch.exp(-v.square()/(2*sigma*sigma));k=k/k.sum();c=x.shape[1]
 x=F.conv2d(F.pad(x,(radius,radius,0,0),mode='reflect'),k.view(1,1,1,-1).expand(c,1,1,-1),groups=c)
 return F.conv2d(F.pad(x,(0,0,radius,radius),mode='reflect'),k.view(1,1,-1,1).expand(c,1,-1,1),groups=c)

def mix(f,g,m,scale=1.):
 import torch,torch.nn.functional as F
 if not 0<=scale<=1:raise ValueError('FUSER2 scale must be in [0,1]')
 w=torch.sigmoid(m(torch.cat([f,g,(g-f).abs().mean(1,keepdim=True)],1)))
 if m.arm=='a3':
  w=blur(w,1.5);delta=g-f;prev=delta;z=f
  for j,sig in enumerate([1,2,4,8]):
   low=blur(delta,sig);z=z+scale*w[:,j:j+1]*(prev-low);prev=low
  return z,w
 fl,fb=haar(f);dl,db=haar(g-f)
 def weight(v,factor):
  v=F.avg_pool2d(v,factor)
  return blur(v,1.5) if m.arm=='a2' else v
 ll=fl+scale*weight(w[:,:1],8)*dl
 bs=[];ch=1
 for j in range(3):
  ww=weight(w[:,ch:ch+3],2**(j+1))
  bs.append([fb[j][k]+scale*ww[:,k:k+1]*db[j][k] for k in range(3)]);ch+=3
 return ihaar(ll,bs),w

fuse = mix

def load_fuser(path, device="cpu"):
 import torch
 ck=torch.load(path,map_location="cpu",weights_only=True)
 from pathlib import Path
 import json
 meta=json.loads(Path(path).with_suffix(".json").read_text())
 m=build_fuser(meta["arm"]); m.load_state_dict(ck["model"],strict=True)
 m.base=meta["base"]
 return m.to(device).eval()

def np_batch(frames,device):
 import torch
 return torch.from_numpy(np.asarray(frames).copy()).permute(0,3,1,2).to(device).float()/255.

def residual(model,f,g,device="cpu",tiled=False):
 import torch
 if f.shape!=g.shape: raise ValueError("F/G shapes differ")
 if f.shape[0]%8 or f.shape[1]%8: raise ValueError("Fuser HR dimensions must be divisible by 8")
 if not tiled:
  with torch.inference_mode(): z,_=mix(np_batch([f],device),np_batch([g],device),model,1.)
  return z[0].permute(1,2,0).float().cpu().numpy()*255-f
 h,w=f.shape[:2]; out=np.empty_like(f,dtype=np.float32)
 for y in range(0,h,384):
  for x in range(0,w,384):
   y0=max(0,y-64); x0=max(0,x-64); y1=min(h,y+384+64); x1=min(w,x+384+64)
   rr=residual(model,f[y0:y1,x0:x1],g[y0:y1,x0:x1],device)
   hh=min(384,h-y); ww=min(384,w-x)
   out[y:y+hh,x:x+ww]=rr[y-y0:y-y0+hh,x-x0:x-x0+ww]
 return out
