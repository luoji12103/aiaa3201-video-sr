#!/usr/bin/env python3
"""Train the evaluated Part 3 frequency fuser or render its cached residual recipe."""
from __future__ import annotations
import argparse,csv,json,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vsrkit.fuser import build_fuser,load_fuser,mix,np_batch,residual
from vsrkit.io import read_seq,read_frame,write_frame,dump_json
from vsrkit.fusion import to_uint8
from vsrkit import metrics as M


def render(fs,rs,scale):
    return [to_uint8(f.astype(np.float32)+scale*r) for f,r in zip(fs,rs)]


def match_residual(fs,rs,gts,target):
    """Evaluated bounded bisection: no extrapolation beyond [0,1]."""
    trace=[]
    def measure(s):
        score=float(np.mean([M.psnr(x,y) for x,y in zip(render(fs,rs,s),gts)]))
        trace.append([float(s),score]);return score
    lo,hi=0.,1.;pa,pb=measure(lo),measure(hi)
    if abs(pa-target)<=.001:return dict(status="matched",s=lo,psnr_y=pa,trace=trace)
    if abs(pb-target)<=.001:return dict(status="matched",s=hi,psnr_y=pb,trace=trace)
    if (pa-target)*(pb-target)>0:return dict(status="unavailable",trace=trace)
    for _ in range(18):
        mid=(lo+hi)/2;pm=measure(mid)
        if abs(pm-target)<=.001:break
        if (pa-target)*(pm-target)<=0:hi=mid
        else:lo=mid;pa=pm
    return dict(status="matched" if abs(pm-target)<=.02 else "unavailable",s=mid,psnr_y=pm,trace=trace)


def load_items(root,seqs):
    items=[]
    for seq in seqs:
        names,f=read_seq(root/"F"/seq);ng,g=read_seq(root/"G"/seq)
        if names!=ng:raise ValueError("F/G names differ")
        gt=[read_frame(root/"GT"/seq/n) for n in names]
        items.append(dict(seq=seq,names=names,f=f,g=g,gt=gt))
    return items


def make_batch(ds,rng,batch,dev):
    # Exact sequence/adjacent-pair/patch sampling from the evaluated trainer.
    chosen=rng.choice(len(ds),size=batch,replace=False);F=[];G=[];GT=[];FP=[];GP=[];GTP=[]
    for i in chosen:
        d=ds[int(i)];t=int(rng.integers(1,len(d['g'])));h,w=d['gt'][t].shape[:2]
        y=int(rng.integers(0,h-256+1));x=int(rng.integers(0,w-256+1))
        F.append(d['f'][t][y:y+256,x:x+256]);G.append(d['g'][t][y:y+256,x:x+256]);GT.append(d['gt'][t][y:y+256,x:x+256])
        FP.append(d['f'][t-1][y:y+256,x:x+256]);GP.append(d['g'][t-1][y:y+256,x:x+256]);GTP.append(d['gt'][t-1][y:y+256,x:x+256])
    return [np_batch(x,dev) for x in (F,G,GT,FP,GP,GTP)]


def validate(model,items,dev):
    fs=[];rs=[];gt=[]
    for d in items:
        for f,g,t in zip(d['f'][:8],d['g'][:8],d['gt'][:8]):
            fs.append(f);rs.append(residual(model,f,g,dev));gt.append(t)
    target=float(np.mean([M.psnr(f,t) for f,t in zip(fs,gt)]))-.15
    row=match_residual(fs,rs,gt,target)
    if row['status']=='matched':
        out=render(fs,rs,row['s'])
        row['lpips']=float(np.mean([M.lpips_dist(x,y,device=dev) for x,y in zip(out,gt)]))
    return row


def train(a):
    import torch
    cfg=json.loads(a.config.read_text())
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']);rng=np.random.default_rng(cfg['seed'])
    ds=load_items(a.train_root,cfg['train_sequences']);val=load_items(a.val_root,cfg['validation_sequences'])
    model=build_fuser(cfg['arm']).to(a.device)
    with torch.no_grad():
        fine,middle=cfg['init_fine'],cfg['init_middle']
        if model.arm=='a3':model.o.bias[:]=torch.tensor([np.log(fine/(1-fine)),np.log(middle/(1-middle)),-8.,-8.],device=a.device)
        else:model.o.bias[1:4]=float(np.log(fine/(1-fine)));model.o.bias[4:7]=float(np.log(middle/(1-middle)))
    opt=torch.optim.Adam(model.parameters(),lr=cfg['lr'])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg['cosine_T_max'],eta_min=cfg['lr']*.01)
    amp=a.device.startswith('cuda');scaler=torch.amp.GradScaler('cuda',enabled=amp)
    lp=M.lpips_model(device=a.device).eval();lp.requires_grad_(False)
    rows=[];vals=[];start=time.perf_counter()
    dump_json(a.output/'configuration.json',cfg)
    for step in range(1,cfg['max_steps']+1):
        model.train();f,g,gt,fp,gp,gtp=make_batch(ds,rng,cfg['batch'],a.device);opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda' if amp else 'cpu',enabled=amp):
            z,_=mix(f,g,model);ch=((z-gt).square()+1e-6).sqrt().mean();ll=lp(z*2-1,gt*2-1).mean();tm=z.new_zeros(())
            if cfg['mu']>0:
                zp,_=mix(fp,gp,model);tm=((z-zp)-(gt-gtp)).abs().mean()
            loss=ch+cfg['lambda_']*ll+cfg['mu']*tm
        if not torch.isfinite(loss):raise ValueError('nonfinite training loss')
        scaler.scale(loss).backward();scaler.step(opt);scaler.update();sched.step()
        if step==1 or step%100==0:
            rows.append(dict(step=step,loss=float(loss),charbonnier=float(ch),lpips=float(ll),temporal=float(tm),lr=opt.param_groups[0]['lr'],elapsed_s=time.perf_counter()-start));print(rows[-1],flush=True)
        if step%5000==0:
            model.eval();q=validate(model,val,a.device);q['step']=step;vals.append(q)
            dump_json(a.output/'validation.json',vals)
            torch.save(dict(model=model.state_dict(),arm=model.arm,base=cfg['base'],steps=step,seed=cfg['seed']),a.output/f'checkpoint_{step:06d}.pt')
            recent=vals[-3:]
            if step>=cfg['min_steps'] and len(recent)==3 and all(r['status']=='matched' for r in recent):
                if max(recent[0]['lpips']-recent[1]['lpips'],recent[1]['lpips']-recent[2]['lpips'])<=.0002:break
    torch.save(dict(model=model.state_dict(),arm=model.arm,base=cfg['base'],steps=step,seed=cfg['seed']),a.output/'weights.pt')
    dump_json(a.output/'weights.json',dict(arm=model.arm,base=cfg['base'],steps=step,seed=cfg['seed']))
    with (a.output/'training_curve.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    t=sub.add_parser('train');t.add_argument('--train-root',type=Path,required=True);t.add_argument('--val-root',type=Path,required=True);t.add_argument('--config',type=Path,default=Path('configs/fuser_iart_a1.json'));t.add_argument('--output',type=Path,required=True);t.add_argument('--device',default='cuda')
    i=sub.add_parser('infer');i.add_argument('--f-dir',type=Path,required=True);i.add_argument('--g-dir',type=Path,required=True);i.add_argument('--output-dir',type=Path,required=True);i.add_argument('--weights',type=Path,required=True);i.add_argument('--scale',type=float,default=1.);i.add_argument('--device',default='cpu');i.add_argument('--tiled',action='store_true')
    a=p.parse_args()
    if a.cmd=='train':train(a);return
    if not 0<=a.scale<=1:p.error('scale must be in [0,1]')
    if a.output_dir.exists():p.error('output directory already exists')
    names,f=read_seq(a.f_dir);ng,g=read_seq(a.g_dir)
    if names!=ng:p.error('F/G names differ')
    model=load_fuser(a.weights,a.device)
    for n,x,y in zip(names,f,g):write_frame(a.output_dir/n,to_uint8(x.astype(np.float32)+a.scale*residual(model,x,y,a.device,a.tiled)))
    print(f'wrote {len(names)} frames')
if __name__=='__main__':main()
