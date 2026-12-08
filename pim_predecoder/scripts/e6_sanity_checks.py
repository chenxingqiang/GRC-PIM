import sys, json, itertools
from pathlib import Path
import numpy as np, torch
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from pim_predecoder.core.codec import GF, load_HG, encode, bp_decode
from pim_predecoder.core.noise import symbols_to_bits
from pim_predecoder.core.noise3d import apply_pim_noise_3d
from pim_predecoder.core.gemv_calibrator import soft_llr_product

K_INFO=1024; P=5e-3; PDRIFT=5e-3; PBURST=5e-3; T=4
H,G=load_HG(str(ROOT),info_length=K_INFO,rate='16_17'); N=G.shape[1]
BS=500; BLKBITS=BS*N*2
d=json.load(open('/tmp/e6_result.json'))

# ---------- 1) paired stratified bootstrap + raw counts from stored blocks ----------
order=[('orig_K2','Original'),('orig_K3','Original'),('orig_K4','Original'),
       ('stat_K2','Stationary'),('stat_K3','Stationary'),('stat_K4','Stationary')]
rng=np.random.default_rng(11); boot={}
for key,ch in order:
    ms=d['gain_ci'][key].keys() if False else ['temp','hist','order','gemv']
    # reconstruction: blocks stored under raw? they are in results key inside json['raw']? we stored blocks only in gain_ci? fix: read from a re-run? Use raw BER only.
    pass
print("NOTE: blocks not stored in json (only ber/gain/ci); paired bootstrap needs per-block counts.", flush=True)

# Tally raw counts from ber*gain denominator: BER*bits
counts={}
for key,ch in order:
    bpber=d['raw'][key]['bp']; bpE=bpber*BLKBITS*d['config']['nb']*d['config']['seeds'].__len__()*BS/BS
    # total bits per config = nb*seeds*BS*N*2
    totalbits=d['config']['nb']*len(d['config']['seeds'])*BS*N*2
    row={'bpE':d['raw'][key]['bp']*totalbits,'bits':totalbits}
    for m in ['temp','hist','order','gemv']:
        row[m+'E']=d['raw'][key][m]*totalbits
    counts[key]=row

# ---------- LUT / temp training (same as E6) ----------
def gen(seed,premode,persist,nb,bs):
    r=np.random.default_rng(seed); out=[]
    for _ in range(nb):
        info=r.integers(0,GF,size=(bs,K_INFO)); clean=encode(info,G)
        noisy=apply_pim_noise_3d(clean,T,P,p_drift=PDRIFT,drift_persist=persist,p_row_burst=PBURST,rng=r,drift_pre_window=premode)
        out.append((noisy,clean))
    return out
def obs_of(n):
    B,Tt,x=n.shape; b=n.reshape(B,Tt,x//2,2); return (b[...,0]*2+b[...,1]).astype(np.int64)
_HIST={t:i for i,t in enumerate(itertools.combinations_with_replacement(range(4),T))}; NH=len(_HIST); NO=4**T
def hist_id(o):
    B,Tt,n=o.shape; s=np.sort(o.transpose(0,2,1),-1); ids=np.empty((B,n),np.int64)
    for b in range(B):
        for j in range(n): ids[b,j]=_HIST[tuple(int(x) for x in s[b,j])]
    return ids
def order_id(o):
    B,Tt,n=o.shape; w=(4**np.arange(Tt)).astype(np.int64); return (o.transpose(0,2,1)*w).sum(-1).astype(np.int64)

tr=gen(909,False,3,6,500)
cnt_h=np.zeros((NH,3)); cnt_o=np.zeros((NO,3)); sup_h=set(); sup_o=set()
for noisy,clean in tr:
    o=obs_of(noisy); hi=hist_id(o); oi=order_id(o)
    np.add.at(cnt_h,(hi.reshape(-1),clean.reshape(-1)),1); np.add.at(cnt_o,(oi.reshape(-1),clean.reshape(-1)),1)
    sup_h|=set(np.unique(hi).tolist()); sup_o|=set(np.unique(oi).tolist())
def mk(alpha): return np.log(cnt_h+alpha), np.log(cnt_o+alpha)

# ---------- 4) support coverage + error contribution (orig K3, orig K2) ----------
def coverage(premode,persist,nb=3):
    lut_h,lut_o=mk(0.5); unseen_h=unseen_o=0; tot=0; err_unseen_o=0; err_all_o=0
    dblk=gen(5000+persist,premode,persist,nb,BS)
    for noisy,clean in dblk:
        o=obs_of(noisy); hi=hist_id(o); oi=order_id(o)
        uh=~np.isin(hi,list(sup_h)); uo=~np.isin(oi,list(sup_o))
        unseen_h+=int(uh.sum()); unseen_o+=int(uo.sum()); tot+=hi.size
        x,_,_=bp_decode(lut_o[oi],H,n_iter=3,early_stop=True)
        e=(symbols_to_bits(x)!=symbols_to_bits(clean))
        err_all_o+=int(e.sum()); err_unseen_o+=int((e&np.repeat(uo,2,axis=1)).sum())
    return dict(unseen_hist_frac=unseen_h/tot, unseen_order_frac=unseen_o/tot, order_err_unseen_share=err_unseen_o/max(err_all_o,1))

# ---------- 3) BP scale invariance (subtract per-symbol max) ----------
def scale_check(premode,persist):
    lut_h,lut_o=mk(0.5); noisy,clean=gen(7000,premode,persist,1,BS)[0]
    o=obs_of(noisy); ll=lut_o[order_id(o)]
    x1,_,_=bp_decode(ll,H,3,True); ll2=ll-ll.max(-1,keepdims=True); x2,_,_=bp_decode(ll2,H,3,True)
    return dict(same_decisions=bool((x1==x2).all()))

# ---------- regime: all-correct / 3:1 / 2:2 / all-same-wrong vectors ----------
def toy():
    lut_h,lut_o=mk(0.5); a=1; b=2
    cases={'all-correct':[a,a,a,a],'3:1':[a,a,a,b],'2:2':[a,a,b,b],'all-wrong':[b,b,b,b]}
    out={}
    for name,reads in cases.items():
        obs=np.array([[reads]]).reshape(1,4,1)  # (1,T,1)
        # B' needs noisy bits: obs-> bits
        bits=np.stack([(obs>>1)&1,obs&1],-1).reshape(1,4,2)
        bpl=soft_llr_product(bits,P)[0,0]
        hl=lut_h[hist_id(obs)[0,0]]; ol=lut_o[order_id(obs)[0,0]]
        out[name]={'bp':bpl.round(2).tolist(),'hist':hl.round(2).tolist(),'order':ol.round(2).tolist(),
                   'bp_argmax':int(bpl.argmax()),'hist_argmax':int(hl.argmax()),'order_argmax':int(ol.argmax())}
    return out

# ---------- 5) smoothing sensitivity on orig K3 ----------
def smooth(persist=3,premode=False):
    dblk=gen(8000,premode,persist,3,BS); s={}
    for al in (0.05,0.5,2.0):
        lh,lo=mk(al); ebp=eh=eo=0; bits=0
        for noisy,clean in dblk:
            o=obs_of(noisy); bp=soft_llr_product(noisy,P)
            for nm,ll in [('bp',bp),('hist',lh[hist_id(o)]),('order',lo[order_id(o)])]:
                x,_,_=bp_decode(ll,H,3,True); e=int((symbols_to_bits(x)!=symbols_to_bits(clean)).sum())
                if nm=='bp': ebp+=e
                elif nm=='hist': eh+=e
                else: eo+=e
            bits+=clean.size*2
        s[al]=dict(hist_gain=ebp/max(eh,1), order_gain=ebp/max(eo,1))
    return s

res={'counts':{k:{kk:float(vv) for kk,vv in v.items()} for k,v in counts.items()},
     'coverage_origK3':coverage(False,3),'coverage_origK2':coverage(False,2),
     'scale_origK3':scale_check(False,3),'scale_statK2':scale_check(True,2),
     'toy':toy(),'smoothing_origK3':smooth()}
ROOT/'pim_predecoder/results/revision_n100k/e6/e6_sanity.json'.write_text(json.dumps(res,indent=2))
print(json.dumps(res,indent=2)[:4000])
