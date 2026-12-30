"""Grid search for the classical baselines on validation seeds 5001-5008: python run_v3_tune_baselines.py (about 5 minutes)"""
import numpy as np,pandas as pd,itertools,time
from multiprocessing import Pool
from run_upgrade_eval import config
from uav_opt.upgrade import fastsim as F
from uav_opt.upgrade.worlds import make_world
from uav_opt.upgrade.controller import mission_weights
import torch;torch.set_num_threads(1)
c=config();T=300
def data(w,s):
    ep=make_world(w,c).generate(K=20,N=52,T=T,seed=s);return ep,mission_weights(ep.theta_k,c)
def grid():
    g=[]
    for rule,al in (('pf',(.5,.7,.85,1,1.25,1.5,2)),('mlwdf',(.7,1,1.5)),('exppf',(.7,1,1.5)),('maxweight',(1,))):
        for a,lim,pr,(eta,th),arr in itertools.product(al,(3,4,5,6,999),(False,True),((0,False),(0,True),(.5,True),(1,True)),(1.,) if rule!='maxweight' else (.5,1.,1.5,2.)):
            g.append(dict(rule=rule,alpha=a,max_rb=lim,per_rb=pr,eta=eta,use_theta=th,arrival=arr))
    return g
def job(a):
    w,s=a;ep,ms=data(w,s);out=[]
    for g in grid():
        r=F.run(ep,ep.theta_k,ep.beta_k,ms,**g);out.append(dict(world=w,seed=s,**g,**{k:v for k,v in r.items() if k not in 'RBXM'}))
    return out
if __name__=='__main__':
    with Pool(2) as p: d=pd.DataFrame(sum(p.map(job,[(w,s) for w in ('rings','random') for s in range(5001,5009)],chunksize=1),[]))
    d['obj']=.5*d.quality+.5*d.weighted_qoe-.08*d.outage
    d.to_csv('results/upgrade_v3/baseline_tuning.csv',index=False)
    keys=['world','rule','alpha','max_rb','per_rb','eta','use_theta','arrival']
    m=d.fillna(-1).groupby(keys)[['obj','quality','weighted_qoe','outage','bler','jain','p5','goodput','aoi']].mean().reset_index()
    pd.set_option('display.width',250);pd.set_option('display.max_columns',30)
    for w in ('rings','random'):
        q=m[m.world==w]
        print(q.sort_values('obj',ascending=False).groupby(['rule','per_rb']).head(2).sort_values(['rule','per_rb']).round(3).to_string())
        x=q[(q.rule=='pf')&(q.alpha==1)&(q.eta==0)&(q.use_theta==False)];print(x.round(2).to_string())
