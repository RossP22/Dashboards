"""Robustness: correlated rival field (shared per-game logit lean tau, as fitted on the dashboard: 0.402),
herding k in {0.99,1.04,1.09}, per-rival appetite sigma 0.5. Truth state: household held KC Thursday (won)."""
import json, sys, numpy as np
d=json.load(open(sys.argv[1])); picks=[p for p in d['confidence']['picks'] if not p['locked']]
fav=[p['pick'] for p in picks]; pw=np.array([p['win_prob'] for p in picks]); pub=np.array([p['public_pct'] for p in picks])
G=len(picks); R=16; N=100000; lg=lambda x:np.log(x/(1-x))
def run(flips,k,tau,seed,pw=pw):
    rng=np.random.default_rng(seed); out=rng.random((N,G))<pw
    lean=rng.normal(0,tau,(N,1,G)); shift=rng.normal(0,0.5,(N,R,1))
    rfav=rng.random((N,R,G)) < 1/(1+np.exp(-(k*lg(pub)[None,None,:]+lean-shift)))
    best=((rfav==out[:,None,:]).sum(2)+(rng.random((N,R))<0.6249)).max(1)
    mine=np.ones(G,bool)
    for f in flips: mine[fav.index(f)]=False
    return (((mine[None,:]==out).sum(1)+1)>best).mean()
for k in (0.99,1.04,1.09):
  for tau in (0.0,0.402):
    g=[run(['WAS'],k,tau,s)-run([],k,tau,s) for s in (5,6)]
    print(f"k={k} tau={tau}: TEN-flip gain {np.mean(g)*100:+.2f}pp (seeds {[round(x*100,2) for x in g]})")
# SF breakeven sanity: if Purdy out and SF falls to 0.60, does SF stay the EV pick? (yes iff >0.5)
