"""Independent re-check of the week-13 game-winner pool (17 entries, strict unique-top).
Inputs copied from the dashboard digest (2026-12-05T02:47Z). Outcomes independent at market prob.
Rivals pick each open game at the public share (herding k=1.04 on logit), optional per-rival
underdog appetite (logit shift ~N(0,sigma)). Thursday: KC won (verified); rivals took KC at 62.5%."""
import json, sys, numpy as np
d = json.load(open(sys.argv[1]))
picks = [p for p in d['confidence']['picks'] if not p['locked']]
fav = [p['pick'] for p in picks]; dog=[p['opponent'] for p in picks]
pw = np.array([p['win_prob'] for p in picks]); pub = np.array([p['public_pct'] for p in picks])
G=len(picks); R=16; N=int(sys.argv[2]) if len(sys.argv)>2 else 200000
K=1.04
def logit(x): return np.log(x/(1-x))
def run(you_thu_correct, flips, sigma=0.5, seed=1, rival_thu_rate=0.6249):
    rng=np.random.default_rng(seed)
    out = rng.random((N,G)) < pw            # True = favourite wins
    shift = rng.normal(0,sigma,(N,R,1))
    pr = 1/(1+np.exp(-(K*logit(pub)[None,None,:] - shift)))  # P(rival takes fav)
    rfav = rng.random((N,R,G)) < pr
    rcorrect = (rfav == out[:,None,:]).sum(2) + (rng.random((N,R)) < rival_thu_rate)
    mine = np.ones(G,bool)
    for f in flips: mine[fav.index(f)] = False
    you = (mine[None,:]==out).sum(1) + (1 if you_thu_correct else 0)
    best = rcorrect.max(1)
    win = you > best
    return win.mean(), you.mean()
sheets = {'chalk':[], 'TEN':['WAS'], 'PIT':['HOU'], 'JAX':['CHI'], 'ARI':['PHI'], 'PIT+JAX':['HOU','CHI'], 'NO+TEN':['GB','WAS'], 'TEN+PIT':['WAS','HOU']}
for state in (False, True):
    print('Thursday held KC counted as', 'WON (truth)' if state else 'LOST (engine position)')
    for sig in (0.0,0.5):
        base=None
        for name,fl in sheets.items():
            ws=[run(state,fl,sig,seed=s)[0] for s in (1,2,3)]
            w=np.mean(ws); e=run(state,fl,sig,seed=9)[1]
            if base is None: base=w
            print(f"  sigma={sig} {name:8} P(unique 1st)={w*100:5.2f}%  gain={(w-base)*100:+5.2f}pp  E[correct]={e:5.2f}")
