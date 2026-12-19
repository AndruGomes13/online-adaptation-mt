import numpy as np, torch, sys
sys.path.insert(0, '.')
from train_detector import Det, W, KEEP
ck = torch.load('detector.pt', weights_only=False)
d = np.load('rec_ffn_swap_s1.npz')
obs = d['obs'][:, :, KEEP].astype(np.float32); mu = d['mu'].astype(np.float32); alive = d['alive']; eps = d['eps'].astype(np.float32)
m = Det(len(KEEP), np.zeros(len(KEEP), np.float32), np.ones(len(KEEP), np.float32)); m.load_state_dict(ck['state']); m.eval()
T, R, F = obs.shape
# detector prob for every (t, r) with t >= W-1
P = np.full((T, R), np.nan, np.float32)
with torch.no_grad():
    for t0 in range(W - 1, T, 200):
        ts = np.arange(t0, min(t0 + 200, T))
        x = np.stack([obs[ts - W + 1 + k] for k in range(W)], 2)  # (len, R, W, F)
        P[ts] = m(torch.from_numpy(x.reshape(-1, W, F))).numpy().reshape(len(ts), R)
low = mu < 0.5
res = {"e1": [], "e0": []}
for r in range(R):
    ent = np.nonzero(low[:, r] & alive[:, r])[0]
    if len(ent) == 0: continue
    t_in = ent[0]
    det = np.nonzero((P[t_in:, r] > 0.5) & low[t_in:, r])[0]
    dead = np.nonzero(~alive[t_in:, r])[0]
    key = "e1" if eps[t_in, r] > 0.5 else "e0"
    res[key].append((det[0] * 0.02 if len(det) else np.inf, dead[0] * 0.02 if len(dead) else np.inf))
for k, v in res.items():
    v = np.array(v)
    if not len(v): continue
    fell = np.isfinite(v[:, 1])
    print(f"entering slippery at eps {'1' if k=='e1' else '0'}: robots {len(v)}, detected {np.isfinite(v[:,0]).mean():.2f}, median delay {np.median(v[np.isfinite(v[:,0]),0]):.2f} s")
    if fell.any():
        print(f"   of those that fell ({fell.sum()}): detected before the fall {(v[fell,0] < v[fell,1]).mean():.2f}; median time to fall {np.median(v[fell,1]):.2f} s, median detection {np.median(v[fell,0]):.2f} s")
# false alarms off low friction, per segment
seg = d['seg']
for s in np.unique(seg):
    sel = (seg == s) & alive & ~np.isnan(P) & ~low
    if sel.sum(): print(f"segment {s}: false-alarm share {(P[sel] > 0.5).mean():.3f}")
