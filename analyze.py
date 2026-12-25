"""Bootstrap intervals for results/quantization.json, resampling donor answers as clusters (swaps sharing an answer move together)."""
import json, numpy as np
from pathlib import Path
D = json.load(open(Path(__file__).parent / "results/quantization.json")); rng = np.random.default_rng(0)
for k, h in D["recall"].items(): print("recall", k, f"{np.mean(h):.1%}")
for d in ("qwen2.5-1.5b>granite3.1-2b", "granite3.1-2b>qwen2.5-1.5b"):
    S = {b: D["swaps"][f"{d}@{b}"] for b in (16, 8, 4, 3, 2)}; ans = np.array(S[16]["answers"]); u, inv = np.unique(ans, return_inverse=True)
    W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(5000)])
    m = lambda x: (W @ x) / W.sum(1); ci = lambda z: "[%+.1f,%+.1f]" % tuple(100 * np.percentile(z, [2.5, 97.5]))
    H = {b: {k: np.array(v, float) for k, v in S[b]["hits"].items()} for b in S}; base = H[16]
    print("\n", d, len(ans), "swaps,", len(u), "answers")
    for b in S:
        pk, wi = H[b]["both_refit"], H[b]["within"]
        print(f"{b:>2}-bit PK {pk.mean():.1%} (vs 16: {100*(pk.mean()-base['both_refit'].mean()):+.1f} {ci(m(pk)-m(base['both_refit']))}) within {wi.mean():.1%} "
              f"retention {pk.mean()/max(wi.mean(),1e-9):.0%} {ci(m(pk)/np.maximum(m(wi),1e-9))} random {H[b]['random'].mean():.1%}")
        if b != 16:
            o = H[b]["both_oldmap"]; r = H[b]["recipient_only"]; dn = base[f"donor_only_{b}"]
            print(f"       old map {o.mean():.1%} (minus refit {100*(o.mean()-pk.mean()):+.1f} {ci(m(o)-m(pk))}) | recipient-only {r.mean():.1%} donor-only {dn.mean():.1%} (donor minus recipient {100*(dn.mean()-r.mean()):+.1f} {ci(m(dn)-m(r))})")
