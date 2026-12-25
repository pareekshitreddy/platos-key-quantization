"""Does Plato's Key survive weight quantization? Same pair, layers, prompts, grading and test swaps as replicate.py.

Quantization is simulated: every nn.Linear weight except lm_head is rounded to b bits by MLX (affine, groups of 64
weights) and stored back in bfloat16. Embeddings, lm_head and activations stay in bfloat16.
Fit entities and test swaps are fixed from the full-precision run, so every level is compared on the same items.
"""
import argparse, gc, json, random, sys, time
from pathlib import Path
import mlx.core as mx, numpy as np
import torch
from common import CACHE, FACTS, ROOT
from transfer import resolve_spec, default_layers, _generate_with_swap, unique_by_prefix
from platos_key.data import render, load_facts, fact_splits, make_splits, grade, entity_key, answers_overlap
from platos_key.extract import encode_prompt, load_model, run_greedy
from platos_key.maps import PlatosKey, drop_outlier_rows

def fake_quant(w, bits, group=64):
    """Quantize-dequantize with MLX's own affine quantizer (the scheme used by MLX models on Macs)."""
    x = mx.array(w.float().cpu().numpy())
    y = np.array(mx.dequantize(*mx.quantize(x, group_size=group, bits=bits), group_size=group, bits=bits))
    return torch.from_numpy(y).to(w.device)

def quantize_model(model, bits):
    n = 0
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and "lm_head" not in name:
            m.weight.data = fake_quant(m.weight.data, bits).to(m.weight.dtype); n += 1
    return n

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--bits", type=int, nargs="+", default=[16, 8, 4, 3, 2])
    ap.add_argument("--out", default=None); ap.add_argument("--smoke", action="store_true"); args = ap.parse_args()
    args.out = args.out or str(CACHE / "smoke.json" if args.smoke else ROOT / "results/quantization.json")  # smoke runs never overwrite results
    dev = torch.device("mps"); t0 = time.time(); BS = 64
    def log(*m): print(f"[{time.time()-t0:5.0f}s]", *m, flush=True)
    names = ("qwen2.5-1.5b", "granite3.1-2b"); dirs = [names, names[::-1]]
    L = {d: default_layers(resolve_spec(d[0]), resolve_spec(d[1])) for d in dirs}
    fp = FACTS; facts = load_facts(fp); sp = fact_splits(fp) or make_splits(facts)
    ok = {n: torch.load(CACHE / f"{n}_full_0.pt", weights_only=True)["ok"] for n in names}
    fit = unique_by_prefix(facts, [r for r in sp["train"] if all(ok[n][r] for n in names)])
    pairs = {}
    for A, B in dirs:  # identical draw to replicate.py
        rng = random.Random(0); pool = [r for r in sp["test"] if ok[B][r]]; pairs[A, B] = []
        for t in [r for r in sp["test"] if ok[A][r] and ok[B][r]]:
            c = [c for c in pool if facts[c].relation == facts[t].relation and entity_key(facts[c].subject) != entity_key(facts[t].subject)
                 and not answers_overlap(facts[c], facts[t])]
            if c: pairs[A, B].append((t, rng.choice(c)))
    if args.smoke: fit = fit[:300]; pairs = {d: p[:32] for d, p in pairs.items()}
    test = sp["test"] if not args.smoke else sorted({t for p in pairs.values() for t, _ in p}); pf = {r: i for i, r in enumerate(fit)}; pt = {r: i for i, r in enumerate(test)}
    def load(n, b):
        m, tok = load_model(resolve_spec(n), device=dev, dtype="bfloat16")
        if b < 16: quantize_model(m, b)
        return m, tok
    def free(): gc.collect(); torch.mps.empty_cache()

    F, T, recall = {}, {}, {}
    for n in names:
        ls = sorted({L[d][0] for d in dirs if d[0] == n} | {L[d][1] for d in dirs if d[1] == n})
        for b in args.bits:
            m, tok = load(n, b)
            def go(rows, k): return run_greedy(m, tok, [encode_prompt(tok, render(facts[r])) for r in rows], batch_size=BS, max_new_tokens=k,
                                               device=dev, record_sites=[("resid", l) for l in ls], record_positions=("subj",))
            a, c = go(fit, 1), go(test, 24)
            for l in ls: F[n, b, l], T[n, b, l] = (x.records[("resid", l, "subj")].float().cpu() for x in (a, c))
            recall[f"{n}@{b}"] = [bool(grade(o, facts[r]).correct) for o, r in zip(c.gen_text, test)]
            cos = {l: round(float(torch.cosine_similarity(F[n, b, l], F[n, args.bits[0], l]).median()), 4) for l in ls}
            log(n, f"{b}-bit: test recall {sum(recall[f'{n}@{b}'])/len(test):.1%}; median cosine to {args.bits[0]}-bit states {cos}")
            del m, tok, a, c; free()

    def fitmap(A, ba, B, bb):
        X, Y = F[A, ba, L[A, B][0]], F[B, bb, L[A, B][1]]
        k, _ = drop_outlier_rows(X, Y, name="q"); k = torch.as_tensor(list(k)); return PlatosKey().fit(X[k], Y[k])
    hi = args.bits[0]; low = [b for b in args.bits if b != hi]; jobs = {}
    for A, B in dirs:
        la, lb = L[A, B]; it = [pt[t] for t, _ in pairs[A, B]]; base = fitmap(A, hi, B, hi)
        g = torch.Generator().manual_seed(0)
        for bb in args.bits:
            J = jobs[A, B, bb] = {"within": T[B, bb, lb][it]}
            refit = fitmap(A, bb, B, bb); J["both_refit"] = refit.transform(T[A, bb, la][it])
            X, Y = F[A, bb, la].double(), F[B, bb, lb].double()
            Q, _ = torch.linalg.qr(torch.randn(max(X.shape[1], Y.shape[1]), min(X.shape[1], Y.shape[1]), dtype=torch.float64, generator=g))
            R = Q if X.shape[1] >= Y.shape[1] else Q.T
            J["random"] = Y.mean(0) + (Y - Y.mean(0)).norm() / (X - X.mean(0)).norm() * ((T[A, bb, la][it].double() - X.mean(0)) @ R)
            if bb != hi:
                J["both_oldmap"] = base.transform(T[A, bb, la][it])
                J["recipient_only"] = fitmap(A, hi, B, bb).transform(T[A, hi, la][it])
            else:
                for b in low: J[f"donor_only_{b}"] = fitmap(A, b, B, hi).transform(T[A, b, la][it])
    log("maps fitted")
    res = {"recall": recall, "swaps": {}}
    for (A, B, bb), J in jobs.items():
        m, tok = load(B, bb); P = pairs[A, B]; H = {}
        for k, st in J.items():
            out = _generate_with_swap(m, tok, [facts[c] for _, c in P], L[A, B][1], st.float(), BS, 24, dev)
            H[k] = [bool(grade(o, facts[t]).correct) for o, (t, _) in zip(out, P)]
        res["swaps"][f"{A}>{B}@{bb}"] = {"targets": [t for t, _ in P], "answers": [facts[t].object for t, _ in P], "hits": H}
        log(f"{A}>{B} recipient {bb}-bit", {k: f"{sum(h)/len(h):.1%}" for k, h in H.items()})
        json.dump(res, open(args.out, "w")); del m, tok; free()
