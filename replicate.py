"""Both-direction Plato's Key replication for one pair, sized for 16 GB Apple Silicon.

Same prompts, splits, grading, layers and map as transfer.py. Adds two negative controls
and extracts each model's states once. One model is in memory at a time.
"""
import argparse, csv, gc, json, random, sys, time
from pathlib import Path
import torch
from common import CACHE, FACTS, ROOT, UPSTREAM
from transfer import resolve_spec, default_layers, _generate_with_swap
from platos_key.data import render, load_facts, fact_splits, make_splits, grade, entity_key, answers_overlap
from platos_key.extract import encode_prompt, load_model, run_greedy, pick_device
from platos_key.maps import PlatosKey, drop_outlier_rows
from transfer import unique_by_prefix

ap = argparse.ArgumentParser()
ap.add_argument("--a", default="qwen2.5-1.5b"); ap.add_argument("--b", default="granite3.1-2b")
ap.add_argument("--limit", type=int, default=None); ap.add_argument("--batch-size", type=int, default=64)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default=None)
ap.add_argument("--extract-only", action="store_true"); args = ap.parse_args()
args.out = args.out or str(CACHE / "limited.json" if args.limit else ROOT / "results/replication.json")
dev = pick_device("auto"); t0 = time.time()
def log(*m): print(f"[{time.time()-t0:6.0f}s]", *m, flush=True)

facts = load_facts(FACTS)
splits = fact_splits(FACTS) or make_splits(facts)
if args.limit:
    keep = set(random.Random(args.seed).sample(range(len(facts)), args.limit))
    splits = {k: [i for i in v if i in keep] for k, v in splits.items()}
rows = splits["train"] + splits["test"]; pos = {r: p for p, r in enumerate(rows)}
sub = [facts[r] for r in rows]
dirs = [(args.a, args.b), (args.b, args.a)]
L = {d: default_layers(resolve_spec(d[0]), resolve_spec(d[1])) for d in dirs}
Z, ok = {}, {}

def free():
    gc.collect(); torch.mps.empty_cache()

def cpath(name): return CACHE / f"{name}_{args.limit or 'full'}_{args.seed}.pt"

def extract(name, model, tok):
    layers = sorted({L[d][0] for d in dirs if d[0] == name} | {L[d][1] for d in dirs if d[1] == name})
    res = run_greedy(model, tok, [encode_prompt(tok, render(f)) for f in sub], batch_size=args.batch_size,
                     max_new_tokens=24, device=dev, record_sites=[("resid", l) for l in layers], record_positions=("subj",))
    for l in layers: Z[name, l] = res.records[("resid", l, "subj")].float().cpu()
    ok[name] = {r: grade(t, facts[r]).correct for r, t in zip(rows, res.gen_text)}
    torch.save({"Z": {l: Z[name, l] for l in layers}, "ok": ok[name]}, cpath(name))
    log(name, f"extracted layers {layers}; recall {sum(ok[name].values())/len(rows):.1%} of {len(rows)}")

def rand_rot(dB, dA, g):
    Q, _ = torch.linalg.qr(torch.randn(max(dB, dA), min(dB, dA), dtype=torch.float64, generator=g))
    return Q if dB >= dA else Q.T

published = {(r["donor"], r["recipient"]): r for r in csv.DictReader(open(UPSTREAM / "results/transfer_12x12.csv"))}
results = []
def prepare(A, B):
    la, lb = L[A, B]; ZA, ZB = Z[A, la], Z[B, lb]
    both = unique_by_prefix(facts, [r for r in splits["train"] if ok[A][r] and ok[B][r]])
    XA, XB = ZA[[pos[r] for r in both]], ZB[[pos[r] for r in both]]
    k, _ = drop_outlier_rows(XA, XB, name="mac"); k = torch.as_tensor(list(k)); XA, XB = XA[k], XB[k]
    g = torch.Generator().manual_seed(args.seed)
    pk = PlatosKey().fit(XA, XB); shuf = PlatosKey().fit(XA, XB[torch.randperm(len(XB), generator=g)])
    muA, muB = XA.double().mean(0), XB.double().mean(0)
    s = (XB.double() - muB).norm() / (XA.double() - muA).norm(); RR = rand_rot(XB.shape[1], XA.shape[1], g)
    rng = random.Random(args.seed); pairs = []
    pool = [r for r in splits["test"] if ok[B][r]]
    for t in [r for r in splits["test"] if ok[A][r] and ok[B][r]]:
        c = [c for c in pool if facts[c].relation == facts[t].relation and entity_key(facts[c].subject) != entity_key(facts[t].subject)
             and not answers_overlap(facts[c], facts[t])]
        if c: pairs.append((t, rng.choice(c)))
    TA, TB = ZA[[pos[t] for t, _ in pairs]], ZB[[pos[t] for t, _ in pairs]]
    states = {"no_swap": None, "within_model": TB, "platos_key": pk.transform(TA), "shuffled_pairs": shuf.transform(TA),
              "random_rotation": muB + s * ((TA.double() - muA) @ RR.T)}
    return la, lb, XA, pairs, states

def evaluate(A, B, prep, model, tok):
    la, lb, XA, pairs, states = prep
    acc, hits = {}, {}
    for n, st in states.items():
        out = _generate_with_swap(model, tok, [facts[c] for _, c in pairs], lb, None if st is None else st.float(), args.batch_size, 24, dev)
        hits[n] = [bool(grade(o, facts[t]).correct) for o, (t, _) in zip(out, pairs)]
        acc[n] = sum(hits[n]) / len(pairs)
    p = published.get((A, B), {})
    r = dict(donor=A, recipient=B, layers=[la, lb], n_fit=len(XA), n_eval=len(pairs), acc=acc,
             retention=acc["platos_key"] / max(acc["within_model"], 1e-9),
             paper={q: p.get(q) for q in ("n_fit", "n_eval", "transfer_acc", "within_model_acc", "retention")}, hits=hits)
    results.append(r); log(json.dumps({q: v for q, v in r.items() if q != "hits"}))
    json.dump(results, open(args.out, "w"))

for name in (args.a, args.b):
    if cpath(name).exists():
        c = torch.load(cpath(name), weights_only=True); ok[name] = c["ok"]; Z.update({(name, l): v for l, v in c["Z"].items()})
    else:
        model, tok = load_model(resolve_spec(name), device=dev, dtype="bfloat16"); extract(name, model, tok); del model, tok; free()
if args.extract_only: sys.exit()
# Fit every map on CPU before a model occupies memory; svd_checked validates each fit.
preps = {d: prepare(*d) for d in dirs}; log('maps fitted')
for name, d in [(args.b, dirs[0]), (args.a, dirs[1])]:
    model, tok = load_model(resolve_spec(name), device=dev, dtype="bfloat16")
    evaluate(*d, preps[d], model, tok)
    del model, tok; free()
log("done")
