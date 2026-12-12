"""Stage 1: split 80/10/10, tune on validation, report on untouched test set."""
import json, time, numpy as np
from cf import *
t0 = time.time()
ratings, users, movies, raw_n = load_clean(); d = Data(ratings)
print(f"cleaned {raw_n} -> {len(ratings)} ratings; {d.nU} users; {d.nI} movies")
sh = ratings.sample(frac=1, random_state=42).reset_index(drop=True); n = len(sh)
tr, va, te = sh.iloc[:int(.8*n)], sh.iloc[int(.8*n):int(.9*n)], sh.iloc[int(.9*n):]
Rtr = d.mat(tr); mu, bu, bi = fit_baseline(Rtr); base = mu + bu[:, None] + bi[None, :]
print("baseline val", rmse_mae(base, va))
best = None
for k, sh_ in ((80, 50), (150, 50), (150, 100), (300, 100)):
    E, B, Sk, _ = fit_itemknn(Rtr, mu, bu, bi, k, sh_); r = rmse_mae(pred_itemknn(E, B, Sk, mu, bu, bi), va)[0]
    print(" knn", k, sh_, round(r, 4), f"{time.time()-t0:.0f}s")
    if best is None or r < best[0]: best = (r, k, sh_)
E, B, Sk, _ = fit_itemknn(Rtr, mu, bu, bi, best[1], best[2]); Pk = pred_itemknn(E, B, Sk, mu, bu, bi)
bestA = None
for k, lam in ((60, 20), (100, 25), (100, 35)):
    P, Q = fit_als(Rtr, mu, bu, bi, k, lam, iters=10); r = rmse_mae(base + P @ Q.T, va)[0]
    print(" als", k, lam, round(r, 4), f"{time.time()-t0:.0f}s")
    if bestA is None or r < bestA[0]: bestA = (r, k, lam, P, Q)
_, kA, lamA, P, Q = bestA; Pa = base + P @ Q.T
w = float(min(np.arange(0, 1.01, .1), key=lambda w: rmse_mae(w*Pa+(1-w)*Pk, va)[0])); Ph = w*Pa+(1-w)*Pk
print("hybrid w_als", w)
ALPHA = 0.25  # item-bias weight in the serving ranker, tuned in rank_tune.py (validation split)
Pser = P @ Q.T + ALPHA * bi[None, :]
models = []
cand = {"Global mean": np.full((d.nU, d.nI), mu), "Baseline (user+item bias)": base, "Item-based CF (kNN)": Pk,
        "Matrix Factorisation (ALS)": Pa, "Hybrid (kNN + ALS)": Ph}
for name, pm in cand.items():
    a, b = rmse_mae(pm, te); rk = rank_metrics(pm, Rtr, te); models.append(dict(name=name, rmse=a, mae=b, **rk)); print(name, round(a,4), round(b,4), {k: round(v,3) for k,v in rk.items()})
a, b = rmse_mae(Ph, te); models.append(dict(name="Final recommender (ALS-ranked, hybrid-scored)", rmse=a, mae=b, **rank_metrics(Pser, Rtr, te)))
pop = np.tile(np.asarray(Rtr.getnnz(axis=0), dtype=np.float32), (d.nU, 1))
models.append(dict(name="Popularity (non-personalised)", rmse=None, mae=None, **rank_metrics(pop, Rtr, te)))
json.dump(dict(models=models, knn=dict(k=best[1], shrink=best[2], val_rmse=best[0]), als=dict(k=kA, lam=lamA, val_rmse=bestA[0]), w_als=w, alpha=ALPHA,
               split=dict(train=len(tr), val=len(va), test=len(te))), open(f"{OUT}/stage1.json", "w"), indent=1)
print("done", f"{time.time()-t0:.0f}s")
