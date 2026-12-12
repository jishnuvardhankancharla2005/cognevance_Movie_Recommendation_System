"""Tune the serving score: personalised part (latent/knn residual) + alpha * item bias. Metrics on validation split."""
import json, numpy as np
from cf import *
ratings, users, movies, _ = load_clean(); d = Data(ratings); s1 = json.load(open(f"{OUT}/stage1.json"))
sh = ratings.sample(frac=1, random_state=42).reset_index(drop=True); n=len(sh)
tr, va = sh.iloc[:int(.8*n)], sh.iloc[int(.8*n):int(.9*n)]
R = d.mat(tr); mu,bu,bi = fit_baseline(R)
P,Q = fit_als(R,mu,bu,bi,s1["als"]["k"],s1["als"]["lam"],iters=10); pers_als = P@Q.T
E,B,Sk,_ = fit_itemknn(R,mu,bu,bi,s1["knn"]["k"],s1["knn"]["shrink"]); pers_knn = pred_itemknn(E,B,Sk,mu,bu,bi)-mu-bu[:,None]-bi[None,:]
# genre-affinity of recs: share of top-10 recs sharing >=1 of the user's top-3 genres (from train)
mg = movies.set_index("movie").genre_list; gl = [mg[m] for m in d.mids]
trg = tr.assign(g=tr.movie.map(mg)).explode("g").groupby(["user","g"]).size().reset_index(name="c").sort_values(["user","c"],ascending=[True,False]).groupby("user").head(3)
fav = trg.groupby("user").g.apply(set).to_dict()
def gmatch(score, K=10):
    s = score.copy(); a,b = R.nonzero(); s[a,b] = -np.inf; s[:, np.asarray(R.getnnz(axis=0))<30] = -np.inf
    top = np.argpartition(-s,K,axis=1)[:,:K]; m=[]
    for u in range(0,d.nU,5):
        f = fav.get(d.uids[u],set()); m.append(np.mean([len(f & set(gl[i]))>0 for i in top[u]]))
    return float(np.mean(m))
out=[]
for name,pers in (("ALS",pers_als),("kNN",pers_knn),("blend",.5*pers_als+.5*pers_knn)):
    for a in (0,.25,.5,1.0,1.5):
        sc = pers + a*bi[None,:]
        r = rank_metrics(sc,R,va); r["genre_match"]=gmatch(sc); r.update(model=name,alpha=a); out.append(r)
        print(f"{name:6s} a={a:<4} hit={r['hit_rate']:.3f} ndcg={r['ndcg']:.3f} prec={r['precision']:.3f} cov={r['coverage']:.3f} genre_match={r['genre_match']:.3f}")
json.dump(out,open(f"{OUT}/rank_tuning.json","w"),indent=1)
