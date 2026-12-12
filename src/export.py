"""Stage 2: EDA + final model on all data + exports (JSON for dashboard, CSVs)."""
import json, time, numpy as np, pandas as pd
from cf import *
t0 = time.time()
ratings, users, movies, raw_n = load_clean(); d = Data(ratings); nU, nI, uids, mids = d.nU, d.nI, d.uids, d.mids
s1 = json.load(open(f"{OUT}/stage1.json"))
ratings.drop(columns=["u","i"]).to_csv(f"{OUT}/clean_ratings.csv", index=False)

# ---- analysis ----
gm = ratings.rating.mean()
ms = ratings.groupby("movie").rating.agg(n="count", mean="mean"); ms["bayes"] = (ms.n*ms["mean"] + 50*gm)/(ms.n+50)
movies = movies.merge(ms, left_on="movie", right_index=True, how="left"); movies["n"] = movies.n.fillna(0)
G = sorted({g for gl in movies.genre_list for g in gl})
rg = ratings.merge(movies[["movie","genre_list"]], on="movie").explode("genre_list")
gst = rg.groupby("genre_list").rating.agg(n="count", mean="mean").reindex(G)
gmov = movies.explode("genre_list").groupby("genre_list").movie.nunique().reindex(G)
rgu = rg.merge(users[["user","gender","age_group","occupation"]], on="user")
ga = rgu.groupby(["genre_list","age_group"]).rating.agg(["count","mean"]).reset_index()
gg = rgu.groupby(["genre_list","gender"]).size().unstack().fillna(0); gg = (gg.div(gg.sum())*100)
ru = ratings.merge(users[["user","gender","age_group","occupation"]], on="user")
mon = ratings.groupby(ratings.date.dt.to_period("M")).agg(n=("rating","size"), m=("rating","mean"))
mm = movies.assign(dec=(movies.year//10*10))
dec = mm.groupby("dec").agg(movies=("movie","count"), ratings=("n","sum"))
dmean = ratings.merge(movies[["movie","year"]], on="movie").assign(dec=lambda x:(x.year//10*10)).groupby("dec").rating.mean()
ucnt = ratings.groupby("user").size(); ycnt = ratings.groupby("year_rated").agg(n=("rating","size"), m=("rating","mean"))
hour = ratings.groupby(ratings.date.dt.hour).size(); dow = ratings.groupby(ratings.date.dt.dayofweek).agg(n=("rating","size"), m=("rating","mean"))
occ = ru.groupby("occupation").agg(n=("rating","size"), m=("rating","mean")).sort_values("n", ascending=False)
ucb = pd.cut(ucnt, [0,20,50,100,200,500,1000,5000]).value_counts().sort_index()
# genre co-occurrence (top genres)
co = np.zeros((len(G),len(G)), int)
for gl in movies.genre_list:
    for a in gl:
        for b in gl:
            if a != b: co[G.index(a), G.index(b)] += 1

# ---- final models on ALL ratings ----
R = d.mat(ratings); mu, bu, bi = fit_baseline(R)
E, B, Sk, Sfull = fit_itemknn(R, mu, bu, bi, s1["knn"]["k"], s1["knn"]["shrink"]); Pk = pred_itemknn(E, B, Sk, mu, bu, bi)
P, Q = fit_als(R, mu, bu, bi, s1["als"]["k"], s1["als"]["lam"], iters=12); Pa = mu + bu[:,None] + bi[None,:] + P@Q.T
w = s1["w_als"]; hyb = np.clip(w*Pa + (1-w)*Pk, 1, 5)
print("models fit", f"{time.time()-t0:.0f}s")
cnt = np.asarray(R.getnnz(axis=0)); seen = R.tocsr(); MIN = 30
mv = movies.set_index("movie")
def lab(m):
    r = mv.loc[m]; return dict(id=int(m), t=r["name"], y=None if np.isnan(r.year) else int(r.year), g=r.genres.split("|"),
                               r=round(float(r["mean"]),2), n=int(r.n), b=round(float(r.bayes),3))
movie_out = {int(m): lab(m) for m in mids}
ug = rg.groupby(["user","genre_list"]).size().reset_index(name="c").sort_values(["user","c"], ascending=[True,False])
ug3 = ug.groupby("user").head(3).groupby("user").genre_list.apply(list)
ust = ratings.groupby("user").rating.agg(["count","mean"]); up = users.set_index("user")
user_out = {int(u): dict(g=up.loc[u,"gender"], a=up.loc[u,"age_group"], o=up.loc[u,"occupation"], n=int(ust.loc[u,"count"]),
                         m=round(float(ust.loc[u,"mean"]),2), fav=ug3.get(u,[])) for u in uids}
top_by_user = ratings.sort_values(["user","rating","ts"], ascending=[True,False,False]).groupby("user").head(6)
liked = {int(u): [[int(m), int(r)] for m, r in zip(g.movie, g.rating)] for u, g in top_by_user.groupby("user")}
recs = {}
for u in range(nU):
    rank = (P[u]@Q.T + s1["alpha"]*bi); rank[seen.indices[seen.indptr[u]:seen.indptr[u+1]]] = -9; rank[cnt < MIN] = -9
    top = np.argpartition(-rank, 20)[:20]; top = top[np.argsort(-rank[top])]
    recs[int(uids[u])] = dict(rec=[[int(mids[i]), round(float(hyb[u,i]),2)] for i in top], liked=liked[int(uids[u])])
S2 = Sfull.copy(); S2[:, cnt < MIN] = -1; sim = {}
for i in range(nI):
    if cnt[i] < MIN: continue
    t = np.argpartition(-S2[i], 8)[:8]; t = t[np.argsort(-S2[i,t])]
    sim[int(mids[i])] = [[int(mids[j]), round(float(S2[i,j]),3)] for j in t if S2[i,j] > 0]
print("recs built", f"{time.time()-t0:.0f}s")

mk = lambda df: [dict(id=int(r.movie), t=r["name"], n=int(r.n), r=round(float(r["mean"]),2), b=round(float(r.bayes),2), g=r.genres) for _, r in df.iterrows()]
rd = ratings.rating.value_counts().sort_index()
payload = dict(
 kpi=dict(ratings=len(ratings), users=nU, movies=nI, mean=round(float(gm),3), sparsity=round(100*(1-len(ratings)/(nU*nI)),2), raw=raw_n,
          span=[str(ratings.date.min().date()), str(ratings.date.max().date())], median_user=int(ucnt.median()), median_movie=int(ms.n.median())),
 config=s1, rating_dist=[int(rd.get(i,0)) for i in range(1,6)],
 genres=dict(names=G, ratings=[int(x) for x in gst.n], mean=[round(float(x),3) for x in gst["mean"]], movies=[int(x) for x in gmov]),
 gen_age={g:{a:round(float(x),3) for a,x in zip(df.age_group, df["mean"])} for g, df in ga.groupby("genre_list")}, age_order=list(AGE.values()),
 gender_genre={g:dict(F=round(float(gg.loc[g,"F"]),2), M=round(float(gg.loc[g,"M"]),2)) for g in G},
 cooc=co.tolist(),
 monthly=dict(x=[str(p) for p in mon.index], n=[int(v) for v in mon.n], m=[round(float(v),3) for v in mon.m]),
 yearly=dict(x=[int(v) for v in ycnt.index], n=[int(v) for v in ycnt.n], m=[round(float(v),3) for v in ycnt.m]),
 decade=dict(x=[int(v) for v in dec.index], movies=[int(v) for v in dec.movies], ratings=[int(v) for v in dec.ratings], mean=[round(float(dmean.get(v, float("nan"))),3) for v in dec.index]),
 user_activity=dict(x=[str(i) for i in ucb.index], n=[int(v) for v in ucb.values]),
 age=dict(x=list(AGE.values()), n=[int((users.age_group==a).sum()) for a in AGE.values()], m=[round(float(ru[ru.age_group==a].rating.mean()),3) for a in AGE.values()]),
 gender=dict(F=int((users.gender=="F").sum()), M=int((users.gender=="M").sum()), mF=round(float(ru[ru.gender=="F"].rating.mean()),3), mM=round(float(ru[ru.gender=="M"].rating.mean()),3)),
 occupation=dict(x=list(occ.index), n=[int(v) for v in occ.n], m=[round(float(v),3) for v in occ.m]),
 hour=[int(hour.get(h,0)) for h in range(24)], dow=dict(n=[int(v) for v in dow.n], m=[round(float(v),3) for v in dow.m]),
 top_pop=mk(movies.sort_values("n", ascending=False).head(15)), top_rated=mk(movies[movies.n>=200].sort_values("bayes", ascending=False).head(15)),
 models=s1["models"], movies=movie_out, users=user_out, recs=recs, sim=sim)
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if np.isnan(o) else float(o)
    if isinstance(o, np.integer): return int(o)
    return o
json.dump(clean(payload), open(f"{OUT}/dashboard_data.json","w"), separators=(",",":"))
pd.DataFrame(s1["models"]).to_csv(f"{OUT}/model_comparison.csv", index=False)
pd.DataFrame([(u,r,m,movie_out[m]["t"],"|".join(movie_out[m]["g"]),s) for u,v in recs.items() for r,(m,s) in enumerate(v["rec"][:10],1)],
             columns=["user","rank","movie_id","title","genres","predicted_rating"]).to_csv(f"{OUT}/recommendations_top10.csv", index=False)
print("done", f"{time.time()-t0:.0f}s"); 
u=1; print(user_out[u]); print([movie_out[m]["t"] for m,_ in recs[u]["rec"][:8]])

open(f"{BASE}/dashboard/data.js","w").write("window.DATA="+open(f"{OUT}/dashboard_data.json").read()+";")
