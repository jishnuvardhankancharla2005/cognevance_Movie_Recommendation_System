"""Core library: data loading/cleaning + collaborative-filtering models (MovieLens 1M)."""
import os, numpy as np, pandas as pd, scipy.sparse as sp

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{BASE}/data/ml-1m"; OUT = f"{BASE}/outputs"; os.makedirs(OUT, exist_ok=True)
AGE = {1: "<18", 18: "18-24", 25: "25-34", 35: "35-44", 45: "45-49", 50: "50-55", 56: "56+"}
OCC = {0: "other", 1: "academic/educator", 2: "artist", 3: "clerical/admin", 4: "college/grad student", 5: "customer service",
       6: "doctor/health care", 7: "executive/managerial", 8: "farmer", 9: "homemaker", 10: "K-12 student", 11: "lawyer",
       12: "programmer", 13: "retired", 14: "sales/marketing", 15: "scientist", 16: "self-employed", 17: "technician/engineer",
       18: "tradesman/craftsman", 19: "unemployed", 20: "writer"}


def load_clean():
    ratings = pd.read_csv(f"{D}/ratings.dat", sep="::", engine="python", names=["user", "movie", "rating", "ts"])
    users = pd.read_csv(f"{D}/users.dat", sep="::", engine="python", names=["user", "gender", "age", "occ", "zip"])
    movies = pd.read_csv(f"{D}/movies.dat", sep="::", engine="python", names=["movie", "title", "genres"], encoding="latin-1")
    raw_n = len(ratings)
    ratings = ratings.dropna().drop_duplicates(["user", "movie"])
    ratings = ratings[ratings.rating.between(1, 5)]
    ratings = ratings[ratings.movie.isin(movies.movie) & ratings.user.isin(users.user)].copy()
    ratings["date"] = pd.to_datetime(ratings.ts, unit="s")
    ratings["year_rated"] = ratings.date.dt.year
    movies["year"] = movies.title.str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
    name = movies.title.str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True)
    # "Godfather, The" -> "The Godfather"; also handles "City of Lost Children, The (Cité des ...)"
    name = name.str.replace(r"^(.*?), (The|A|An)(?= \(|$)", r"\2 \1", regex=True)
    movies["name"] = name
    movies["genre_list"] = movies.genres.str.split("|")
    users["age_group"] = users.age.map(AGE)
    users["occupation"] = users.occ.map(OCC)
    return ratings, users, movies, raw_n


class Data:
    def __init__(self, ratings):
        self.uids = np.sort(ratings.user.unique()); self.mids = np.sort(ratings.movie.unique())
        self.uix = {u: i for i, u in enumerate(self.uids)}; self.mix = {m: i for i, m in enumerate(self.mids)}
        self.nU, self.nI = len(self.uids), len(self.mids)
        ratings["u"] = ratings.user.map(self.uix); ratings["i"] = ratings.movie.map(self.mix)

    def mat(self, df):
        return sp.csr_matrix((df.rating.values.astype(np.float32), (df.u.values, df.i.values)), shape=(self.nU, self.nI))


def triplets(R):
    c = R.tocoo(); return c.row, c.col, c.data.astype(np.float64)


def fit_baseline(R, reg_i=10, reg_u=15, iters=10):
    """Regularised global mean + user bias + item bias (alternating least squares)."""
    nU, nI = R.shape; r, c, v = triplets(R)
    mu = v.mean(); bu = np.zeros(nU); bi = np.zeros(nI)
    for _ in range(iters):
        bi = np.bincount(c, v - mu - bu[r], nI) / (reg_i + np.bincount(c, minlength=nI))
        bu = np.bincount(r, v - mu - bi[c], nU) / (reg_u + np.bincount(r, minlength=nU))
    return mu, bu, bi


def fit_itemknn(R, mu, bu, bi, k=40, shrink=50):
    """Item-based CF: cosine similarity between items on baseline-residuals, shrunk by co-rating support, top-k neighbours."""
    r, c, v = triplets(R); res = (v - mu - bu[r] - bi[c]).astype(np.float32)
    E = sp.csr_matrix((res, (r, c)), shape=R.shape)
    B = sp.csr_matrix((np.ones_like(res), (r, c)), shape=R.shape)
    num = (E.T @ E).toarray(); nrm = np.sqrt(np.diag(num)) + 1e-9
    cnt = (B.T @ B).toarray()
    S = num / np.outer(nrm, nrm) * cnt / (cnt + shrink)
    np.fill_diagonal(S, 0)
    idx = np.argpartition(-S, k, axis=1)[:, :k]
    Sk = np.zeros_like(S); rr = np.arange(S.shape[0])[:, None]; Sk[rr, idx] = S[rr, idx]; Sk[Sk < 0] = 0
    return E, B, Sk.astype(np.float32), S


def pred_itemknn(E, B, Sk, mu, bu, bi):
    num = np.asarray((E @ Sk.T)); den = np.asarray((B @ np.abs(Sk).T))
    return mu + bu[:, None] + bi[None, :] + num / (den + 1e-6) * (den > 1e-6)


def fit_als(R, mu, bu, bi, k=40, lam=12, iters=12, seed=0, verbose=False):
    """ALS latent-factor model fit on baseline residuals."""
    rs = np.random.default_rng(seed); nU, nI = R.shape; r, c, v = triplets(R)
    Rr = sp.csr_matrix((v - mu - bu[r] - bi[c], (r, c)), shape=R.shape); Rc = Rr.tocsc()
    P = rs.normal(0, .1, (nU, k)); Q = rs.normal(0, .1, (nI, k)); I = np.eye(k)
    for it in range(iters):
        for u in range(nU):
            s, e = Rr.indptr[u], Rr.indptr[u + 1]; Qj = Q[Rr.indices[s:e]]
            P[u] = np.linalg.solve(Qj.T @ Qj + lam * I, Qj.T @ Rr.data[s:e])
        for i in range(nI):
            s, e = Rc.indptr[i], Rc.indptr[i + 1]
            if e == s: continue
            Pj = P[Rc.indices[s:e]]; Q[i] = np.linalg.solve(Pj.T @ Pj + lam * I, Pj.T @ Rc.data[s:e])
    return P, Q


def rmse_mae(pred, df):
    p = np.clip(pred[df.u.values, df.i.values], 1, 5); e = p - df.rating.values
    return float(np.sqrt(np.mean(e ** 2))), float(np.mean(np.abs(e)))


def rank_metrics(score, train_R, test_df, K=10, rel=4, min_support=30):
    """Top-K ranking over all unseen movies; a hit = held-out movie rated >= 4."""
    s = score.copy(); tr, tc = train_R.nonzero(); s[tr, tc] = -np.inf
    s[:, np.asarray(train_R.getnnz(axis=0)) < min_support] = -np.inf
    top = np.argpartition(-s, K, axis=1)[:, :K]
    P = []; R_ = []; H = []; N = []; items = set()
    for u, g in test_df[test_df.rating >= rel].groupby("u"):
        t = top[u][np.argsort(-s[u, top[u]])]; items.update(t.tolist())
        rs_ = set(g.i.values); h = [x in rs_ for x in t]
        P.append(sum(h) / K); R_.append(sum(h) / len(rs_)); H.append(any(h))
        N.append(sum(1 / np.log2(j + 2) for j, x in enumerate(h) if x) / sum(1 / np.log2(j + 2) for j in range(min(K, len(rs_)))))
    return dict(precision=float(np.mean(P)), recall=float(np.mean(R_)), hit_rate=float(np.mean(H)), ndcg=float(np.mean(N)),
                coverage=len(items) / score.shape[1])
