"""Chọn trọng số bằng LORO và đánh giá trên tập truy vấn giữ riêng."""
import os, sys, json, time, itertools, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import features as F
from db import group_normalize, save_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K = 5
GROUPS = ["A", "B", "C", "D"]


def load_all():
    m = pd.read_csv(os.path.join(ROOT, "data", "metadata.csv"))
    d = np.load(os.path.join(ROOT, "data", "features.npz"), allow_pickle=True)
    names = list(d["names"]); groups = F.group_of(names)
    db = (m.split == "db").values
    mu, sd = d["X"][db].mean(0), d["X"][db].std(0) + 1e-12
    Z = (d["X"] - mu) / sd
    return m, names, groups, Z, db


# Độ tương đồng giữa truy vấn và mẫu
def sim_group_cos(Zq, Zd, groups, w):
    """S = Σ w_g cos(q_g, x_g) / Σ w_g"""
    Vq, Vd = group_normalize(Zq, groups), group_normalize(Zd, groups)
    S = np.zeros((len(Zq), len(Zd))); tw = 0
    for g, wg in zip(GROUPS, w):
        if wg == 0: continue
        idx = groups == g
        S += wg * Vq[:, idx] @ Vd[:, idx].T; tw += wg
    return S / tw


def sim_cos(Aq, Ad):
    Aq = Aq / (np.linalg.norm(Aq, axis=1, keepdims=True) + 1e-12)
    Ad = Ad / (np.linalg.norm(Ad, axis=1, keepdims=True) + 1e-12)
    return Aq @ Ad.T


def sim_lp(Aq, Ad, p):
    D = (np.abs(Aq[:, None, :] - Ad[None, :, :]) ** p).sum(-1) ** (1 / p)
    return 1 / (1 + D)


# Chỉ số đánh giá
def rank_metrics(S, q_meta, d_meta, exclude_same_group=True, k=K, knn=True):
    """Tính chỉ số xếp hạng và trả danh sách top-k."""
    qt, qs, qg = [q_meta[c].to_numpy(dtype=object) for c in ("engine_type", "state", "group_id")]
    dt, ds, dg = [d_meta[c].to_numpy(dtype=object) for c in ("engine_type", "state", "group_id")]
    S = S.copy()
    if exclude_same_group:
        S[qg[:, None] == dg[None, :]] = -np.inf
    top = np.argsort(-S, axis=1)[:, :k]
    res = dict(P5=[], P5_type=[], P5_state=[], AP5=[], nDCG5=[], R5=[], knn_type=[], knn_state=[], top1=[])
    disc = 1 / np.log2(np.arange(2, k + 2))
    for i in range(len(S)):
        valid = np.isfinite(S[i])
        rel_t = (dt == qt[i]) & valid; rel_s = (ds == qs[i]) & valid
        strict = rel_t & rel_s
        R = strict.sum()
        r = strict[top[i]].astype(float)
        res["P5"].append(r.mean()); res["P5_type"].append(rel_t[top[i]].mean())
        res["P5_state"].append(rel_s[top[i]].mean())
        res["R5"].append(r.sum() / R if R else np.nan)
        prec_k = np.cumsum(r) / np.arange(1, k + 1)
        res["AP5"].append((prec_k * r).sum() / min(k, R) if R else np.nan)
        graded = rel_t.astype(int) + rel_s.astype(int)
        gain = (2 ** graded[top[i]] - 1) @ disc
        ideal = (2 ** np.sort(graded)[::-1][:k] - 1) @ disc
        res["nDCG5"].append(gain / ideal if ideal > 0 else np.nan)
        if not knn:
            res["knn_type"].append(np.nan); res["knn_state"].append(np.nan); res["top1"].append(S[i, top[i][0]]); continue
        wts = np.maximum(S[i, top[i]], 0) + 1e-9
        vt = pd.Series(wts, index=dt[top[i]]).groupby(level=0).sum().idxmax()
        vs = pd.Series(wts, index=ds[top[i]]).groupby(level=0).sum().idxmax()
        res["knn_type"].append(vt == qt[i]); res["knn_state"].append(vs == qs[i])
        res["top1"].append(S[i, top[i][0]])
    out = {k_: float(np.nanmean(v)) for k_, v in res.items() if k_ != "top1"}
    return out, top, np.array(res["top1"]), res


def evaluate_config(simfun, m, db, qmask):
    dm = m[db].reset_index(drop=True)
    S_loro = simfun(db, db)
    r_loro, *_ = rank_metrics(S_loro, dm, dm, True)
    qm = m[qmask].reset_index(drop=True)
    S_q = simfun(qmask, db)
    r_q, *_ = rank_metrics(S_q, qm, dm, False)
    return r_loro, r_q


def main():
    m, names, groups, Z, db = load_all()
    known_q = ((m.split == "query") & (m.engine_type != "xuong_may")).values
    boat_q = ((m.split == "query") & (m.engine_type == "xuong_may")).values
    dm = m[db].reset_index(drop=True)
    results = {}

    def gc(w):
        return lambda a, b: sim_group_cos(Z[a], Z[b], groups, w)

    # Chọn trọng số theo nDCG@5 trên LORO
    grid = [0, 0.5, 1, 2, 3]
    best, scores = None, []
    Vdb = group_normalize(Z[db], groups)
    Sg = {g: Vdb[:, groups == g] @ Vdb[:, groups == g].T for g in GROUPS}
    for w in itertools.product(grid, repeat=4):
        if sum(w) == 0: continue
        S = sum(wg * Sg[g] for g, wg in zip(GROUPS, w)) / sum(w)
        r, *_ = rank_metrics(S, dm, dm, True, knn=False)
        scores.append((w, r["nDCG5"], r["AP5"]))
        if best is None or r["nDCG5"] > best[1]: best = (w, r["nDCG5"])
    W = list(best[0])
    print("Trọng số tối ưu (A,B,C,D):", W, "nDCG5 LORO=", round(best[1], 4))
    scores.sort(key=lambda x: -x[1])
    results["weight_search_top10"] = [dict(w=list(s[0]), nDCG5=s[1], AP5=s[2]) for s in scores[:10]]

    # So sánh cấu hình
    cfg = {}
    for g in GROUPS:
        idx = groups == g
        cfg[f"Chỉ nhóm {g} ({F.GROUPS[g]})"] = (lambda idx: lambda a, b: sim_cos(Z[a][:, idx], Z[b][:, idx]))(idx)
    cfg["A+B+C+D nối thẳng – L1"] = lambda a, b: sim_lp(Z[a], Z[b], 1)
    cfg["A+B+C+D nối thẳng – L2"] = lambda a, b: sim_lp(Z[a], Z[b], 2)
    cfg["A+B+C+D nối thẳng – cosine"] = lambda a, b: sim_cos(Z[a], Z[b])
    cfg["Cosine theo nhóm, trọng số bằng nhau"] = gc([1, 1, 1, 1])
    for i, g in enumerate(GROUPS):
        w = [1, 1, 1, 1]; w[i] = 0
        cfg[f"Bỏ nhóm {g} (ablation)"] = gc(w)
    cfg[f"Cosine theo nhóm, trọng số tối ưu {tuple(W)}"] = gc(W)
    table = []
    for name, fn in cfg.items():
        r_loro, r_q = evaluate_config(fn, m, db, known_q)
        table.append(dict(config=name, **{f"loro_{k}": v for k, v in r_loro.items()},
                          **{f"q_{k}": v for k, v in r_q.items()}))
        print(f"{name:55s} LORO P5={r_loro['P5']:.3f} mAP5={r_loro['AP5']:.3f} nDCG={r_loro['nDCG5']:.3f} | "
              f"Q P5={r_q['P5']:.3f} mAP5={r_q['AP5']:.3f} nDCG={r_q['nDCG5']:.3f} type={r_q['knn_type']:.3f} state={r_q['knn_state']:.3f}")
    # Thử chiếu đặc trưng thủ công bằng LDA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.model_selection import GroupKFold
    yl = (dm.engine_type + "|" + dm.state).to_numpy(object); gl = dm.group_id.to_numpy(object); Zdb = Z[db]
    acc = []
    for tr, te in GroupKFold(5).split(Zdb, yl, gl):  # Tách theo bản ghi gốc
        A = LDA(solver="eigen", shrinkage="auto").fit(Zdb[tr], yl[tr]).transform(Zdb)
        rr, *_ = rank_metrics(sim_cos(A[te], A), dm.iloc[te].reset_index(drop=True), dm, True)
        acc.append(rr)
    r_loro = {k_: float(np.mean([a[k_] for a in acc])) for k_ in acc[0]}
    lda = LDA(solver="eigen", shrinkage="auto").fit(Zdb, yl)
    r_q, *_ = rank_metrics(sim_cos(lda.transform(Z[known_q]), lda.transform(Zdb)), m[known_q].reset_index(drop=True), dm, False)
    name = "Thủ công + chiếu LDA (19 chiều) – cosine"
    table.append(dict(config=name, **{f"loro_{k}": v for k, v in r_loro.items()}, **{f"q_{k}": v for k, v in r_q.items()}))
    print(f"{name:55s} LORO P5={r_loro['P5']:.3f} nDCG={r_loro['nDCG5']:.3f} | Q P5={r_q['P5']:.3f} nDCG={r_q['nDCG5']:.3f}")
    # Mốc ngẫu nhiên
    dt_, ds_ = dm.engine_type.to_numpy(object), dm.state.to_numpy(object)
    results["random_baseline"] = dict(P5=float(np.mean([((dt_ == dt_[i]) & (ds_ == ds_[i])).mean() for i in range(len(dm))])),
                                      P5_type=float(np.mean([(dt_ == dt_[i]).mean() for i in range(len(dm))])),
                                      P5_state=float(np.mean([(ds_ == ds_[i]).mean() for i in range(len(dm))])))
    results["configs"] = table

    # Kết quả theo lớp và ma trận nhầm lẫn
    S_loro = sim_group_cos(Z[db], Z[db], groups, W)
    r, top, top1_db, per = rank_metrics(S_loro, dm, dm, True)
    dm2 = dm.assign(P5=per["P5"], P5_type=per["P5_type"], P5_state=per["P5_state"], nDCG5=per["nDCG5"])
    results["per_type"] = dm2.groupby("engine_type")[["P5", "P5_type", "P5_state", "nDCG5"]].mean().round(3).reset_index().to_dict("records")
    results["per_state"] = dm2.groupby("state")[["P5", "P5_type", "P5_state", "nDCG5"]].mean().round(3).reset_index().to_dict("records")
    S_q = sim_group_cos(Z[known_q], Z[db], groups, W)
    qm = m[known_q].reset_index(drop=True)
    rq, topq, top1_q, perq = rank_metrics(S_q, qm, dm, False)
    def vote(top_idx, S_row, col):
        w = np.maximum(S_row[top_idx], 0) + 1e-9
        return pd.Series(w, index=dm[col].to_numpy(dtype=object)[top_idx]).groupby(level=0).sum().idxmax()
    pred_t = [vote(topq[i], S_q[i], "engine_type") for i in range(len(qm))]
    pred_s = [vote(topq[i], S_q[i], "state") for i in range(len(qm))]
    results["confusion_type_query"] = pd.crosstab(qm.engine_type, pd.Series(pred_t, name="pred")).to_dict()
    results["confusion_state_query"] = pd.crosstab(qm.state, pd.Series(pred_s, name="pred")).to_dict()
    pred_t_db = [vote(top[i], S_loro[i], "engine_type") for i in range(len(dm))]
    pred_s_db = [vote(top[i], S_loro[i], "state") for i in range(len(dm))]
    results["confusion_type_loro"] = pd.crosstab(dm.engine_type, pd.Series(pred_t_db, name="pred")).to_dict()
    results["confusion_state_loro"] = pd.crosstab(dm.state, pd.Series(pred_s_db, name="pred")).to_dict()

    # Ngưỡng cảnh báo và truy vấn xuồng máy
    thr = float(np.percentile(top1_db, 5))
    S_b = sim_group_cos(Z[boat_q], Z[db], groups, W)
    bm = m[boat_q].reset_index(drop=True)
    rb, topb, top1_b, perb = rank_metrics(S_b, bm, dm, False)
    results["novelty"] = dict(threshold_p5=thr, top1_db_mean=float(top1_db.mean()),
                              top1_known_query_mean=float(top1_q.mean()), top1_boat_mean=float(top1_b.mean()),
                              flag_rate_known=float((top1_q < thr).mean()), flag_rate_boat=float((top1_b < thr).mean()),
                              boat_P5_state=rb["P5_state"], boat_knn_state=rb["knn_state"],
                              boat_top_types=pd.Series(dm.engine_type.to_numpy(dtype=object)[topb.ravel()]).value_counts().to_dict())
    print("Novelty:", results["novelty"])

    # Thử nhiễu, cắt ngắn và giảm âm lượng
    rng = np.random.default_rng(0)
    rob = []
    qpaths = m.path[known_q].values
    clean = [F.load(os.path.join(ROOT, "data", p)) for p in qpaths]
    d = np.load(os.path.join(ROOT, "data", "features.npz"), allow_pickle=True)
    mu, sd = d["X"][db].mean(0), d["X"][db].std(0) + 1e-12
    def run(ys, label):
        Xq = np.vstack([F.extract(y / (np.abs(y).max() + 1e-9) * 0.89)[1] for y in ys])
        Sq = sim_group_cos((Xq - mu) / sd, Z[db], groups, W)
        rr, *_ = rank_metrics(Sq, qm, dm, False)
        rob.append(dict(condition=label, **rr)); print("robust", label, round(rr["P5"], 3), round(rr["nDCG5"], 3))
    run(clean, "Gốc (không nhiễu)")
    for snr in [20, 10, 5]:
        noisy = [y + rng.normal(0, np.sqrt(np.mean(y ** 2) / 10 ** (snr / 10)), len(y)) for y in clean]
        run(noisy, f"Nhiễu trắng SNR {snr} dB")
    half = F.SR * 3 // 2  # File ngắn hơn 3 s thì giữ nguyên, không để chỉ số âm cắt nhầm về cuối file
    run([y[max(0, len(y) // 2 - half): len(y) // 2 + half] for y in clean], "Cắt còn 3 s giữa")
    run([y * 0.05 for y in clean], "Giảm âm lượng 26 dB")
    results["robustness"] = rob

    results["weights"] = W
    results["counts"] = dict(db=int(db.sum()), known_q=int(known_q.sum()), boat_q=int(boat_q.sum()))
    json.dump(results, open(os.path.join(ROOT, "data", "eval_results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    save_config(weights=W, novelty_threshold=thr)


if __name__ == "__main__":
    main()
