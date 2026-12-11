"""Pha online: tìm 5 tiếng động cơ tương đồng nhất qua PostgreSQL + pgvector.

Lấy tối đa 50 ứng viên bằng chỉ mục HNSW rồi xếp hạng tinh để trả top 5."""
import os, sys, json, time, numpy as np, psycopg
sys.path.insert(0, os.path.dirname(__file__))
import features as F
from db import connect, vlit, group_normalize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GROUPS = ["A", "B", "C", "D"]


def _cfg():
    return json.load(open(os.path.join(ROOT, "data", "search_config.json"), encoding="utf-8"))


# Truy vấn con chỉ đọc bảng features, đúng dạng "ORDER BY vec <#> q LIMIT K" mà chỉ mục HNSW phục vụ được;
# siêu dữ liệu được JOIN sau, trên K dòng. Với kho nhỏ, bộ tối ưu tự chọn quét tuần tự vì rẻ hơn.
SQL_CANDIDATES = (
    "SELECT f.file_id, a.path, r.type_code, a.state_code, r.title, r.author, r.license, f.vec::real[], -f.d AS s_db "
    "FROM (SELECT file_id, vec, vec <#> %s::vector AS d FROM features ORDER BY vec <#> %s::vector LIMIT %s) f "
    "JOIN audio_files a USING(file_id) JOIN recordings r USING(recording_id) ORDER BY f.d")


class EngineSearch:
    backend = "PostgreSQL + pgvector"

    def __init__(self, ef_search=100):  # ef_search ≥ số ứng viên K = 50, dư thêm để tăng recall
        cfg = _cfg()                                    # tham số do pha offline ghi ra
        self.w = np.array(cfg["weights"], dtype=float)  # trọng số tối ưu W
        self.thr = cfg["novelty_threshold"]             # ngưỡng cảnh báo loại mới τ
        self.names = cfg["feature_names"]               # tên 95 chiều, nhóm = tiền tố
        self.groups = F.group_of(self.names)
        self.mu, self.sd = np.array(cfg["scaler_mean"]), np.array(cfg["scaler_std"])  # μ, σ của kho
        self.ef_search = int(ef_search)
        self._connect()

    def _connect(self):
        self.con = connect()
        self.con.execute(f"SET hnsw.ef_search = {self.ef_search}")

    def _fetch(self, sql, params=()):
        """Chạy truy vấn; nếu kết nối đã đứt (vd CSDL khởi động lại) thì kết nối lại và thử thêm 1 lần."""
        for attempt in (0, 1):
            try:
                if self.con.closed or self.con.broken:
                    self._connect()
                return self.con.execute(sql, params).fetchall()
            except psycopg.OperationalError:
                if attempt:
                    raise
                self._connect()

    def query_vector(self, z):
        """q̃ = [w_g·q̂_g] / Σw, để tích vô hướng q̃·vec bằng điểm S."""
        v = group_normalize(z, self.groups)[0]
        for g, wg in zip(GROUPS, self.w):
            v[self.groups == g] *= wg
        return v / self.w.sum()

    def search(self, path, k=5, n_candidates=50):
        t = {}; t0 = time.perf_counter()
        y = F.load(path)                                           # Q2. Tiền xử lý
        t["preprocess"] = time.perf_counter() - t0; t1 = time.perf_counter()
        names, x, frames = F.extract(y, return_frames=True)        # Q3–Q4. Trích đặc trưng
        assert names == self.names, "Thứ tự đặc trưng khác với lúc dựng kho: chạy lại pha offline"
        t["extract"] = time.perf_counter() - t1; t1 = time.perf_counter()
        if not np.isfinite(x).all():
            raise ValueError("không trích được đặc trưng hợp lệ từ âm thanh này")
        z = (x - self.mu) / self.sd                                # Q5. Chuẩn hóa theo μ, σ của kho
        qn = group_normalize(z, self.groups)[0]
        q = self.query_vector(z)
        rows = self._fetch(SQL_CANDIDATES, (vlit(q), vlit(q), n_candidates))  # Q6. Lọc thô: K ứng viên có q̃·vec lớn nhất
        if not rows:
            raise RuntimeError("CSDL chưa có dữ liệu: chạy python src/db.py để nạp kho")
        t["db_query"] = time.perf_counter() - t1; t1 = time.perf_counter()
        cands = []                                                 # Q7. Xếp hạng tinh
        for r in rows:
            xn = group_normalize(np.array(r[7]), self.groups)[0]
            sims = {g: float(qn[self.groups == g] @ xn[self.groups == g]) for g in GROUPS}
            cands.append(dict(file_id=r[0], path=r[1], file=os.path.basename(r[1]), type=r[2], state=r[3], title=r[4],
                              author=r[5], license=r[6], vec=xn, sims=sims, S_db=float(r[8]),
                              S=float(sum(wg * sims[g] for g, wg in zip(GROUPS, self.w)) / self.w.sum())))
        cands.sort(key=lambda c: -c["S"])
        top = cands[:k]
        t["rerank"] = time.perf_counter() - t1
        t["total"] = time.perf_counter() - t0
        return dict(top=top, candidates=cands, novel=top[0]["S"] < self.thr, threshold=self.thr,  # Q8. Kiểm tra τ
                    timing=t, weights=self.w, backend=self.backend, names=names, x=x, z=z, qn=qn, q=q,
                    frames=frames, y=y)

    def access_path(self, q, n_candidates=50):
        """Cách PostgreSQL thực sự truy cập bảng features cho câu lọc thô (EXPLAIN, không chạy truy vấn)."""
        plan = " ".join(r[0] for r in self._fetch("EXPLAIN " + SQL_CANDIDATES, (vlit(q), vlit(q), n_candidates)))
        return "Index Scan qua HNSW" if "features_vec_hnsw" in plan else "Seq Scan (quét tuần tự)"

    def catalog(self):
        """Số file trong kho và các loại động cơ kho đang có (cho giao diện)."""
        n = self._fetch("SELECT count(*) FROM features")[0][0]
        return n, {r[0] for r in self._fetch("SELECT DISTINCT type_code FROM recordings")}


def print_result(res):
    print(f"[{res['backend']}] Thời gian: " + ", ".join(f"{k}={v * 1000:.1f} ms" for k, v in res["timing"].items()))
    for i, c in enumerate(res["top"], 1):
        print(f"{i}. S={c['S']:.4f}  [{c['type']}/{c['state']}]  {c['file']}  " +
              " ".join(f"{g}={c['sims'][g]:+.3f}" for g in GROUPS))
    if res["novel"]:
        print(f"⚠ S_top1 < ngưỡng {res['threshold']:.3f}: có thể là loại động cơ chưa có trong CSDL")


if __name__ == "__main__":
    print_result(EngineSearch().search(sys.argv[1]))
