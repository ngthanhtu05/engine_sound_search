"""Kết nối PostgreSQL, tạo lược đồ và nạp dữ liệu."""
import os, re, sys, json, numpy as np, pandas as pd, psycopg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_env(path=os.path.join(ROOT, ".env")):
    """Đọc .env (dạng KEY=VALUE) vào biến môi trường; biến đã đặt sẵn trong hệ thống được ưu tiên."""
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env()
E = os.environ.get
DSN = E("ENGINE_DB_DSN") or (f"host={E('POSTGRES_HOST', 'localhost')} port={E('POSTGRES_PORT', '5433')} "
                             f"user={E('POSTGRES_USER', 'postgres')} password={E('POSTGRES_PASSWORD', 'postgres')} "
                             f"dbname={E('POSTGRES_DB', 'engine_sound_db')}")
if "connect_timeout" not in DSN:
    DSN += " connect_timeout=3"
DSN_SAFE = re.sub(r"password=\S+", "password=***", DSN)  # dùng khi in thông báo lỗi, không lộ mật khẩu
sys.path.insert(0, os.path.dirname(__file__))
import features as F


def connect():
    return psycopg.connect(DSN, autocommit=True)


def vlit(v):
    return "[" + ",".join(f"{x:.6g}" for x in v) + "]"


def group_slices(groups):
    return {g: np.where(groups == g)[0] for g in ["A", "B", "C", "D"]}


def group_normalize(Z, groups):
    """Chuẩn L2 từng nhóm để tính cosine bằng tích vô hướng."""
    Z = np.atleast_2d(Z).astype(float).copy()
    for g, idx in group_slices(groups).items():
        Z[:, idx] /= np.linalg.norm(Z[:, idx], axis=1, keepdims=True) + 1e-12
    return Z


CONFIG = os.path.join(ROOT, "data", "search_config.json")


def save_config(**kw):
    """Gộp tham số pha offline (tên đặc trưng, μ, σ, W, τ) vào data/search_config.json."""
    cfg = json.load(open(CONFIG, encoding="utf-8")) if os.path.exists(CONFIG) else {}
    cfg.update(kw)
    json.dump(cfg, open(CONFIG, "w", encoding="utf-8"), ensure_ascii=False)


def ingest():
    """Pha offline: nạp siêu dữ liệu và vector tìm kiếm vào CSDL."""
    m = pd.read_csv(os.path.join(ROOT, "data", "metadata.csv"))
    d = np.load(os.path.join(ROOT, "data", "features.npz"), allow_pickle=True)
    names, X = list(d["names"]), d["X"]
    assert list(d["files"]) == list(m.file)
    groups = F.group_of(names)
    db = (m.split == "db").values
    mu, sd = X[db].mean(0), X[db].std(0) + 1e-12
    V = group_normalize((X - mu) / sd, groups)
    # Một giao dịch duy nhất: lỗi giữa chừng thì CSDL giữ nguyên trạng thái cũ, không bị nạp dở
    with connect() as con, con.transaction(), con.cursor() as cur:
        cur.execute(open(os.path.join(ROOT, "sql", "schema.sql"), encoding="utf-8").read())
        k = m[db]                                    # chỉ nạp kho, không nạp file truy vấn
        rec = k.drop_duplicates("group_id")
        cur.executemany("INSERT INTO recordings VALUES (%s,%s,%s,%s,%s)",
                        [(r.group_id, r.engine_type, r.title, r.author, r.license) for r in rec.itertuples()])
        for i, r in zip(np.where(db)[0], k.itertuples()):
            cur.execute("INSERT INTO audio_files(path,recording_id,state_code) VALUES (%s,%s,%s) RETURNING file_id",
                        (r.path, r.group_id, r.state))
            fid = cur.fetchone()[0]
            cur.execute("INSERT INTO features VALUES (%s,%s::vector)", (fid, vlit(V[i])))
        cur.execute("ANALYZE")
    save_config(feature_names=names, scaler_mean=mu.tolist(), scaler_std=sd.tolist())
    print("Đã nạp", len(k), "file kho vào CSDL")


def wait_for_db(timeout=60):
    """Chờ PostgreSQL nhận kết nối."""
    import time
    t0 = time.time()
    while True:
        try:
            connect().close(); return
        except Exception as e:
            if time.time() - t0 > timeout:
                raise SystemExit(f"Không kết nối được CSDL ({DSN_SAFE}).\nLỗi: {e}\n"
                                 "Kiểm tra: Docker Desktop đã chạy chưa? Đã chạy 'docker compose up -d' chưa? "
                                 "Hoặc sửa file .env (xem .env.example) cho đúng CSDL của bạn.")
            print("Đang chờ CSDL khởi động…"); time.sleep(3)


if __name__ == "__main__":
    wait_for_db()
    ingest()
