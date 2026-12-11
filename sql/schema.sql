-- Lược đồ CSDL tiếng động cơ (PostgreSQL 16 + pgvector)
-- Mô hình lưu trữ lai: file WAV nằm trên đĩa (data/audio), CSDL lưu siêu dữ liệu + vector tìm kiếm.
-- CSDL chỉ chứa KHO (668 file); file truy vấn (data/queries) là đầu vào, không nạp vào CSDL.
-- Chỉ lưu dữ liệu gốc và đúng một biểu diễn phục vụ truy vấn (vec); không lưu dữ liệu dẫn xuất khác.
CREATE EXTENSION IF NOT EXISTS vector;

-- query_log, features_emb, feature_sets, engine_types, states là bảng của bản cũ (đã bỏ); vẫn DROP để dọn CSDL tạo từ bản cũ.
-- Tham số chuẩn hoá (tên 95 chiều, μ, σ) cùng W, τ nằm trong data/search_config.json do pha offline ghi ra.
DROP TABLE IF EXISTS query_log, features_emb, features, feature_sets, audio_files, recordings, states, engine_types CASCADE;

CREATE TABLE recordings (                 -- bản ghi gốc (1 động cơ); nhiều đoạn 5 s cắt từ 1 bản ghi
  recording_id  TEXT PRIMARY KEY,         -- vd FSD50K-262679
  type_code     TEXT NOT NULL CHECK (type_code IN ('o_to','o_to_dua','xe_may','xe_tai_bus','may_nho','xuong_may')),
  title         TEXT,
  author        TEXT,
  license       TEXT
);

CREATE TABLE audio_files (                -- mỗi dòng = 1 file âm thanh ≤ 5 s của kho (22.050 Hz, mono, 16 bit)
  file_id       SERIAL PRIMARY KEY,
  path          TEXT UNIQUE NOT NULL,     -- đường dẫn tương đối tới file WAV (tên file = phần cuối của path)
  recording_id  TEXT NOT NULL REFERENCES recordings,
  state_code    TEXT NOT NULL CHECK (state_code IN ('start','idle','rev','run'))
);

CREATE TABLE features (                   -- vector tìm kiếm 95 chiều
  file_id       INT PRIMARY KEY REFERENCES audio_files ON DELETE CASCADE,
  vec           vector(95) NOT NULL       -- z-score, mỗi nhóm A/B/C/D chuẩn hóa ‖·‖=1 → dùng tích vô hướng
);
CREATE INDEX features_vec_hnsw ON features USING hnsw (vec vector_ip_ops);
