# Tìm kiếm tiếng động cơ tương đồng

Hệ CSDL đa phương tiện: đưa vào một đoạn âm thanh tiếng động cơ, hệ thống trả về **5 bản ghi giống nhất** trong kho, kèm loại động cơ và trạng thái vận hành của từng bản ghi.

- **Đặc trưng:** 95 đặc trưng thủ công chia 4 nhóm (thời gian, tần số, nhịp nổ, MFCC), không dùng mạng học sâu.
- **CSDL:** PostgreSQL 16 + pgvector, có chỉ mục HNSW trên cột vector.
- **Giao diện:** demo Streamlit, gồm tab tìm kiếm và tab đánh giá.

## Dữ liệu

| | |
|---|---|
| Nguồn | [FSD50K](https://zenodo.org/records/4060432) (695 file) và [ESC-50](https://github.com/karolpiczak/ESC-50) – lớp chainsaw (40 file) |
| Kho (nạp vào CSDL) | 668 đoạn ≤ 5 s, cắt từ 448 bản ghi gốc |
| Truy vấn giữ riêng | 67 đoạn: 56 thuộc loại đã có trong kho + 11 xuồng máy (loại không có trong kho) |
| Định dạng | WAV 22.050 Hz, mono, 16 bit, chuẩn hoá đỉnh −1 dBFS |

Mỗi đoạn có hai nhãn:

- **Loại động cơ (6):** `o_to` ô tô con · `o_to_dua` ô tô thể thao/đua · `xe_may` xe máy · `xe_tai_bus` xe tải/buýt/máy nặng · `may_nho` động cơ nhỏ (máy cắt cỏ, cưa xích…) · `xuong_may` xuồng máy (chỉ có trong tập truy vấn).
- **Trạng thái (4):** `start` khởi động · `idle` không tải · `rev` tăng ga · `run` vận hành.

Phân bố kho:

| Loại \ Trạng thái | start | idle | rev | run | Tổng |
|---|---:|---:|---:|---:|---:|
| o_to | 100 | 55 | 60 | 24 | 239 |
| xe_may | 22 | 16 | 30 | 59 | 127 |
| may_nho | 24 | 8 | 0 | 82 | 114 |
| o_to_dua | 13 | 4 | 69 | 13 | 99 |
| xe_tai_bus | 20 | 34 | 13 | 22 | 89 |
| **Tổng** | 179 | 117 | 172 | 200 | **668** |

Nhãn được gán tự động từ nhãn FSD50K, tag và tiêu đề Freesound (xem `src/build_dataset.py`). Khoảng 10% bản ghi của mỗi lớp được giữ riêng làm truy vấn. Mọi đoạn cắt từ cùng một bản ghi gốc nằm trọn ở một phía (kho hoặc truy vấn).

## Đặc trưng (95 chiều)

| Nhóm | Số chiều | Nội dung |
|---|---:|---|
| **A** – Miền thời gian | 7 | RMS (trung bình, độ lệch, độ dốc), ZCR, tỉ lệ khoảng lặng, crest factor |
| **B** – Miền tần số | 23 | Trọng tâm phổ, băng thông, rolloff, độ phẳng, spectral flux, spectral contrast (7 dải), tỉ lệ năng lượng 5 dải tần |
| **C** – Nhịp nổ động cơ | 5 | Tần số nổ f₀ tìm trên phổ đường bao RMS (5–120 Hz) có cộng điểm hài; độ nổi bật đỉnh, tỉ lệ hài, độ biến thiên và độ dốc của f₀ theo thời gian |
| **D** – MFCC | 60 | 20 MFCC: trung bình, độ lệch chuẩn, độ lệch chuẩn của delta |

## Cách tìm kiếm

**Pha offline**

1. Trích 95 đặc trưng cho mọi file.
2. Chuẩn hoá z-score theo μ, σ của kho.
3. Chuẩn hoá L2 riêng từng nhóm A/B/C/D, rồi lưu vector 95 chiều vào cột `features.vec`.
4. Chọn trọng số nhóm W bằng lưới {0; 0,5; 1; 2; 3}⁴, tối ưu nDCG@5 theo cách đánh giá LORO (giải thích ở phần Kết quả). Kết quả: **W = (A 0,5; B 3; C 0,5; D 1)**.
5. Đặt ngưỡng cảnh báo τ bằng phân vị 5% của điểm top-1 trong kho.

Các tham số μ, σ, W, τ được ghi vào `data/search_config.json`.

**Pha online:** với truy vấn q, độ tương đồng tới một bản ghi x là

$$S(q, x) = \frac{\sum_g w_g \cos(q_g, x_g)}{\sum_g w_g}, \quad g \in \{A, B, C, D\}$$

Vì mỗi nhóm của `vec` đã có độ dài 1, chỉ cần nhân trước từng nhóm của truy vấn với w_g / Σw. Khi đó S chính là **tích vô hướng** với `vec`, và PostgreSQL tính được bằng toán tử `<#>` của pgvector.

1. **Lọc thô:** lấy 50 ứng viên trong CSDL bằng `ORDER BY vec <#> q LIMIT 50`.
2. **Xếp hạng tinh:** tính lại S và cosine từng nhóm cho 50 ứng viên, trả top 5.
3. **Cảnh báo:** nếu S của kết quả số 1 thấp hơn τ, báo "có thể là loại động cơ chưa có trong kho".

Lược đồ CSDL (`sql/schema.sql`):

```
recordings(recording_id PK, type_code, title, author, license)
audio_files(file_id PK, path, recording_id FK, state_code)
features(file_id PK/FK, vec vector(95))   -- chỉ mục HNSW, vector_ip_ops
```

File WAV nằm trên đĩa (`data/audio`); CSDL chỉ lưu siêu dữ liệu và vector.

## Kết quả

Một kết quả được tính là **đúng** khi cùng loại *và* cùng trạng thái với truy vấn. Có hai cách đánh giá:

- **LORO** (leave-one-recording-out): lần lượt lấy mỗi file kho làm truy vấn, và bỏ khỏi kết quả mọi đoạn cắt từ cùng bản ghi gốc với nó.
- **Giữ riêng:** dùng 56 truy vấn thuộc loại đã biết; các file này không nằm trong kho.

| Cấu hình | P@5 LORO | nDCG@5 LORO | P@5 giữ riêng | nDCG@5 giữ riêng |
|---|---:|---:|---:|---:|
| Ngẫu nhiên | 0,083 | – | – | – |
| Chỉ nhóm A | 0,165 | 0,290 | 0,136 | 0,279 |
| Chỉ nhóm B | 0,240 | 0,380 | 0,279 | 0,416 |
| Chỉ nhóm C | 0,126 | 0,244 | 0,139 | 0,259 |
| Chỉ nhóm D | 0,215 | 0,353 | 0,204 | 0,340 |
| Nối thẳng 95 chiều – L1 | 0,251 | 0,397 | 0,325 | 0,474 |
| Nối thẳng 95 chiều – cosine | 0,253 | 0,397 | 0,304 | 0,442 |
| Cosine theo nhóm, trọng số bằng nhau | 0,244 | 0,381 | 0,254 | 0,415 |
| **Cosine theo nhóm, W tối ưu (đang dùng)** | **0,270** | **0,413** | 0,286 | 0,450 |

Trên 56 truy vấn giữ riêng, bỏ phiếu có trọng số trong top 5 đoán đúng **trạng thái 61%** và **loại 55%**. Ngẫu nhiên lần lượt là 26% và 23%.

**Độ bền** (P@5 trên truy vấn giữ riêng): bản gốc 0,286 · nhiễu trắng SNR 20 dB 0,229 · 10 dB 0,207 · 5 dB 0,179 · cắt còn 3 s 0,250 · giảm âm lượng 26 dB 0,286 (không đổi vì mọi đầu vào đều được chuẩn hoá đỉnh).

Kết quả đầy đủ, gồm cả ablation, kết quả theo từng lớp và ma trận nhầm lẫn, nằm trong `data/eval_results.json`.

### Hạn chế

- **Ngưỡng τ gần như không phát hiện được loại mới.** Không truy vấn xuồng máy nào trong 11 cái bị cảnh báo, vì điểm top-1 của chúng (trung bình 0,766) còn cao hơn truy vấn loại đã biết (0,749). Đặc trưng thủ công mô tả "tiếng máy nổ" chung, không đủ để tách các loại phương tiện.
- **Một số loại khó phân biệt.** Xe máy (P@5 0,09) và xe tải/buýt (0,18) yếu hơn hẳn ô tô đua (0,41) và ô tô con (0,33).
- **Nhãn gán tự động** từ tag Freesound nên có nhiễu. Một số người tải lên có nhiều bản ghi liền nhau với mã khác nhau, nên LORO có thể vẫn hơi lạc quan.
- **Kho nhỏ (668 vector),** nên PostgreSQL chọn quét tuần tự thay vì HNSW vì rẻ hơn. Chỉ mục chỉ thực sự được dùng khi kho đủ lớn.

## Cài đặt và chạy

Cần **Python 3.10+** và **Docker** (để chạy PostgreSQL + pgvector).

Âm thanh (~150 MB) không nằm trong repo. Hãy giải nén `engine_db_audio.zip` vào thư mục gốc để có `data/audio/` và `data/queries/`, hoặc tự tạo lại bằng pipeline đầy đủ ở phần dưới.

**Windows**

```bat
setup_windows.bat   :: tạo .venv và cài thư viện
setup_db.bat        :: docker compose up -d + nạp kho vào CSDL
run_demo.bat        :: mở http://localhost:8501
```

**Linux / macOS**

```bash
./setup.sh && ./setup_db.sh && ./run_demo.sh
```

**Cấu hình CSDL** nằm trong file `.env`. Script cài đặt tự tạo file này từ `.env.example`; `docker compose` và `src/db.py` cùng đọc nó. Mặc định CSDL chạy ở `localhost:5433` (user/pass `postgres`/`postgres`, database `engine_sound_db`).

- Muốn dùng CSDL ở máy khác: đặt `ENGINE_DB_DSN` trong `.env`.
- `.env` không được đưa lên git.
- Đổi user hay mật khẩu sau khi CSDL đã được tạo thì phải chạy `docker compose down -v` (xoá dữ liệu cũ) rồi chạy lại `setup_db`.

**Tìm kiếm từ dòng lệnh**

```bash
python src/search.py data/queries/o_to_dua/rev/o_to_dua_rev_FSD50K-60073_00.wav
```

**Pipeline đầy đủ (dựng lại từ dữ liệu gốc)**

```bash
python src/download_sources.py   # tải các file cần từ FSD50K (HTTP Range trên ZIP nhiều phần) và ESC-50
python src/build_dataset.py      # gán nhãn, lọc, cắt đoạn 5 s → data/audio, data/queries, data/metadata.csv
python src/extract_all.py        # trích đặc trưng → data/features.npz
python src/evaluate.py           # chọn W, τ, đánh giá → data/eval_results.json, data/search_config.json
python src/db.py                 # tạo lược đồ, nạp kho vào PostgreSQL
```

## Cấu trúc thư mục

```
app/streamlit_app.py     giao diện demo (tìm kiếm + đánh giá)
app/interface.css        giao diện
src/features.py          trích 95 đặc trưng
src/search.py            pha online: lọc thô trong CSDL + xếp hạng tinh
src/db.py                kết nối, nạp kho, lưu tham số offline
src/evaluate.py          chọn trọng số, đánh giá, độ bền
src/build_dataset.py     gán nhãn và cắt đoạn
src/extract_all.py       trích đặc trưng hàng loạt
src/download_sources.py  tải dữ liệu nguồn
src/fsd_fetch.py         đọc từng file WAV trong ZIP nhiều phần của Zenodo
sql/schema.sql           lược đồ CSDL
data/                    metadata, đặc trưng, tham số và kết quả đánh giá
```

## Giấy phép dữ liệu

Âm thanh thuộc về các tác giả trên Freesound, theo giấy phép Creative Commons của từng file (CC0, CC BY, CC BY-NC…). Tác giả và giấy phép của từng file được ghi trong `data/metadata.csv`. ESC-50 phát hành theo CC BY-NC 3.0. Dữ liệu chỉ dùng cho mục đích học tập và nghiên cứu.
