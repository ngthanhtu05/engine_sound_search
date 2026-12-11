"""Demo – tìm 5 tiếng động cơ giống nhất trong CSDL PostgreSQL + pgvector.

Chạy:  streamlit run app/streamlit_app.py      (cần CSDL đã nạp bằng python src/db.py)
"""
import os, sys, json, tempfile, numpy as np, pandas as pd, streamlit as st
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import librosa, librosa.display, psycopg
from html import escape
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import features as F
from search import EngineSearch, GROUPS
from db import DSN_SAFE

st.set_page_config(page_title="Phòng âm thanh · Tiếng động cơ", page_icon=":material/graphic_eq:", layout="wide")
st.html(Path(__file__).with_name("interface.css"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
PAL = ["#2f7066", "#b44222", "#617290", "#a18336"]
TV = {"o_to": "Ô tô con", "o_to_dua": "Ô tô thể thao/đua", "xe_may": "Xe máy/mô tô", "xe_tai_bus": "Xe tải/buýt/máy nặng",
      "may_nho": "Động cơ nhỏ", "xuong_may": "Xuồng máy"}
SV = {"start": "Khởi động", "idle": "Không tải", "rev": "Tăng ga", "run": "Vận hành"}
DEFAULT_SAMPLE = "o_to_dua_rev_FSD50K-60073_00.wav"  # ô tô đua tăng ga: 5/5 kết quả khớp cả loại lẫn trạng thái


@st.cache_resource(show_spinner="Đang kết nối CSDL…")
def engine():
    return EngineSearch()


@st.cache_data(show_spinner=False)
def query_samples():
    """File truy vấn mẫu (data/queries): đầu vào thử nghiệm, không nằm trong CSDL."""
    m = pd.read_csv(os.path.join(ROOT, "data", "metadata.csv"))
    q = m.loc[m.split == "query", ["file", "path", "engine_type", "state", "title"]]
    first = q.file.eq(DEFAULT_SAMPLE)  # mẫu mặc định đứng đầu danh sách
    return pd.concat([q[first], q[~first]]).reset_index(drop=True)


def label(t, s):
    return f"{TV.get(t, t)}, {SV.get(s, s).lower()}"


def match_label(c, truth):
    t, s = c["type"] == truth[0], c["state"] == truth[1]
    return "Cả loại và trạng thái" if t and s else "Chỉ loại" if t else "Chỉ trạng thái" if s else "Không khớp"


def num(v, nd):
    return f"{v:.{nd}f}".replace(".", ",")


def query_figure(y, frames, x, names):
    f0 = x[names.index("C_fire_freq")]
    fig, axs = plt.subplots(1, 3, figsize=(11, 2.6), gridspec_kw=dict(width_ratios=[1, 1.3, 1.2]))
    t = np.arange(len(y)) / F.SR
    axs[0].plot(t, y, color="#8a8a8a", lw=0.3); axs[0].set_title("Dạng sóng", fontsize=9); axs[0].set_xlabel("Thời gian (s)")
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=2048, hop_length=256)), ref=np.max)
    librosa.display.specshow(S, sr=F.SR, hop_length=256, x_axis="time", y_axis="linear", ax=axs[1], cmap="magma", vmin=-70, vmax=0)
    axs[1].set_ylim(0, 4000); axs[1].set_title("Spectrogram 0–4 kHz", fontsize=9); axs[1].grid(False)
    axs[1].set_xlabel("Thời gian (s)"); axs[1].set_ylabel("Hz")
    tt = np.arange(len(frames["centroid"])) * F.HOP / F.SR
    ax2 = axs[1].twinx(); ax2.plot(tt, frames["centroid"], color="#00b894", lw=1.2); ax2.set_ylim(0, 4000)
    ax2.set_yticks([]); ax2.grid(False); axs[1].text(0.02, 0.92, "— trọng tâm phổ", color="#00b894", transform=axs[1].transAxes, fontsize=7)
    fq, sp = frames["fire_freqs"], frames["fire_spec"]; band = fq <= 130
    axs[2].plot(fq[band], sp[band] / (sp[band].max() + 1e-12), color=PAL[0], lw=1)
    for h in [1, 2, 3]:
        if h * f0 < 128:
            axs[2].axvline(h * f0, color=PAL[1], lw=0.9, ls="--")
    axs[2].set_title(f"Phổ đường bao – tần số nổ f₀ = {f0:.1f} Hz", fontsize=9); axs[2].set_xlabel("Hz"); axs[2].set_xlim(0, 130)
    fig.tight_layout()
    return fig


# ============================================================================ kết nối CSDL
try:
    eng = engine()
    n_db, db_types = eng.catalog()
except Exception as err:
    st.error(f"Chưa kết nối được CSDL PostgreSQL ({DSN_SAFE}). Bật Docker Desktop, chạy `docker compose up -d` "
             f"rồi `python src/db.py` để nạp dữ liệu.\n\nLỗi: {err}")
    st.stop()
st.html(f'<header class="masthead"><div class="brand"><span class="brand-icon" aria-hidden="true">'
        f'<i></i><i></i><i></i><i></i><i></i></span>Phòng âm thanh</div>'
        f'<div class="backend">{escape(eng.backend)}</div></header>')
tab_s, tab_e = st.tabs(["Tìm kiếm", "Đánh giá"])

# ============================================================================ TÌM KIẾM
with tab_s:
    st.html(f'<div class="page-heading"><h1>Tìm tiếng động cơ giống nhất</h1>'
            f'<p>Kho có {n_db} bản ghi. Chọn một mẫu có sẵn hoặc tải tệp âm thanh lên để tìm 5 bản ghi gần nhất.</p></div>')
    with st.container(key="query_input"):
        src = st.radio("Nguồn âm thanh", ["Mẫu có sẵn", "Tải tệp lên"], horizontal=True, key="src",
                       label_visibility="collapsed")
        source, truth, qname, input_id, mime = None, None, None, None, "audio/wav"
        if src == "Mẫu có sẵn":
            qdf = query_samples(); row_of = qdf.set_index("file")
            sel = st.selectbox("Bản ghi mẫu", qdf.file.tolist(), key="sample", label_visibility="collapsed",
                               format_func=lambda f: f"{label(row_of.at[f, 'engine_type'], row_of.at[f, 'state'])} · {f}")
            r = row_of.loc[sel]
            source, truth, qname, input_id = os.path.join(ROOT, "data", r.path), (r.engine_type, r.state), sel, sel
            if truth[0] not in db_types:
                st.caption("Kho chưa có loại động cơ này, nên kết quả chỉ là những âm thanh gần nhất.")
        else:
            upload = st.file_uploader("Tệp âm thanh (WAV, MP3, FLAC, OGG)", type=["wav", "mp3", "flac", "ogg"])
            if upload:
                source, qname, mime, input_id = upload.getvalue(), upload.name, upload.type or "audio/wav", upload.file_id
        if source is not None:
            st.audio(source, format=mime)
        go = st.button("Tìm 5 bản ghi", icon=":material/search:", type="primary", disabled=source is None,
                       width="stretch", key="go")

    query_key = (src, input_id)
    if go:
        st.session_state.pop("res", None)
        temporary = isinstance(source, bytes)
        qpath = source
        if temporary:
            f = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(qname)[1]); f.write(source); f.close()
            qpath = f.name
        try:
            with st.spinner("Đang phân tích âm thanh và xếp hạng…"):
                st.session_state.res = dict(res=eng.search(qpath), truth=truth, qname=qname, key=query_key)
        except psycopg.Error as err:
            st.error(f"Lỗi khi truy vấn CSDL. Kiểm tra Docker/PostgreSQL đang chạy rồi thử lại. ({err})")
        except Exception as err:  # tệp hỏng, sai định dạng, im lặng…
            st.error(f"Không đọc được âm thanh này. Hãy thử một tệp khác. ({err or type(err).__name__})")
        finally:
            if temporary:
                os.unlink(qpath)

    R = st.session_state.get("res")
    if R and R.get("key") == query_key:
        res, truth = R["res"], R["truth"]; top = res["top"]
        names, x, z, qn = res["names"], res["x"], res["z"], res["qn"]
        if res["novel"]:
            st.warning(f"Điểm cao nhất {num(top[0]['S'], 3)} thấp hơn ngưỡng τ = {num(res['threshold'], 3)}: "
                       "âm thanh này có thể thuộc loại động cơ chưa có trong kho.")
        with st.container(key="hits"):
            for i, c in enumerate(top, 1):
                with st.container(key=f"hit_{i}", horizontal=True, vertical_alignment="center", gap="medium"):
                    st.html(f'<span class="rank">{i}</span>', width="content")
                    st.html(f'<div class="hit-label"><b>{escape(label(c["type"], c["state"]))}</b>'
                            f'<span>{escape(c["file"])}</span></div>')
                    st.html(f'<span class="score" title="Độ tương đồng S">{num(c["S"], 3)}</span>', width="content")
                    st.audio(os.path.join(ROOT, "data", c["path"]), width=260)

        with st.expander("Chi tiết"):
            w = res["weights"]
            if truth:
                ok = sum(c["type"] == truth[0] and c["state"] == truth[1] for c in top)
                ok_t = sum(c["type"] == truth[0] for c in top); ok_s = sum(c["state"] == truth[1] for c in top)
                st.markdown(f"So với nhãn thật **{label(*truth)}**: {ok}/5 khớp cả loại lẫn trạng thái, "
                            f"{ok_t}/5 khớp loại, {ok_s}/5 khớp trạng thái.")
            st.markdown("**Điểm tương đồng.** S là trung bình có trọng số của cosine từng nhóm đặc trưng: "
                        "A thời gian, B tần số, C nhịp nổ, D MFCC.")
            sim = pd.DataFrame([{"#": i + 1, "Loại, trạng thái": label(c["type"], c["state"]),
                                 **{f"cos {g}": c["sims"][g] for g in GROUPS}, "S": c["S"],
                                 **({"Khớp nhãn": match_label(c, truth)} if truth else {})} for i, c in enumerate(top)])
            st.dataframe(sim.style.format({**{f"cos {g}": "{:+.3f}" for g in GROUPS}, "S": "{:.4f}"}), hide_index=True, width="stretch")
            c1 = top[0]
            st.latex(r"S_{\#1} = \frac{" + " + ".join(f"{w[j]:g}\\cdot{c1['sims'][g]:.3f}" for j, g in enumerate(GROUPS))
                     + "}{" + f"{w.sum():g}" + "} = " + f"{c1['S']:.4f}")
            st.caption("Trọng số w = (" + "; ".join(f"{v:g}".replace(".", ",") for v in w) + f") và ngưỡng τ = {num(res['threshold'], 3)} "
                       "được chọn ở pha offline.")

            st.markdown("**Tín hiệu truy vấn**")
            st.pyplot(query_figure(res["y"], res["frames"], x, names), width="stretch")
            f0, prom = x[names.index("C_fire_freq")], float(np.exp(x[names.index("C_fire_prom")]))
            if f0 <= 6.0 or prom < 3.0:
                st.caption(f"Nhịp nổ không rõ (độ nổi bật đỉnh {num(prom, 1)}), nên f₀ chỉ mang tính tham khảo.")
            else:
                st.caption(f"f₀ = {num(f0, 1)} Hz, tương ứng khoảng {round(f0 * 30)} vòng/phút nếu là động cơ 4 kỳ, 4 xi-lanh.")

            st.markdown("**Vector đặc trưng** (raw: giá trị trích được; z = (x − μ)/σ theo μ, σ của kho; "
                        "q̂: z chuẩn hoá theo từng nhóm, cùng dạng với cột `vec` trong CSDL)")
            tb = pd.DataFrame({"Đặc trưng": names, "Truy vấn raw": x, "Truy vấn z": z, "Truy vấn q̂": qn, "#1 vec": c1["vec"]})
            st.dataframe(tb.style.format({col: "{:.3f}" for col in tb.columns[1:]}), hide_index=True, width="stretch", height=320)

            st.markdown("**Thời gian và truy vấn CSDL**")
            t = res["timing"]
            st.dataframe(pd.DataFrame({"Bước": ["Tiền xử lý", "Trích đặc trưng", "Lọc thô trong CSDL", "Xếp hạng tinh", "Tổng"],
                                       "ms": [t[k] * 1000 for k in ["preprocess", "extract", "db_query", "rerank", "total"]]})
                         .style.format({"ms": "{:.1f}"}), hide_index=True)
            st.code("SELECT f.file_id, a.path, r.type_code, a.state_code, f.vec, -f.d AS s\n"
                    "FROM (SELECT file_id, vec, vec <#> :q AS d FROM features\n"
                    "      ORDER BY vec <#> :q LIMIT 50) f          -- 50 ứng viên\n"
                    "JOIN audio_files a USING(file_id) JOIN recordings r USING(recording_id)\n"
                    "ORDER BY f.d;", language="sql")
            st.caption(f"PostgreSQL chọn {eng.access_path(res['q'])} cho truy vấn này. Chỉ mục HNSW có sẵn trên "
                       "`features.vec`; với kho nhỏ, quét tuần tự rẻ hơn nên được chọn, và HNSW được dùng khi kho đủ lớn.")

# ============================================================================ ĐÁNH GIÁ
with tab_e:
    E = json.load(open(os.path.join(ROOT, "data", "eval_results.json"), encoding="utf-8"))
    main = next(c for c in E["configs"] if c["config"].startswith("Cosine theo nhóm, trọng số tối ưu"))
    rb = E["random_baseline"]
    st.html('<div class="page-heading"><h1>Độ chính xác</h1>'
            '<p>Một kết quả được tính là đúng khi cùng loại và cùng trạng thái với truy vấn.</p></div>')
    m = st.columns(4)
    m[0].metric("P@5, mỗi file kho làm truy vấn", num(main["loro_P5"], 3))
    m[1].metric(f"P@5, {E['counts']['known_q']} truy vấn giữ riêng", num(main["q_P5"], 3))
    m[2].metric("Đoán đúng trạng thái", f"{main['q_knn_state']:.0%}")
    m[3].metric("Đoán đúng loại", f"{main['q_knn_type']:.0%}")
    st.caption(f"Nếu chọn ngẫu nhiên: P@5 = {num(rb['P5'], 3)}, đoán đúng trạng thái {rb['P5_state']:.0%}, "
               f"đoán đúng loại {rb['P5_type']:.0%}. Khi mỗi file kho làm truy vấn, các đoạn cắt từ cùng bản ghi gốc "
               "bị loại khỏi kết quả (LORO). Loại và trạng thái được đoán bằng bỏ phiếu có trọng số trong top-5.")
    cfg = pd.DataFrame(E["configs"])[["config", "loro_P5", "loro_nDCG5", "q_P5", "q_nDCG5"]]
    cfg.columns = ["Cấu hình", "P@5 (LORO)", "nDCG@5 (LORO)", "P@5 (giữ riêng)", "nDCG@5 (giữ riêng)"]
    st.markdown("**So sánh cấu hình** (nhóm đặc trưng, độ đo, bỏ từng nhóm)")
    st.dataframe(cfg.style.format({c: (lambda v: num(v, 3)) for c in cfg.columns[1:]}), hide_index=True, width="stretch",
                 height=36 * (len(cfg) + 1) + 3)
