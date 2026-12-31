import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.linear_model import LinearRegression

# ==============================================================================
# 1. CẤU HÌNH TRANG & GIAO DIỆN CSS 
# ==============================================================================
st.set_page_config(
    page_title="EduTrend · Phân tích & Dự báo Tuyển sinh",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Nền tổng thể & font */
    .stApp {
        background-color: #F4F6FA;
        color: #111827;
        font-family: "Inter", "Segoe UI", Roboto, sans-serif;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E5E7EB;
    }
    [data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
        padding-bottom: 1.5rem;
    }

    /* Hide default header decoration line */
    header[data-testid="stHeader"] {
        background: transparent;
    }

    /* Card trắng chuẩn UI */
    .ui-card {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 18px 20px;
        box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
        margin-bottom: 14px;
    }

    .breadcrumb-text {
        font-size: 12px;
        color: #6B7280;
        margin-bottom: 4px;
    }

    .page-title {
        font-size: 28px;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 4px 0;
        line-height: 1.25;
    }

    .page-subtitle {
        font-size: 13.5px;
        color: #64748B;
        margin: 0 0 18px 0;
    }

    .badge-data {
        display: inline-block;
        background-color: #FEF3C7;
        color: #92400E;
        font-size: 11px;
        font-weight: 700;
        padding: 5px 10px;
        border-radius: 6px;
        letter-spacing: 0.04em;
    }

    /* KPI Card */
    .kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 16px 18px;
        box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
        height: 100%;
    }
    .kpi-label {
        font-size: 12.5px;
        color: #6B7280;
        margin-bottom: 8px;
        font-weight: 500;
    }
    .kpi-value {
        font-size: 26px;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 6px;
        line-height: 1.2;
    }
    .kpi-delta-pos {
        font-size: 12px;
        color: #059669;
        font-weight: 600;
    }
    .kpi-delta-neg {
        font-size: 12px;
        color: #DC2626;
        font-weight: 600;
    }
    .kpi-delta-neu {
        font-size: 12px;
        color: #64748B;
    }

    .section-title {
        font-size: 16px;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 2px 0;
    }
    .section-desc {
        font-size: 12.5px;
        color: #6B7280;
        margin: 0 0 14px 0;
    }

    /* Progress bar cho khối thi */
    .bar-row {
        margin-bottom: 12px;
    }
    .bar-header {
        display: flex;
        justify-content: space-between;
        font-size: 12.5px;
        color: #1F2937;
        margin-bottom: 5px;
    }
    .bar-track {
        width: 100%;
        height: 7px;
        background-color: #EEF2F6;
        border-radius: 999px;
        overflow: hidden;
    }
    .bar-fill {
        height: 100%;
        background-color: #1D63ED;
        border-radius: 999px;
    }

    /* Note box */
    .note-box {
        background-color: #EFF6FF;
        border-left: 3px solid #1D63ED;
        border-radius: 8px;
        padding: 10px 12px;
        font-size: 12px;
        color: #1E3A8A;
        margin-top: 10px;
    }
    .warn-box {
        background-color: #FFFBEB;
        border-left: 3px solid #D97706;
        border-radius: 8px;
        padding: 10px 12px;
        font-size: 12px;
        color: #78350F;
        margin-top: 10px;
    }

    /* Primary button styling */
    div.stButton > button[kind="primary"] {
        background-color: #1D63ED;
        border-color: #1D63ED;
        border-radius: 8px;
        font-weight: 600;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #1551C7;
        border-color: #1551C7;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

BLOCK_LABELS = {
    "KhoiA": "Khối A · Toán, Lý, Hóa",
    "KhoiA00": "Khối A00 · Toán, Lý, Hóa",
    "KhoiA1": "Khối A1 · Toán, Lý, Anh",
    "KhoiA01": "Khối A01 · Toán, Lý, Anh",
    "KhoiB": "Khối B · Toán, Hóa, Sinh",
    "KhoiB00": "Khối B00 · Toán, Hóa, Sinh",
    "KhoiC": "Khối C · Văn, Sử, Địa",
    "KhoiC00": "Khối C00 · Văn, Sử, Địa",
    "KhoiD": "Khối D · Toán, Văn, Anh",
    "KhoiD01": "Khối D01 · Toán, Văn, Anh",
}


def format_block_name(col: str) -> str:
    return BLOCK_LABELS.get(col, col)


def detect_year_col(df: pd.DataFrame) -> str | None:
    for c in ["Nam", "nam", "Year", "year", "NAM"]:
        if c in df.columns:
            return c
    return None


def detect_block_cols(df: pd.DataFrame, year_col: str | None) -> list[str]:
    candidates = [
        c for c in df.columns
        if c != year_col
        and not c.lower().startswith(("id", "ma", "sbd", "tinh", "ten", "loai"))
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    preferred = [c for c in candidates if "khoi" in c.lower()]
    return preferred if preferred else candidates


# ==============================================================================
# 2. TẢI & TỔNG HỢP DỮ LIỆU THỰC TẾ
# ==============================================================================
@st.cache_data(show_spinner="Đang tải dữ liệu tuyển sinh 2018–2025...")
def load_historical_data():
    possible_files = [
        "dulieu_tuyensinh_2018_2025_sach.csv",
        "data/dulieu_tuyensinh_2018_2025_sach.csv",
    ]
    found = next((p for p in possible_files if os.path.exists(p)), None)
    if not found:
        matches = glob.glob("**/*tuyensinh*2018*2025*.csv", recursive=True)
        found = matches[0] if matches else None

    if not found:
        # Fallback tổng hợp mẫu cấu trúc khối thi nếu chưa đặt file CSV cạnh app.py
        years = list(range(2018, 2026))
        df_agg = pd.DataFrame({
            "Nam": years,
            "KhoiA": [20.1, 20.5, 21.2, 21.8, 22.1, 21.9, 22.4, 22.7],
            "KhoiA1": [19.8, 20.2, 20.9, 21.5, 21.7, 21.6, 22.0, 22.3],
            "KhoiB": [20.4, 20.7, 21.1, 21.6, 22.0, 22.2, 22.5, 22.8],
            "KhoiC": [18.9, 19.3, 19.8, 20.4, 20.8, 21.1, 21.5, 21.9],
            "KhoiD": [19.5, 19.9, 20.4, 20.9, 21.2, 21.4, 21.8, 22.1],
            "SoBanGhi": [820000, 840000, 860000, 880000, 850000, 845000, 848000, 852000],
        })
        return df_agg, ["KhoiA", "KhoiA1", "KhoiB", "KhoiC", "KhoiD"], "Nam", 6_795_000, False

    # Đọc theo chunk để an toàn bộ nhớ với tập dữ liệu ~6.79 triệu dòng
    chunk_summaries = []
    year_col = None
    block_cols = []
    total_rows = 0

    for chunk in pd.read_csv(found, chunksize=250_000, low_memory=False):
        if year_col is None:
            year_col = detect_year_col(chunk)
            block_cols = detect_block_cols(chunk, year_col)
        if year_col is None or not block_cols:
            break

        total_rows += len(chunk)
        chunk[year_col] = pd.to_numeric(chunk[year_col], errors="coerce")
        chunk = chunk.dropna(subset=[year_col])
        chunk[year_col] = chunk[year_col].astype(int)

        agg_dict = {col: ["sum", "count"] for col in block_cols}
        grouped = chunk.groupby(year_col).agg(agg_dict)
        grouped.columns = [f"{col}__{stat}" for col, stat in grouped.columns]
        grouped["__rows"] = chunk.groupby(year_col).size()
        chunk_summaries.append(grouped.reset_index())

    if not chunk_summaries:
        raise ValueError("Không nhận diện được cột Năm hoặc cột khối thi trong file CSV.")

    combined = pd.concat(chunk_summaries, ignore_index=True)
    final_rows = []
    for yr, grp in combined.groupby(year_col):
        row = {year_col: int(yr), "SoBanGhi": int(grp["__rows"].sum())}
        for col in block_cols:
            s = grp[f"{col}__sum"].sum()
            c = grp[f"{col}__count"].sum()
            row[col] = float(s / c) if c > 0 else np.nan
        final_rows.append(row)

    df_year = pd.DataFrame(final_rows).sort_values(year_col).reset_index(drop=True)
    return df_year, block_cols, year_col, int(total_rows), True


@st.cache_data(show_spinner="Đang tải / tính toán kết quả dự báo 2026–2028...")
def load_or_forecast(df_hist: pd.DataFrame, block_cols: list[str], year_col: str, target_years=(2026, 2027, 2028)):
    # Thử đọc các file CSV dự báo sẵn nếu có (ví dụ ket_qua_du_bao.csv hoặc các file tạo từ DuBao.py)
    forecast_candidates = [
        "ket_qua_du_bao.csv",
        "du_bao_2026_2028.csv",
        "du_bao_ty_le_tuyen_sinh.csv",
        "du_bao_xu_huong_khoi.csv",
    ]
    existing_csvs = [f for f in forecast_candidates if os.path.exists(f)]

    # Huấn luyện Linear Regression trực tiếp trên điểm trung bình khối thi theo năm (2018–2025)
    # để đảm bảo luôn có dự báo chuẩn cho từng khối thi & năm 2026–2028
    future_x = np.array(list(target_years), dtype=float).reshape(-1, 1)
    pred_records = []
    model_meta = {}

    x_hist = df_hist[year_col].astype(float).values.reshape(-1, 1)

    for col in block_cols:
        valid = df_hist[[year_col, col]].dropna()
        if len(valid) >= 2:
            x_v = valid[year_col].astype(float).values.reshape(-1, 1)
            y_v = valid[col].astype(float).values
            model = LinearRegression()
            model.fit(x_v, y_v)
            r2 = float(model.score(x_v, y_v)) if len(valid) >= 3 else np.nan
            y_pred = model.predict(future_x)
            model_meta[col] = {
                "beta0": float(model.intercept_),
                "beta1": float(model.coef_[0]),
                "r2": r2,
            }
            for yr, val in zip(target_years, y_pred):
                pred_records.append({year_col: int(yr), col: float(val)})

    df_future = pd.DataFrame(pred_records).groupby(year_col, as_index=False).first()
    df_future["LoaiDuLieu"] = "Dự báo (Linear Regression)"

    hist_copy = df_hist[[year_col] + block_cols].copy()
    hist_copy["LoaiDuLieu"] = "Lịch sử (2018–2025)"

    df_all = pd.concat([hist_copy, df_future], ignore_index=True).sort_values(year_col).reset_index(drop=True)
    return df_future, df_all, model_meta, existing_csvs


# ==============================================================================
# 3. SIDEBAR ĐIỀU HƯỚNG 
# ==============================================================================
df_hist, block_cols, year_col, total_records, is_real_csv = load_historical_data()
df_future, df_all, model_meta, existing_forecast_files = load_or_forecast(df_hist, block_cols, year_col)

with st.sidebar:
    st.markdown(
        """
        <div style="margin-bottom: 14px;">
            <div style="font-size: 11px; font-weight: 700; color: #1D63ED; letter-spacing: 0.06em;">TUYỂN SINH</div>
            <div style="font-size: 22px; font-weight: 800; color: #0F172A; line-height: 1.2;">EduTrend</div>
            <div style="font-size: 12px; color: #64748B;">Phân tích & dự báo khối thi</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div style="font-size:11px; font-weight:700; color:#6B7280; letter-spacing:0.05em; margin-bottom:6px;">KHÔNG GIAN PHÂN TÍCH</div>', unsafe_allow_html=True)
    page = st.radio(
        "Điều hướng trang",
        options=[
            "01 · Tổng quan",
            "02 · Phân tích xu hướng",
            "03 · Dự báo tuyển sinh",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(
        f"""
        <div class="ui-card" style="padding: 14px; background-color: #F8FAFC;">
            <div style="font-size: 10.5px; font-weight: 700; color: #64748B; letter-spacing: 0.05em;">DỮ LIỆU NGHIÊN CỨU</div>
            <div style="font-size: 17px; font-weight: 700; color: #0F172A; margin: 4px 0;">2018 — 2025</div>
            <div style="font-size: 12px; color: #475569; line-height: 1.45;">
                Quy mô: <b>{total_records:,}</b> bản ghi tuyển sinh.<br/>
                Số khối thi: <b>{len(block_cols)}</b> khối.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div style="font-size: 10.5px; font-weight: 700; color: #64748B; letter-spacing: 0.05em; margin-top: 12px;">ĐỒ ÁN KHOA HỌC DỮ LIỆU</div>
        <div style="font-size: 11.5px; color: #64748B; line-height: 1.4;">
            Phân tích xu hướng chọn khối và dự báo điểm/chỉ số 2026–2028.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_header(breadcrumb: str, title: str, subtitle: str):
    c1, c2 = st.columns([6, 1.5])
    with c1:
        st.markdown(f'<div class="breadcrumb-text">{breadcrumb}</div>', unsafe_allow_html=True)
        st.markdown(f'<h1 class="page-title">{title}</h1>', unsafe_allow_html=True)
        st.markdown(f'<div class="page-subtitle">{subtitle}</div>', unsafe_allow_html=True)
    with c2:
        badge_text = "DỮ LIỆU THỰC TẾ" if is_real_csv else "DỮ LIỆU MẪU TẠM"
        st.markdown(
            f'<div style="text-align:right; padding-top: 8px;"><span class="badge-data">{badge_text}</span></div>',
            unsafe_allow_html=True,
        )


# ==============================================================================
# TRANG 01 · TỔNG QUAN
# ==============================================================================
if page == "01 · Tổng quan":
    render_header(
        "EduTrend / Tổng quan",
        "Tổng quan tuyển sinh",
        "Theo dõi biến động điểm trung bình các khối thi và quy mô dữ liệu qua từng năm (2018–2025).",
    )

    df_hist_ov = df_hist.copy()
    df_hist_ov[year_col] = df_hist_ov[year_col].astype(int)
    df_hist_ov = df_hist_ov.sort_values(year_col).reset_index(drop=True)

    years_sorted = sorted(df_hist_ov[year_col].unique().tolist())
    f1, f2, f3 = st.columns([2, 2.5, 1])
    with f1:
        selected_year = st.selectbox("Năm tuyển sinh", options=years_sorted, index=len(years_sorted) - 1)
    with f2:
        block_options = ["Tất cả khối thi"] + block_cols
        selected_block_ov = st.selectbox(
            "Khối thi",
            options=block_options,
            format_func=lambda x: "Tất cả khối thi" if x == "Tất cả khối thi" else format_block_name(x),
        )
    with f3:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        st.button("Áp dụng", type="primary", use_container_width=True, key="btn_apply_ov")

    cur_row = df_hist_ov[df_hist_ov[year_col] == selected_year].iloc[0]
    prev_rows = df_hist_ov[df_hist_ov[year_col] == selected_year - 1]
    has_prev = len(prev_rows) > 0
    prev_row = prev_rows.iloc[0] if has_prev else None

    target_cols = block_cols if selected_block_ov == "Tất cả khối thi" else [selected_block_ov]
    cur_mean = float(np.nanmean([cur_row[c] for c in target_cols]))
    prev_mean = float(np.nanmean([prev_row[c] for c in target_cols])) if has_prev else np.nan
    diff_mean = cur_mean - prev_mean if (has_prev and not np.isnan(prev_mean)) else np.nan

    top_col = max(target_cols, key=lambda c: cur_row[c] if pd.notna(cur_row[c]) else -1)
    low_col = min(target_cols, key=lambda c: cur_row[c] if pd.notna(cur_row[c]) else 999)
    rec_count = int(cur_row["SoBanGhi"]) if "SoBanGhi" in cur_row else 0

    k1, k2, k3, k4 = st.columns(4)
    delta_html = (
        f'<span class="kpi-delta-pos">+{diff_mean:.2f} điểm so với {selected_year - 1}</span>'
        if pd.notna(diff_mean) and diff_mean >= 0
        else (
            f'<span class="kpi-delta-neg">{diff_mean:.2f} điểm so với {selected_year - 1}</span>'
            if pd.notna(diff_mean)
            else '<span class="kpi-delta-neu">Năm đầu chuỗi dữ liệu</span>'
        )
    )

    with k1:
        st.markdown(
            f"""<div class="kpi-card">
                <div class="kpi-label">Điểm TB năm {selected_year}</div>
                <div class="kpi-value">{cur_mean:.2f}</div>
                {delta_html}
            </div>""",
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""<div class="kpi-card">
                <div class="kpi-label">Khối có điểm TB cao nhất</div>
                <div class="kpi-value">{top_col}</div>
                <span class="kpi-delta-pos">Đạt {cur_row[top_col]:.2f} điểm</span>
            </div>""",
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""<div class="kpi-card">
                <div class="kpi-label">Khối có điểm TB thấp nhất</div>
                <div class="kpi-value">{low_col}</div>
                <span class="kpi-delta-neu">Đạt {cur_row[low_col]:.2f} điểm</span>
            </div>""",
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""<div class="kpi-card">
                <div class="kpi-label">Bản ghi năm {selected_year}</div>
                <div class="kpi-value">{rec_count:,}</div>
                <span class="kpi-delta-neu">Tổng {len(block_cols)} khối theo dõi</span>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    left_ch, right_ch = st.columns([1.65, 1])

    with left_ch:
        st.markdown('<div class="ui-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Biến động điểm trung bình qua các năm</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="section-desc">Chuỗi dữ liệu từ {years_sorted[0]} đến {selected_year} · {len(target_cols)} khối</div>',
            unsafe_allow_html=True,
        )

        df_plot = df_hist_ov[df_hist_ov[year_col] <= selected_year]
        fig, ax = plt.subplots(figsize=(7.6, 3.6))
        for col in target_cols:
            line = ax.plot(df_plot[year_col], df_plot[col], marker="o", linewidth=1.9, label=col)[0]
            ax.scatter(
                [selected_year],
                [cur_row[col]],
                s=55,
                color=line.get_color(),
                edgecolors="white",
                linewidths=1.2,
                zorder=5,
            )

        ax.set_xticks(years_sorted)
        ax.set_xlim(years_sorted[0] - 0.3, years_sorted[-1] + 0.3)
        ax.axvline(selected_year, color="#94A3B8", linestyle=":", linewidth=1.2, alpha=0.8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=8, ncol=min(4, max(1, len(target_cols))))
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    with right_ch:
        st.markdown('<div class="ui-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Tương quan điểm TB các khối</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="section-desc">Xếp hạng tương đối năm {selected_year}</div>', unsafe_allow_html=True)

        scores_yr = {c: float(cur_row[c]) for c in block_cols if pd.notna(cur_row[c])}
        max_sc = max(scores_yr.values()) if scores_yr else 30.0
        for col, sc in sorted(scores_yr.items(), key=lambda x: x[1], reverse=True):
            pct = max(5.0, min(100.0, (sc / max_sc) * 100.0))
            st.markdown(
                f"""<div class="bar-row">
                    <div class="bar-header"><span><b>{format_block_name(col)}</b></span><span><b>{sc:.2f}</b></span></div>
                    <div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;"></div></div>
                </div>""",
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    # Bảng tổng hợp theo năm
    st.markdown('<div class="ui-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Bảng điểm trung bình các khối thi theo năm</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-desc">Năm đang chọn: {selected_year} · Toàn bộ chuỗi 2018–2025</div>', unsafe_allow_html=True)
    display_df = df_hist_ov[[year_col] + block_cols].copy()
    for c in block_cols:
        display_df[c] = display_df[c].round(2)
    st.dataframe(display_df, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ==============================================================================
# TRANG 02 · PHÂN TÍCH XU HƯỚNG
# ==============================================================================
elif page == "02 · Phân tích xu hướng":
    render_header(
        "EduTrend / Xu hướng",
        "Phân tích xu hướng",
        "Khám phá sự dịch chuyển điểm trung bình và mức độ biến động của các khối thi qua từng giai đoạn.",
    )

    years_sorted = sorted(df_hist[year_col].dropna().astype(int).unique().tolist())
    df_hist_sorted = df_hist.copy()
    df_hist_sorted[year_col] = df_hist_sorted[year_col].astype(int)
    df_hist_sorted = df_hist_sorted.sort_values(year_col).reset_index(drop=True)

    g1, g2, g3, g4 = st.columns([2.0, 2.2, 1.3, 1.0])
    with g1:
        yr_range = st.select_slider(
            "Giai đoạn phân tích",
            options=years_sorted,
            value=(years_sorted[0], years_sorted[-1]),
        )
    with g2:
        selected_blocks_tr = st.multiselect(
            "Chọn khối thi so sánh",
            options=block_cols,
            default=block_cols[: min(3, len(block_cols))],
            format_func=format_block_name,
        )
    with g3:
        compare_mode = st.selectbox(
            "Mốc đối chiếu",
            options=["Đầu kỳ vs Cuối kỳ", "Từng năm vs Năm cuối"],
            index=0,
        )
    with g4:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        st.button("Áp dụng", type="primary", use_container_width=True, key="btn_apply_tr")

    active_blocks = selected_blocks_tr if selected_blocks_tr else block_cols
    sub_df = df_hist_sorted[
        (df_hist_sorted[year_col] >= yr_range[0]) & (df_hist_sorted[year_col] <= yr_range[1])
    ].reset_index(drop=True)

    # Nếu chọn "Từng năm vs Năm cuối", dùng năm cuối của giai đoạn (mặc định 2025 nếu chọn toàn bộ) làm mốc chuẩn
    ref_year = int(sub_df[year_col].iloc[-1])
    ref_row = sub_df.iloc[-1]

    # Tính biến động đầu kỳ -> cuối kỳ (hoặc so với mốc năm cuối)
    changes = {}
    for col in active_blocks:
        v_start = sub_df.iloc[0][col]
        v_end = sub_df.iloc[-1][col]
        if pd.notna(v_start) and pd.notna(v_end):
            changes[col] = float(v_end - v_start)

    top_gain_col = max(changes, key=changes.get) if changes else active_blocks[0]
    top_gain_val = changes.get(top_gain_col, 0.0)
    top_level_col = max(
        active_blocks,
        key=lambda c: float(ref_row[c]) if pd.notna(ref_row[c]) else -1.0,
    )
    span_years = int(yr_range[1] - yr_range[0]) + 1

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f"""<div class="kpi-card">
                <div class="kpi-label">Khối nổi bật cuối kỳ ({ref_year})</div>
                <div class="kpi-value">{top_level_col}</div>
                <span class="kpi-delta-pos">TB {float(ref_row[top_level_col]):.2f} điểm</span>
            </div>""",
            unsafe_allow_html=True,
        )
    with m2:
        sign_str = "+" if top_gain_val >= 0 else ""
        cls_str = "kpi-delta-pos" if top_gain_val >= 0 else "kpi-delta-neg"
        st.markdown(
            f"""<div class="kpi-card">
                <div class="kpi-label">Biến động mạnh nhất</div>
                <div class="kpi-value">{sign_str}{top_gain_val:.2f}</div>
                <span class="{cls_str}">{top_gain_col} ({yr_range[0]}–{yr_range[1]})</span>
            </div>""",
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f"""<div class="kpi-card">
                <div class="kpi-label">Số khối đang phân tích</div>
                <div class="kpi-value">{len(active_blocks)}</div>
                <span class="kpi-delta-neu">Trên tổng {len(block_cols)} khối</span>
            </div>""",
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f"""<div class="kpi-card">
                <div class="kpi-label">Giai đoạn phân tích</div>
                <div class="kpi-value">{span_years} năm</div>
                <span class="kpi-delta-neu">Từ {yr_range[0]} đến {yr_range[1]}</span>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    c_left, c_right = st.columns([1.65, 1])

    with c_left:
        st.markdown('<div class="ui-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Xu hướng điểm trung bình theo khối thi</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="section-desc">Giai đoạn {yr_range[0]}–{yr_range[1]}</div>', unsafe_allow_html=True)

        fig, ax = plt.subplots(figsize=(7.2, 3.2))
        for col in active_blocks:
            ax.plot(sub_df[year_col], sub_df[col], marker="o", linewidth=2, label=format_block_name(col))
        ax.set_xticks(sub_df[year_col])
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=8.5)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    with c_right:
        st.markdown('<div class="ui-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">So sánh mức điểm cuối giai đoạn</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="section-desc">Cập nhật năm {ref_year}</div>', unsafe_allow_html=True)

        last_scores = {c: float(ref_row[c]) for c in active_blocks if pd.notna(ref_row[c])}
        max_last = max(last_scores.values()) if last_scores else 30.0
        for col, sc in sorted(last_scores.items(), key=lambda x: x[1], reverse=True):
            pct = max(5.0, min(100.0, (sc / max_last) * 100.0))
            st.markdown(
                f"""<div class="bar-row">
                    <div class="bar-header"><span><b>{format_block_name(col)}</b></span><span><b>{sc:.2f}</b></span></div>
                    <div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;"></div></div>
                </div>""",
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    b_left, b_right = st.columns([1.45, 1])
    with b_left:
        st.markdown('<div class="ui-card">', unsafe_allow_html=True)
        if compare_mode == "Đầu kỳ vs Cuối kỳ":
            st.markdown('<div class="section-title">Sự dịch chuyển điểm qua các năm</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="section-desc">So sánh điểm trung bình đầu kỳ ({yr_range[0]}) và cuối kỳ ({yr_range[1]})</div>',
                unsafe_allow_html=True,
            )
            shift_rows = []
            for col in active_blocks:
                s_val = float(sub_df.iloc[0][col])
                e_val = float(sub_df.iloc[-1][col])
                d_val = e_val - s_val
                shift_rows.append({
                    "Khối thi": format_block_name(col),
                    f"Năm {yr_range[0]}": round(s_val, 2),
                    f"Năm {yr_range[1]}": round(e_val, 2),
                    "Thay đổi": f"{'+' if d_val >= 0 else ''}{d_val:.2f}",
                })
            st.dataframe(pd.DataFrame(shift_rows), use_container_width=True, hide_index=True)
        else:
            st.markdown('<div class="section-title">So sánh từng năm với năm cuối</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="section-desc">Chọn năm (2018–2024) để đối chiếu với năm {ref_year} và xem biến động từng năm</div>',
                unsafe_allow_html=True,
            )
            candidate_years = [y for y in sub_df[year_col].tolist() if y < ref_year]
            if candidate_years:
                target_cmp_yr = st.selectbox(
                    "Chọn năm cần so sánh với năm cuối",
                    options=candidate_years,
                    index=0,
                    key="sel_cmp_yr",
                )
                row_cmp = sub_df[sub_df[year_col] == target_cmp_yr].iloc[0]

                cmp_rows = []
                for col in active_blocks:
                    v_cmp = float(row_cmp[col])
                    v_ref = float(ref_row[col])
                    diff_ref = v_ref - v_cmp
                    cmp_rows.append({
                        "Khối thi": format_block_name(col),
                        f"Năm {target_cmp_yr}": round(v_cmp, 2),
                        f"Năm {ref_year}": round(v_ref, 2),
                        f"Chênh lệch ({ref_year} - {target_cmp_yr})": f"{'+' if diff_ref >= 0 else ''}{diff_ref:.2f}",
                    })
                st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True, hide_index=True)

                # Bảng phụ: Thay đổi từng năm liên tiếp trong giai đoạn đang chọn
                st.markdown(
                    '<div class="section-desc" style="margin-top:10px;">Thay đổi điểm trung bình qua từng năm liên tiếp</div>',
                    unsafe_allow_html=True,
                )
                yoy_rows = []
                for i in range(1, len(sub_df)):
                    prev_y = int(sub_df.iloc[i - 1][year_col])
                    curr_y = int(sub_df.iloc[i][year_col])
                    item = {"Giai đoạn năm": f"{prev_y} → {curr_y}"}
                    for col in active_blocks:
                        d_yoy = float(sub_df.iloc[i][col]) - float(sub_df.iloc[i - 1][col])
                        item[col] = f"{'+' if d_yoy >= 0 else ''}{d_yoy:.2f}"
                    yoy_rows.append(item)
                st.dataframe(pd.DataFrame(yoy_rows), use_container_width=True, hide_index=True)
            else:
                st.info("Cần chọn giai đoạn có ít nhất 2 năm trở lên để so sánh với năm cuối.")
        st.markdown("</div>", unsafe_allow_html=True)

    with b_right:
        st.markdown('<div class="ui-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Điểm đáng chú ý</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div style="font-size:13px; font-weight:700; color:#1D63ED; margin-bottom:4px;">01 · Biến động nổi bật ({top_gain_col})</div>
            <div style="font-size:12.5px; color:#374151; margin-bottom:12px;">
                Trong giai đoạn {yr_range[0]}–{yr_range[1]}, {format_block_name(top_gain_col)} có mức thay đổi <b>{"+" if top_gain_val >= 0 else ""}{top_gain_val:.2f} điểm</b>.
            </div>
            <div style="font-size:13px; font-weight:700; color:#0F172A; margin-bottom:4px;">02 · Mặt bằng điểm cuối kỳ</div>
            <div style="font-size:12.5px; color:#374151;">
                {format_block_name(top_level_col)} đạt mức trung bình cao nhất trong nhóm được chọn ở năm {ref_year} ({float(ref_row[top_level_col]):.2f} điểm).
            </div>
            <div class="note-box">
                <b>LƯU Ý PHÂN TÍCH:</b> Số liệu phản ánh biến động điểm số các khối thi từ dữ liệu lịch sử, không phải dữ liệu nguyện vọng đăng ký từng thí sinh.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)


# ==============================================================================
# TRANG 03 · DỰ BÁO TUYỂN SINH (2026–2028)
# ==============================================================================
else:
    render_header(
        "EduTrend / Dự báo",
        "Dự báo tuyển sinh",
        "Ước tính xu hướng điểm trung bình các khối thi giai đoạn 2026–2028 bằng mô hình Hồi quy tuyến tính.",
    )

    p1, p2, p3 = st.columns([2.5, 2, 1])
    with p1:
        target_block = st.selectbox(
            "Khối thi dự báo",
            options=block_cols,
            format_func=format_block_name,
            key="fc_block_select",
        )
    with p2:
        horizon_opt = st.selectbox(
            "Giai đoạn dự báo",
            options=["2026 – 2028", "2026 – 2027"],
            index=0,
            key="fc_horizon_select",
        )
    with p3:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        run_fc = st.button("Chạy dự báo", type="primary", use_container_width=True, key="btn_run_fc")

    fc_years = [2026, 2027, 2028] if horizon_opt == "2026 – 2028" else [2026, 2027]

    # Chuẩn hóa dữ liệu lịch sử theo năm tăng dần & loại bỏ giá trị ngoại lai bất thường
    df_hist_clean = df_hist[[year_col, target_block]].dropna().copy()
    df_hist_clean[year_col] = pd.to_numeric(df_hist_clean[year_col], errors="coerce")
    df_hist_clean = df_hist_clean.dropna(subset=[year_col])
    df_hist_clean[year_col] = df_hist_clean[year_col].astype(int)
    df_hist_clean.loc[df_hist_clean[year_col] < 100, year_col] += 2000
    df_hist_clean = df_hist_clean.sort_values(year_col).reset_index(drop=True)

    last_hist_yr = int(df_hist_clean[year_col].max())
    base_val = float(df_hist_clean[df_hist_clean[year_col] == last_hist_yr][target_block].iloc[0])

    # Lấy dữ liệu dự báo từ df_future nếu có, đồng thời kiểm tra tính hợp lệ
    sub_fc = df_future[df_future[year_col].isin(fc_years)][[year_col, target_block]].dropna().copy()
    sub_fc[year_col] = sub_fc[year_col].astype(int)
    sub_fc = sub_fc.sort_values(year_col).reset_index(drop=True)

    # Nếu thiếu năm hoặc giá trị dự báo bị vọt bất thường (> 40 với thang điểm khối), tự fit lại trực tiếp
    need_refit = (
        len(sub_fc) != len(fc_years)
        or sub_fc[target_block].max() > 40
        or sub_fc[target_block].min() < 0
    )
    if need_refit and len(df_hist_clean) >= 2:
        x_tr = df_hist_clean[year_col].astype(float).values.reshape(-1, 1)
        y_tr = df_hist_clean[target_block].astype(float).values
        lr_model = LinearRegression()
        lr_model.fit(x_tr, y_tr)
        x_te = np.array(fc_years, dtype=float).reshape(-1, 1)
        y_te = lr_model.predict(x_te)
        sub_fc = pd.DataFrame({year_col: fc_years, target_block: y_te})
        model_meta[target_block] = {
            "beta0": float(lr_model.intercept_),
            "beta1": float(lr_model.coef_[0]),
            "r2": float(lr_model.score(x_tr, y_tr)) if len(df_hist_clean) >= 3 else np.nan,
        }

    # 4 thẻ KPI dự báo
    cards_fc = st.columns(4)
    for idx, yr in enumerate(fc_years):
        row_yr = sub_fc[sub_fc[year_col] == yr]
        val_yr = float(row_yr[target_block].iloc[0]) if len(row_yr) > 0 else np.nan
        diff_base = val_yr - base_val if pd.notna(val_yr) else np.nan
        d_cls = "kpi-delta-pos" if pd.notna(diff_base) and diff_base >= 0 else "kpi-delta-neg"
        d_sgn = "+" if pd.notna(diff_base) and diff_base >= 0 else ""
        delta_txt = f"{d_sgn}{diff_base:.2f} so với {last_hist_yr}" if pd.notna(diff_base) else "Không đủ dữ liệu"

        with cards_fc[idx]:
            st.markdown(
                f"""<div class="kpi-card">
                    <div class="kpi-label">Dự báo năm {yr}</div>
                    <div class="kpi-value">{val_yr:.2f}</div>
                    <span class="{d_cls}">{delta_txt}</span>
                </div>""",
                unsafe_allow_html=True,
            )

    with cards_fc[3]:
        st.markdown(
            """<div class="kpi-card">
                <div class="kpi-label">Mô hình dự báo</div>
                <div class="kpi-value" style="font-size:20px;">Linear Regression</div>
                <span class="kpi-delta-neu">Huấn luyện trên dữ liệu lịch sử</span>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    f_left, f_right = st.columns([1.65, 1])

    with f_left:
        st.markdown('<div class="ui-card">', unsafe_allow_html=True)
        st.markdown(
            f'<div class="section-title">Dự báo điểm trung bình {target_block} đến năm {max(fc_years)}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="section-desc">Đường nét liền: dữ liệu lịch sử · Đường nét đứt: ngoại suy hồi quy tuyến tính</div>',
            unsafe_allow_html=True,
        )

        fig, ax = plt.subplots(figsize=(9.5, 3.6))
        hist_x = df_hist_clean[year_col].astype(int).values
        hist_y = df_hist_clean[target_block].astype(float).values
        fut_x = sub_fc[year_col].astype(int).values
        fut_y = sub_fc[target_block].astype(float).values

        ax.plot(hist_x, hist_y, marker="o", markersize=5.5, linewidth=2.2, color="#059669", label=f"Lịch sử {hist_x[0]}–{hist_x[-1]}")

        if len(hist_x) > 0 and len(fut_x) > 0:
            conn_x = np.concatenate([[hist_x[-1]], fut_x])
            conn_y = np.concatenate([[hist_y[-1]], fut_y])
            ax.plot(
                conn_x,
                conn_y,
                marker="o",
                markersize=5.5,
                linestyle="--",
                linewidth=2.2,
                color="#1D63ED",
                label=f"Dự báo {horizon_opt}",
            )
            ax.axvspan(hist_x[-1] + 0.35, fut_x[-1] + 0.35, color="#EFF6FF", alpha=0.85, label="Vùng dự báo")

        all_x = np.unique(np.concatenate([hist_x, fut_x]).astype(int))
        ax.set_xticks(all_x)
        ax.set_xticklabels([str(int(x)) for x in all_x], fontsize=8.5)
        ax.set_xlim(all_x[0] - 0.5, all_x[-1] + 0.5)

        all_y = np.concatenate([hist_y, fut_y])
        if len(all_y) > 0:
            y_min, y_max = float(np.min(all_y)), float(np.max(all_y))
            pad = max(0.5, (y_max - y_min) * 0.15)
            ax.set_ylim(max(0.0, y_min - pad), y_max + pad)

        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=8.5, loc="best")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    with f_right:
        st.markdown('<div class="ui-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Thiết lập mô hình</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-desc">Tham số ngoại suy tuyến tính</div>', unsafe_allow_html=True)

        meta = model_meta.get(target_block, {"beta0": 0.0, "beta1": 0.0, "r2": np.nan})
        r2_str = f"{meta['r2']:.4f}" if pd.notna(meta.get("r2", np.nan)) else "N/A"
        st.markdown(
            f"""
            <div style="font-size:12.5px; line-height:1.85; color:#1F2937;">
                <div style="display:flex; justify-content:space-between;"><span>Thuật toán</span><b>Linear Regression</b></div>
                <div style="display:flex; justify-content:space-between;"><span>Biến đầu vào (X)</span><b>Năm tuyển sinh</b></div>
                <div style="display:flex; justify-content:space-between;"><span>Biến mục tiêu (y)</span><b>Điểm TB {target_block}</b></div>
                <div style="display:flex; justify-content:space-between;"><span>Hệ số chặn (β₀)</span><b>{meta.get('beta0', 0.0):.4f}</b></div>
                <div style="display:flex; justify-content:space-between;"><span>Hệ số góc (β₁)</span><b>{meta.get('beta1', 0.0):+.4f} / năm</b></div>
                <div style="display:flex; justify-content:space-between;"><span>Hệ số R² (lịch sử)</span><b>{r2_str}</b></div>
            </div>
            <div class="note-box">
                <b>y = β₀ + β₁ × năm</b><br/>
                Ngoại suy xu hướng tuyến tính từ chuỗi dữ liệu lịch sử cho giai đoạn {horizon_opt}.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    t_left, t_right = st.columns([1.45, 1])
    with t_left:
        st.markdown('<div class="ui-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Kết quả dự báo chi tiết</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="section-desc">Mốc so sánh: điểm trung bình {target_block} năm {last_hist_yr} là {base_val:.2f}</div>',
            unsafe_allow_html=True,
        )

        rows_fc_tbl = [
            {
                "Năm": last_hist_yr,
                f"Điểm TB ({target_block})": round(base_val, 2),
                f"So với {last_hist_yr}": "—",
                "Loại dữ liệu": "Lịch sử",
            }
        ]
        for _, r in sub_fc.iterrows():
            v = float(r[target_block])
            d = v - base_val
            rows_fc_tbl.append(
                {
                    "Năm": int(r[year_col]),
                    f"Điểm TB ({target_block})": round(v, 2),
                    f"So với {last_hist_yr}": f"{'+' if d >= 0 else ''}{d:.2f}",
                    "Loại dữ liệu": "Dự báo",
                }
            )

        st.dataframe(pd.DataFrame(rows_fc_tbl), use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with t_right:
        st.markdown('<div class="ui-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Đọc kết quả đúng cách</div>', unsafe_allow_html=True)
        end_fc_val = float(sub_fc.iloc[-1][target_block]) if len(sub_fc) > 0 else base_val
        st.markdown(
            f"""
            <div style="font-size:13px; font-weight:700; color:#1D63ED; margin-bottom:4px;">Xu hướng ngoại suy {horizon_opt}</div>
            <div style="font-size:12.5px; color:#374151;">
                Điểm trung bình dự kiến của <b>{target_block}</b> đạt <b>{end_fc_val:.2f}</b> vào năm <b>{max(fc_years)}</b> nếu xu hướng tuyến tính hiện tại tiếp diễn.
            </div>
            <div class="warn-box">
                <b>GIỚI HẠN DỰ BÁO</b><br/>
                Hồi quy tuyến tính chỉ phản ánh xu hướng tuyến tính quá khứ; chưa bao gồm các thay đổi đột ngột về đề thi, thang điểm hoặc quy chế tuyển sinh.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    """
    <div style="display:flex; justify-content:space-between; font-size:11.5px; color:#6B7280; padding: 10px 4px 20px 4px;">
        <span>EduTrend · Phân tích & dự báo dữ liệu tuyển sinh</span>
        <span>Hỗ trợ trực quan hóa cho báo cáo đồ án tốt nghiệp</span>
    </div>
    """,
    unsafe_allow_html=True,
)