import streamlit as st  # type: ignore
import pandas as pd  # type: ignore
import matplotlib.pyplot as plt  # type: ignore

st.set_page_config(
    page_title="Capstone Project - Đại học Trà Vinh",
    page_icon="🎓",
    layout="wide"
)

# --- MENU SIDEBAR ĐÚNG 2 NHIỆM VỤ CỦA ĐỀ TÀI ---
st.sidebar.title("🧭 Đề Tài Tốt Nghiệp")
st.sidebar.markdown("*Dự báo tỷ lệ tuyển sinh và phân tích xu hướng chọn ngành học*")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Chọn chức năng:", 
    [
        "📊 1. Phân Tích & Dự Báo Xu Hướng Chọn Ngành", 
        "🔮 2. Dự Báo Tỷ Lệ Tuyển Sinh (3 Năm Tới)"
    ]
)

# ==========================================
# TRANG 1: PHÂN TÍCH & DỰ BÁO XU HƯỚNG CHỌN NGÀNH (2018 - 2028)
# ==========================================
if page == "📊 1. Phân Tích & Dự Báo Xu Hướng Chọn Ngành":
    st.title("📊 Phân Tích & Dự Báo Xu Hướng Chọn Ngành Học (2018 - 2028)")
    st.markdown("Khảo sát dữ liệu lịch sử và ứng dụng Machine Learning để **dự báo xu hướng chọn khối/ngành trong 3 năm tới (2026–2028)**.")
    st.markdown("---")

    @st.cache_data
    def load_data():
        df = pd.read_csv("dulieu_tuyensinh_2018_2025_sach.csv", low_memory=False)
        return df

    df = load_data()
    col_nam = "Nam_Chuan" if "Nam_Chuan" in df.columns else "Nam"

    st.sidebar.header("🔍 Bộ Lọc Ngành")
    danh_sach_khoi = ["KhoiA", "KhoiA1", "KhoiB", "KhoiC", "KhoiD", "KHTN", "KHXH", "KhoiA02", "KhoiC01", "KhoiD07"]
    available_khoi = [col for col in danh_sach_khoi if col in df.columns]
    chon_khoi = st.sidebar.selectbox("Chọn khối/ngành khảo sát:", available_khoi)

    # Thống kê tổng quan
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="Tổng quy mô dữ liệu", value=f"{len(df):,} dòng".replace(",", "."))
    with col2:
        st.metric(label="Khối ngành đang chọn", value=chon_khoi)
    with col3:
        st.metric(label="Tầm nhìn dự báo", value="Đến năm 2028 (+3 năm)")

    st.divider()

    # Biểu đồ kết hợp lịch sử và dự báo 3 năm tới cho ngành chọn
    st.subheader(f"📈 Biểu đồ xu hướng & Dự báo 3 năm tới của khối {chon_khoi} (2018 - 2028)")

    try:
        df_ts_nganh = df.groupby(col_nam)[chon_khoi].mean().reset_index().sort_values(by=col_nam)
        df_db_nganh = pd.read_csv("ket_qua_du_bao_xu_huong_nganh.csv")

        fig, ax = plt.subplots(figsize=(10, 5))
        # Dữ liệu lịch sử thực tế
        ax.plot(df_ts_nganh[col_nam], df_ts_nganh[chon_khoi], marker='o', color='royalblue', linewidth=2.5, label=f'Thực tế (2018-2025)')
        
        # Dữ liệu dự báo 3 năm tới
        if chon_khoi in df_db_nganh.columns:
            ax.plot(df_db_nganh['Nam'], df_db_nganh[chon_khoi], marker='s', linestyle='--', color='darkorange', linewidth=2.5, label=f'Dự báo 3 năm tới (2026-2028)')

        ax.set_title(f"Sự dịch chuyển xu hướng chọn khối {chon_khoi} (2018 - 2028)", fontsize=14, fontweight='bold')
        ax.set_xlabel("Năm", fontsize=12)
        ax.set_ylabel("Điểm/Chỉ số đại diện quan tâm", fontsize=12)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(fontsize=11)

        st.pyplot(fig)

        with st.expander("📄 Xem bảng số liệu dự báo chi tiết xu hướng ngành (2026-2028)"):
            st.dataframe(df_db_nganh[['Nam', chon_khoi]], use_container_width=True)

    except FileNotFoundError:
        st.warning("⚠️ Chưa tìm thấy file dự báo xu hướng ngành. Hãy chắc chắn bạn đã chạy lệnh `python DuBao.py`!")

# ==========================================
# TRANG 2: DỰ BÁO TỶ LỆ TUYỂN SINH (3 NĂM TỚI)
# ==========================================
elif page == "🔮 2. Dự Báo Tỷ Lệ Tuyển Sinh (3 Năm Tới)":
    st.title("🔮 Dự Báo Tỷ Lệ Tuyển Sinh & Biến Động Tương Lai (2026 - 2028)")
    st.markdown("Ứng dụng mô hình **Hồi quy tuyến tính** phân tích dữ liệu lịch sử để dự báo tỷ lệ/chỉ số tuyển sinh cho **3 năm tiếp theo (2026, 2027, 2028)**.")
    st.markdown("---")

    try:
        df_db_ts = pd.read_csv('ket_qua_du_bao_tuyen_sinh.csv')
        df_lich_su = pd.read_csv('thong_ke_xu_huong_theo_nam.csv')

        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📋 Bảng Dự Báo Tỷ Lệ Tuyển Sinh (3 Năm Tới)")
            st.dataframe(df_db_ts, use_container_width=True)
            st.info("💡 Bảng trên thể hiện giá trị dự báo cụ thể cho từng năm 2026, 2027 và 2028.")

        with col2:
            st.subheader("🎯 Đánh Giá Mô Hình")
            st.success("Mô hình học máy đã thiết lập thành công khoảng thời gian dự báo 3 năm tới phục vụ công tác hoạch định chiến lược.")

        st.markdown("---")
        st.subheader("📈 Biểu Đồ Trực Quan Hóa Tỷ Lệ Tuyển Sinh (2018 - 2028)")

        fig, ax = plt.subplots(figsize=(10, 5))
        if 'Nam_Chuan' in df_lich_su.columns and 'Toan' in df_lich_su.columns:
            ax.plot(df_lich_su['Nam_Chuan'], df_lich_su['Toan'], marker='o', label='Thực tế lịch sử (2018-2025)', color='tab:blue', linewidth=2.5)
        
        ax.plot(df_db_ts['Nam'], df_db_ts['Chi_So_Tuyen_Sinh_DuBao'], marker='s', linestyle='--', label='Dự báo 3 năm tới (2026-2028)', color='crimson', linewidth=2.5)
        
        ax.set_xlabel("Năm", fontsize=12)
        ax.set_ylabel("Chỉ số tỷ lệ tuyển sinh", fontsize=12)
        ax.set_title("Biểu đồ Dự báo Tỷ lệ Tuyển sinh Giai đoạn 2018-2028", fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, linestyle=":", alpha=0.7)
        
        st.pyplot(fig)

    except FileNotFoundError:
        st.warning("⚠️ Chưa tìm thấy file `ket_qua_du_bao_tuyen_sinh.csv`.")
        st.info("💡 **Cách khắc phục:** Hãy chạy lại file `DuBao.py` trên Terminal!")