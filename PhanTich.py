import pandas as pd  # type: ignore

# Đọc file dữ liệu sạch đã làm ở bước 1
file_path = "dulieu_tuyensinh_2018_2025_sach.csv"

print("Đang đọc file dữ liệu sạch để phân tích...")
df = pd.read_csv(file_path, low_memory=False)

# Danh sách các môn thi
score_cols = [
    "Toan",
    "NguVan",
    "VatLy",
    "HoaHoc",
    "SinhHoc",
    "LichSu",
    "DiaLy",
    "GDCD",
    "NgoaiNgu",
]
existing_score_cols = [col for col in score_cols if col in df.columns]

# Thống kê điểm trung bình các môn theo từng năm (2018 - 2025)
print("\n--- ĐIỂM TRUNG BÌNH CÁC MÔN QUA CÁC NĂM (2018-2025) ---")
trend_by_year = df.groupby("Nam_Chuan")[existing_score_cols].mean()
print(trend_by_year.round(2))

# Xuất bảng thống kê này ra file CSV để làm tài liệu đưa vào báo cáo đồ án hoặc vẽ biểu đồ Power BI
output_trend = "thong_ke_xu_huong_theo_nam.csv"
trend_by_year.to_csv(output_trend, encoding="utf-8-sig")
print(f"\nĐã lưu bảng thống kê xu hướng ra file: '{output_trend}' thành công!")