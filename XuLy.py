import pandas as pd  # type: ignore

file_path = "du_lieu_diem_thi_2016-2025.txt"

print("Đang đọc dữ liệu, vui lòng đợi trong giây lát...")
df = pd.read_csv(file_path, sep=",", encoding="utf-8", low_memory=False)

print(f"Tổng số dòng ban đầu: {len(df):,}")


# Hàm chuẩn hóa cột Nam về dạng số nguyên năm (ví dụ: '18' hoặc 18 thành 2018)
def clean_year(val):
  if pd.isna(val):
    return None
  val_str = str(val).strip()
  # Lấy phần đầu nếu có dạng '20-2' hoặc tương tự
  val_str = val_str.split("-")[0]

  try:
    num = int(float(val_str))
    # Nếu năm lưu dạng 2 chữ số (18, 19, 20, 21, 22, 23, 24, 25)
    if 18 <= num <= 25:
      return 2000 + num
    # Nếu năm lưu dạng 4 chữ số đầy đủ (2018, 2019,...)
    elif 2018 <= num <= 2025:
      return num
  except ValueError:
    pass
  return None


# Áp dụng chuẩn hóa cột Nam
print("Đang chuẩn hóa cột năm...")
df["Nam_Chuan"] = df["Nam"].apply(clean_year)

# Lọc giai đoạn từ 2018 đến 2025
df_filtered = df[
    (df["Nam_Chuan"] >= 2018) & (df["Nam_Chuan"] <= 2025)
].copy()

print(f"Tổng số dòng sau khi lọc từ năm 2018-2025: {len(df_filtered):,}")

# Xử lý giá trị khuyết thiếu cho các cột điểm số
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
for col in score_cols:
    if col in df_filtered.columns:
        df_filtered[col] = df_filtered[col].fillna(0)

# Xuất file dữ liệu sạch
output_file = "dulieu_tuyensinh_2018_2025_sach.csv"
df_filtered.to_csv(output_file, index=False, encoding="utf-8-sig")

print(
    f"\nĐã làm sạch và lưu thành công file mới: '{output_file}' sẵn sàng đưa vào mô hình!"
)