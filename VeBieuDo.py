import matplotlib.pyplot as plt  # type: ignore
import pandas as pd  # type: ignore

# Đọc file thống kê xu hướng theo năm đã xuất ở Tuần 1
file_trend = "thong_ke_xu_huong_theo_nam.csv"
print("Đang đọc dữ liệu thống kê để vẽ biểu đồ...")
df_trend = pd.read_csv(file_trend)

# Thiết lập kích thước biểu đồ
plt.figure(figsize=(12, 7))

# Lọc các cột điểm (bỏ cột Nam_Chuan ra)
score_columns = [col for col in df_trend.columns if col != "Nam_Chuan"]

# Vẽ đường xu hướng cho từng môn/cột điểm
for col in score_columns:
  plt.plot(
      df_trend["Nam_Chuan"],
      df_trend[col],
      marker="o",
      linewidth=2,
      label=f"Môn {col}",
  )

# Trang trí tiêu đề và nhãn
plt.title(
    "Biểu đồ xu hướng điểm trung bình các môn qua các năm (2018-2025)",
    fontsize=14,
    fontweight="bold",
)
plt.xlabel("Năm", fontsize=12)
plt.ylabel("Điểm trung bình", fontsize=12)
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.grid(True, linestyle="--", alpha=0.7)
plt.tight_layout()

# Lưu biểu đồ thành file ảnh
output_chart = "bieu_do_xu_huong_diem.png"
plt.savefig(output_chart, dpi=300)
print(f"Đã vẽ và lưu thành công biểu đồ vào file: '{output_chart}'")

# Hiển thị biểu đồ lên màn hình (nếu bạn muốn xem trực tiếp)
plt.show()