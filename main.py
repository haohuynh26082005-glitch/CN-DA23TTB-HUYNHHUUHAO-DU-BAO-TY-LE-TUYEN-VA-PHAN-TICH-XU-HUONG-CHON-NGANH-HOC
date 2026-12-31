import subprocess
import sys

python_env = sys.executable

print("--- BẮT ĐẦU CHẠY TOÀN BỘ QUY TRÌNH PHÂN TÍCH ---")

print("\n[1/3] Đang chạy XuLy.py...")
subprocess.run([python_env, "XuLy.py"])

print("\n[2/3] Đang chạy PhanTich.py...")
subprocess.run([python_env, "PhanTich.py"])

print("\n[3/3] Đang chạy VeBieuDo.py...")
subprocess.run([python_env, "VeBieuDo.py"])

print("\n🎉 HOÀN TẤT TẤT CẢ CÁC BƯỚC XỬ LÝ!")