import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# ==========================================
# BƯỚC 1: KHỞI TẠO BIẾN ĐẦU VÀO VÀ ĐẦU RA
# ==========================================
# Antecedent (Đầu vào): Sử dụng thang điểm 0-100% để dễ hình dung
mat_do = ctrl.Antecedent(np.arange(0, 101, 1), 'mat_do')           # Mật độ đơn hàng
tai_trong = ctrl.Antecedent(np.arange(0, 101, 1), 'tai_trong')     # Tải trọng hiện tại của tài xế
giao_thong = ctrl.Antecedent(np.arange(0, 101, 1), 'giao_thong')   # Mức độ tắc nghẽn giao thông

# Consequent (Đầu ra): Quyết định số lượng đơn hàng cần gom (từ 1 đến 10 đơn)
so_don = ctrl.Consequent(np.arange(1, 11, 1), 'so_don')

# ==========================================
# BƯỚC 2: XÂY DỰNG CÁC TẬP MỜ (MEMBERSHIP FUNCTIONS)
# ==========================================
# Sử dụng automf để tự động chia 3 mức độ: Thấp (poor), Trung bình (average), Cao (good)
# Ta đổi tên lại cho đúng với giáo trình
mat_do.automf(names=['thap', 'trung_binh', 'cao'])
tai_trong.automf(names=['thap', 'trung_binh', 'cao'])
giao_thong.automf(names=['thap', 'trung_binh', 'cao'])

# Tự định nghĩa hàm liên thuộc (Triangular - trimf) cho đầu ra (Số lượng đơn)
so_don['it'] = fuzz.trimf(so_don.universe, [1, 1, 4])        # 1-4 đơn
so_don['mot_so'] = fuzz.trimf(so_don.universe, [3, 5, 7])    # 3-7 đơn
so_don['nhieu'] = fuzz.trimf(so_don.universe, [6, 10, 10])   # 6-10 đơn

# ==========================================
# BƯỚC 3: THIẾT LẬP CÁC LUẬT MỜ (FUZZY RULES)
# ==========================================
# Dựa trên luật ở trang 93 của giáo trình
rule1 = ctrl.Rule(mat_do['cao'] & tai_trong['thap'] & giao_thong['thap'], so_don['nhieu'])
rule2 = ctrl.Rule(mat_do['trung_binh'] & giao_thong['cao'], so_don['mot_so'])
rule3 = ctrl.Rule(tai_trong['cao'], so_don['it']) # Tránh quá tải
rule4 = ctrl.Rule(mat_do['thap'] & giao_thong['trung_binh'], so_don['mot_so'])

# ==========================================
# BƯỚC 4: TẠO HỆ THỐNG ĐIỀU KHIỂN & MÔ PHỎNG
# ==========================================
he_thong_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4])
mo_phong_giao_hang = ctrl.ControlSystemSimulation(he_thong_ctrl)

# ==========================================
# BƯỚC 5: CHẠY THỬ NGHIỆM TÌNH HUỐNG THỰC TẾ
# ==========================================
# Giả sử: Mật độ đơn đang rất cao (85%), xe tài xế đang trống (20%), đường khá thoáng (30%)
mo_phong_giao_hang.input['mat_do'] = 85
mo_phong_giao_hang.input['tai_trong'] = 20
mo_phong_giao_hang.input['giao_thong'] = 30

# Thực hiện tính toán (Giải mờ - Defuzzification)
mo_phong_giao_hang.compute()

# In kết quả ra màn hình
ket_qua = mo_phong_giao_hang.output['so_don']
print(f"--- KẾT QUẢ TÍNH TOÁN LOGIC MỜ ---")
print(f"Đầu vào: Mật độ (85%), Tải trọng (20%), Giao thông (30%)")
print(f"Hệ thống đề xuất tài xế nên nhận gom: {ket_qua:.1f} đơn hàng.")

# (Tùy chọn) Vẽ đồ thị trực quan
# so_don.view(sim=mo_phong_giao_hang)
