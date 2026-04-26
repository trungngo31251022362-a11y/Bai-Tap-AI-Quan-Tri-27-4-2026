import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# ==========================================
# BƯỚC 1: KHỞI TẠO BIẾN ĐẦU VÀO VÀ ĐẦU RA
# ==========================================
# Đầu vào (Dựa trên thông số trang 86)
khoang_cach = ctrl.Antecedent(np.arange(0, 51, 1), 'khoang_cach')  # Đơn vị: km (0 - 50 km)
giao_thong = ctrl.Antecedent(np.arange(0, 101, 1), 'giao_thong')   # Đơn vị: % ùn tắc (0 - 100%)
nhu_cau = ctrl.Antecedent(np.arange(0, 101, 1), 'nhu_cau')         # Đơn vị: % lượng người đặt (0 - 100%)

# Đầu ra: Mức giá cước xe (Quy đổi sang thang điểm 0-100 để xác định mức độ nhân giá)
gia_cuoc = ctrl.Consequent(np.arange(0, 101, 1), 'gia_cuoc')

# ==========================================
# BƯỚC 2: XÂY DỰNG CÁC TẬP MỜ (MEMBERSHIP FUNCTIONS)
# ==========================================
# 1. Khoảng cách (Short: 0-3, Medium: 2-8, Long: 6-20, Very Long: 15-50)
khoang_cach['ngan'] = fuzz.trapmf(khoang_cach.universe, [0, 0, 1.5, 3])
khoang_cach['trung_binh'] = fuzz.trimf(khoang_cach.universe, [2, 5, 8])
khoang_cach['dai'] = fuzz.trimf(khoang_cach.universe, [6, 13, 20])
khoang_cach['rat_xa'] = fuzz.trapmf(khoang_cach.universe, [15, 30, 50, 50])

# 2. Tình trạng giao thông (Low: 0-30, Medium: 20-70, High: 60-100)
giao_thong['thap'] = fuzz.trapmf(giao_thong.universe, [0, 0, 15, 30])
giao_thong['trung_binh'] = fuzz.trimf(giao_thong.universe, [20, 45, 70])
giao_thong['cao'] = fuzz.trapmf(giao_thong.universe, [60, 80, 100, 100])

# 3. Mức cầu (Low: 0-30, Medium: 20-70, High: 60-100)
nhu_cau['thap'] = fuzz.trapmf(nhu_cau.universe, [0, 0, 15, 30])
nhu_cau['trung_binh'] = fuzz.trimf(nhu_cau.universe, [20, 45, 70])
nhu_cau['cao'] = fuzz.trapmf(nhu_cau.universe, [60, 80, 100, 100])

# 4. Giá đi xe (Thấp, Trung bình, Cao, Rất cao)
gia_cuoc['thap'] = fuzz.trapmf(gia_cuoc.universe, [0, 0, 15, 30])
gia_cuoc['trung_binh'] = fuzz.trimf(gia_cuoc.universe, [20, 50, 80])
gia_cuoc['cao'] = fuzz.trimf(gia_cuoc.universe, [60, 80, 100])
gia_cuoc['rat_cao'] = fuzz.trapmf(gia_cuoc.universe, [80, 90, 100, 100])

# ==========================================
# BƯỚC 3: THIẾT LẬP CÁC LUẬT MỜ (FUZZY RULES)
# ==========================================
# Trích xuất một số luật tiêu biểu từ mục "Luật mờ đề xuất"
rule1 = ctrl.Rule(khoang_cach['ngan'] & giao_thong['thap'] & nhu_cau['thap'], gia_cuoc['thap'])
rule2 = ctrl.Rule(khoang_cach['ngan'] & giao_thong['trung_binh'] & nhu_cau['cao'], gia_cuoc['trung_binh'])
rule3 = ctrl.Rule(khoang_cach['trung_binh'] & giao_thong['cao'] & nhu_cau['cao'], gia_cuoc['cao'])
rule6 = ctrl.Rule(khoang_cach['rat_xa'] & giao_thong['cao'] & nhu_cau['cao'], gia_cuoc['rat_cao'])
rule7 = ctrl.Rule(khoang_cach['trung_binh'] & giao_thong['thap'] & nhu_cau['thap'], gia_cuoc['trung_binh'])
rule8 = ctrl.Rule(khoang_cach['ngan'] & giao_thong['cao'] & nhu_cau['thap'], gia_cuoc['trung_binh'])

# ==========================================
# BƯỚC 4: TẠO HỆ THỐNG ĐIỀU KHIỂN & MÔ PHỎNG
# ==========================================
he_thong_gia = ctrl.ControlSystem([rule1, rule2, rule3, rule6, rule7, rule8])
mo_phong_gia = ctrl.ControlSystemSimulation(he_thong_gia)

# ==========================================
# BƯỚC 5: CHẠY THỬ NGHIỆM VỚI DỮ LIỆU THỰC TẾ
# ==========================================
# Giả sử: Khách book xe đi 25km (Rất xa), tắc đường 85% (Cao), giờ cao điểm nhu cầu 90% (Cao)
mo_phong_gia.input['khoang_cach'] = 25
mo_phong_gia.input['giao_thong'] = 85
mo_phong_gia.input['nhu_cau'] = 90

# Tính toán
mo_phong_gia.compute()

# In kết quả
ket_qua = mo_phong_gia.output['gia_cuoc']
print(f"--- KẾT QUẢ TÍNH TOÁN GIÁ GRAB-BIKE ---")
print(f"Đầu vào: Khoảng cách (25km), Giao thông (85%), Nhu cầu (90%)")
print(f"Hệ thống định mức giá: {ket_qua:.2f}/100")
if ket_qua > 80:
    print("=> Kết luận: Giá sẽ tăng RẤT CAO do đi xa vào giờ cao điểm kẹt xe.")
