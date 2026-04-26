import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# ==========================================
# BƯỚC 1: KHỞI TẠO BIẾN ĐẦU VÀO VÀ ĐẦU RA
# ==========================================
# Các biến đầu vào (Inputs)
xep_hang = ctrl.Antecedent(np.arange(0, 5.1, 0.1), 'xep_hang')        # Đánh giá cửa hàng (0 - 5 sao)
khoi_luong = ctrl.Antecedent(np.arange(0, 101, 1), 'khoi_luong')      # Khối lượng bán hàng (%)
loi_nhuan = ctrl.Antecedent(np.arange(0, 101, 1), 'loi_nhuan')        # Biên lợi nhuận (%)
su_kien = ctrl.Antecedent(np.arange(0, 101, 1), 'su_kien')            # Sự kiện theo mùa (% độ lớn sự kiện)
doi_thu = ctrl.Antecedent(np.arange(0, 101, 1), 'doi_thu')            # Giảm giá của đối thủ (%)

# Biến đầu ra (Output)
chiet_khau = ctrl.Consequent(np.arange(0, 71, 1), 'chiet_khau')       # Tỷ lệ chiết khấu (0% - 70%)

# ==========================================
# BƯỚC 2: XÂY DỰNG CÁC TẬP MỜ (MEMBERSHIP FUNCTIONS)
# ==========================================
# 1. Đánh giá cửa hàng (Thấp: < 4.0 | Trung bình: 4.0 - 4.5 | Cao: > 4.5)
xep_hang['thap'] = fuzz.trapmf(xep_hang.universe, [0, 0, 3.8, 4.0])
xep_hang['trung_binh'] = fuzz.trimf(xep_hang.universe, [3.9, 4.25, 4.6])
xep_hang['cao'] = fuzz.trapmf(xep_hang.universe, [4.5, 4.7, 5.0, 5.0])

# 2. Khối lượng bán hàng & Biên lợi nhuận & Đối thủ (Thấp / Trung bình / Cao)
for var in [khoi_luong, loi_nhuan, doi_thu]:
    var['thap'] = fuzz.trapmf(var.universe, [0, 0, 20, 40])
    var['trung_binh'] = fuzz.trimf(var.universe, [20, 50, 80])
    var['cao'] = fuzz.trapmf(var.universe, [60, 80, 100, 100])

# 3. Sự kiện theo mùa (Không có / Trung bình / Cao)
# Lưu ý: 'khong_co' ở đây đóng vai trò như mức 'thap'
su_kien['khong_co'] = fuzz.trapmf(su_kien.universe, [0, 0, 10, 25])
su_kien['trung_binh'] = fuzz.trimf(su_kien.universe, [15, 50, 85])
su_kien['cao'] = fuzz.trapmf(su_kien.universe, [75, 90, 100, 100])

# 4. Tỷ lệ chiết khấu (Dựa trên trang 89)
chiet_khau['rat_thap'] = fuzz.trapmf(chiet_khau.universe, [0, 0, 2.5, 5])       # 0 - 5%
chiet_khau['thap'] = fuzz.trimf(chiet_khau.universe, [3, 7.5, 10])              # 5 - 10%
chiet_khau['trung_binh'] = fuzz.trimf(chiet_khau.universe, [10, 15, 20])        # 10 - 20%
chiet_khau['cao'] = fuzz.trimf(chiet_khau.universe, [20, 30, 40])               # 20 - 40%
chiet_khau['rat_cao'] = fuzz.trapmf(chiet_khau.universe, [40, 55, 70, 70])      # 40 - 70%

# ==========================================
# BƯỚC 3: THIẾT LẬP CÁC LUẬT MỜ (FUZZY RULES)
# ==========================================
rule1 = ctrl.Rule(xep_hang['cao'] & khoi_luong['cao'] & loi_nhuan['cao'], chiet_khau['rat_thap'])
rule2 = ctrl.Rule(xep_hang['thap'] & khoi_luong['thap'] & loi_nhuan['cao'], chiet_khau['cao'])
rule3 = ctrl.Rule(su_kien['cao'] & doi_thu['cao'], chiet_khau['rat_cao'])
rule4 = ctrl.Rule(xep_hang['trung_binh'] & khoi_luong['trung_binh'] & loi_nhuan['trung_binh'], chiet_khau['trung_binh'])
rule5 = ctrl.Rule(doi_thu['thap'] & loi_nhuan['thap'] & khoi_luong['cao'], chiet_khau['rat_thap'])
rule6 = ctrl.Rule(xep_hang['thap'] & su_kien['khong_co'], chiet_khau['trung_binh'])
rule7 = ctrl.Rule(khoi_luong['thap'] & loi_nhuan['thap'], chiet_khau['rat_cao'])

# ==========================================
# BƯỚC 4: TẠO HỆ THỐNG ĐIỀU KHIỂN & MÔ PHỎNG
# ==========================================
he_thong_shopee = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5, rule6, rule7])
mo_phong_shopee = ctrl.ControlSystemSimulation(he_thong_shopee)

# ==========================================
# BƯỚC 5: CHẠY THỬ NGHIỆM TÌNH HUỐNG TRONG GIÁO TRÌNH (Trang 90)
# ==========================================
# Giả sử: Xếp hạng 4.3 (TB), Khối lượng bán TB (50%), Lợi nhuận thấp (20%), 
# Sự kiện lớn như 11/11 (90%), Đối thủ giảm cực mạnh (90%)
mo_phong_shopee.input['xep_hang'] = 4.3
mo_phong_shopee.input['khoi_luong'] = 50
mo_phong_shopee.input['loi_nhuan'] = 20
mo_phong_shopee.input['su_kien'] = 90
mo_phong_shopee.input['doi_thu'] = 90

# Tính toán
mo_phong_shopee.compute()

# In kết quả
ket_qua = mo_phong_shopee.output['chiet_khau']
print("--- KẾT QUẢ TÍNH TOÁN CHIẾT KHẤU SHOPEE ---")
print("Cửa hàng: Rating 4.3 | Đơn ổn định | Lãi mỏng | Đang Flash Sale | Đối thủ đạp giá")
print(f"Hệ thống đề xuất mức chiết khấu: {ket_qua:.2f}%")
