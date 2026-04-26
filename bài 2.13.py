import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# ==========================================
# BƯỚC 1: KHỞI TẠO BIẾN ĐẦU VÀO VÀ ĐẦU RA
# ==========================================
# 5 Biến đầu vào (Inputs)
nhu_cau_sp = ctrl.Antecedent(np.arange(0, 101, 1), 'nhu_cau_sp')      # Nhu cầu sản phẩm (%)
ap_luc_gia = ctrl.Antecedent(np.arange(0, 101, 1), 'ap_luc_gia')      # Áp lực giá từ đối thủ (%)
uy_tin = ctrl.Antecedent(np.arange(0, 5.1, 0.1), 'uy_tin')            # Uy tín cửa hàng (0 - 5 sao)
loi_nhuan = ctrl.Antecedent(np.arange(0, 101, 1), 'loi_nhuan')        # Biên lợi nhuận (%)
nhu_cau_mua = ctrl.Antecedent(np.arange(0, 101, 1), 'nhu_cau_mua')    # Nhu cầu theo mùa (%)

# 1 Biến đầu ra (Output)
giam_gia = ctrl.Consequent(np.arange(0, 71, 1), 'giam_gia')           # Tỷ lệ giảm giá (%)

# ==========================================
# BƯỚC 2: XÂY DỰNG CÁC TẬP MỜ (MEMBERSHIP FUNCTIONS)
# ==========================================
# Khởi tạo các mức Thấp - Trung bình - Cao cho các biến %
for var in [nhu_cau_sp, ap_luc_gia, loi_nhuan]:
    var['thap'] = fuzz.trapmf(var.universe, [0, 0, 20, 40])
    var['trung_binh'] = fuzz.trimf(var.universe, [20, 50, 80])
    var['cao'] = fuzz.trapmf(var.universe, [60, 80, 100, 100])

# Uy tín cửa hàng (Theo trang 90: < 4.0 là Thấp | 4.0-4.5 là TB | > 4.5 là Cao)
uy_tin['thap'] = fuzz.trapmf(uy_tin.universe, [0, 0, 3.8, 4.0])
uy_tin['trung_binh'] = fuzz.trimf(uy_tin.universe, [3.9, 4.25, 4.6])
uy_tin['cao'] = fuzz.trapmf(uy_tin.universe, [4.5, 4.7, 5.0, 5.0])

# Nhu cầu theo mùa (Không có / Trung bình / Cao)
nhu_cau_mua['khong_co'] = fuzz.trapmf(nhu_cau_mua.universe, [0, 0, 10, 25])
nhu_cau_mua['trung_binh'] = fuzz.trimf(nhu_cau_mua.universe, [15, 50, 85])
nhu_cau_mua['cao'] = fuzz.trapmf(nhu_cau_mua.universe, [75, 90, 100, 100])

# Mức giảm giá (Theo trang 91)
giam_gia['rat_thap'] = fuzz.trapmf(giam_gia.universe, [0, 0, 2.5, 5])      # Rất thấp: 0-5%
giam_gia['thap'] = fuzz.trimf(giam_gia.universe, [3, 7.5, 10])             # Thấp: 5-10%
giam_gia['trung_binh'] = fuzz.trimf(giam_gia.universe, [10, 15, 20])       # Trung bình: 10-20%
giam_gia['cao'] = fuzz.trimf(giam_gia.universe, [20, 30, 40])              # Cao: 20-40%
giam_gia['rat_cao'] = fuzz.trapmf(giam_gia.universe, [40, 55, 70, 70])     # Rất cao: 40-70%

# ==========================================
# BƯỚC 3: THIẾT LẬP 7 LUẬT MỜ (FUZZY RULES) TỪ TRANG 91
# ==========================================
rule1 = ctrl.Rule(nhu_cau_sp['cao'] & ap_luc_gia['thap'] & loi_nhuan['thap'], giam_gia['rat_thap'])
rule2 = ctrl.Rule(nhu_cau_sp['thap'] & ap_luc_gia['cao'] & loi_nhuan['cao'], giam_gia['cao'])
rule3 = ctrl.Rule(uy_tin['cao'] & loi_nhuan['trung_binh'] & nhu_cau_mua['cao'], giam_gia['trung_binh'])
rule4 = ctrl.Rule(ap_luc_gia['cao'] & nhu_cau_mua['cao'] & loi_nhuan['cao'], giam_gia['rat_cao'])
rule5 = ctrl.Rule(uy_tin['thap'] & nhu_cau_sp['trung_binh'] & loi_nhuan['thap'], giam_gia['trung_binh'])
rule6 = ctrl.Rule(nhu_cau_sp['cao'] & nhu_cau_mua['khong_co'] & ap_luc_gia['thap'], giam_gia['rat_thap'])
rule7 = ctrl.Rule(loi_nhuan['cao'] & ap_luc_gia['trung_binh'] & nhu_cau_mua['trung_binh'], giam_gia['trung_binh'])

# Thêm một luật nội suy dựa trên diễn giải tình huống Đồng hồ xa xỉ của sách
rule8 = ctrl.Rule(loi_nhuan['cao'] & nhu_cau_mua['cao'] & ap_luc_gia['trung_binh'], giam_gia['trung_binh'])

# ==========================================
# BƯỚC 4: TẠO HỆ THỐNG ĐIỀU KHIỂN & MÔ PHỎNG
# ==========================================
he_thong_ngach = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5, rule6, rule7, rule8])
mo_phong_ngach = ctrl.ControlSystemSimulation(he_thong_ngach)

# ==========================================
# BƯỚC 5: MÔ PHỎNG TÌNH HUỐNG "ĐỒNG HỒ XA XỈ THỦ CÔNG"
# ==========================================
# Nhập dữ liệu dựa trên mô tả ở cuối trang 91
mo_phong_ngach.input['nhu_cau_sp'] = 85      # Nhu cầu: Cao
mo_phong_ngach.input['ap_luc_gia'] = 50      # Áp lực định giá đối thủ: Trung bình
mo_phong_ngach.input['uy_tin'] = 4.2         # Uy tín: 4.2 sao (Trung bình)
mo_phong_ngach.input['loi_nhuan'] = 85       # Biên lợi nhuận: Cao
mo_phong_ngach.input['nhu_cau_mua'] = 90     # Nhu cầu theo mùa (Shopee 11.11): Cao

# Tính toán
mo_phong_ngach.compute()

# In kết quả
ket_qua = mo_phong_ngach.output['giam_gia']
print("--- KẾT QUẢ TÍNH TOÁN CHIẾT KHẤU HÀNG XA XỈ ---")
print("Sản phẩm: Đồng hồ xa xỉ thủ công | Sự kiện: Shopee 11.11")
print(f"Mức giảm giá đề xuất từ hệ thống mờ: {ket_qua:.2f}%")
if 10 <= ket_qua <= 25:
    print("=> Phù hợp với chiến lược: Giữ giá trị thương hiệu, chỉ giảm mức Trung Bình (15-25%) dù đang mùa Sale lớn.")
