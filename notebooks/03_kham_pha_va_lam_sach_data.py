import os
import pandas as pd
from scipy import stats
import numpy as np

# Đọc file dữ liệu gốc (dữ liệu mô phỏng, 32.000 hồ sơ vay)
# Đường dẫn tính từ thư mục dự án nên chạy được ở mọi vị trí đặt thư mục
df = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'credit_risk_raw.csv'))


# =============================================================================
# PHẦN 1: ĐỌC DỮ LIỆU & KIỂM TRA THIẾU
# Mục đích: Đánh giá quy mô và xem có bao nhiêu ô dữ liệu bị rỗng (NaN)
# =============================================================================
print("=== PHẦN 1: ĐỌC DỮ LIỆU & KIỂM TRA THIẾU ===")

# .shape: Trả về cặp số (số dòng, số cột) -> ở đây là (32000, 9)
print("\nSố dòng và số cột:", df.shape)

# df.isnull() -> Trả về True nếu ô đó bị trống (NaN)
# .sum()          -> Đếm tổng số ô True trên từng cột
# [...] > 0             -> Màng lọc: Chỉ giữ lại các cột có số lượng ô thiếu lớn hơn 0
# Ý nghĩa: Phát hiện thấy Age thiếu 1.067 dòng, Monthly_Income thiếu 800 dòng
print("\nSỐ LƯỢNG Ô BỊ THIẾU TRÊN TỪNG CỘT:")
print(df.isnull().sum()[df.isnull().sum() > 0])


# =============================================================================
# PHẦN 2: TÌM XU HƯỚNG LIÊN HỆ ĐỂ DỰ ĐOÁN CÁC Ô THIẾU THU NHẬP
# Câu hỏi đặt ra: Trong tất cả các cột còn lại, cột nào có mối quan hệ mạnh nhất 
# với Thu nhập (Monthly_Income) để dùng nó đoán 800 ô bị thiếu?
# =============================================================================
print("\n\n=== PHẦN 2: ĐO MỐI LIÊN HỆ GIỮA CÁC CỘT VỚI THU NHẬP ===")

# -----------------------------------------------------------------------------
# 2.1: SỐ vs SỐ (TƯƠNG QUAN PEARSON)
# Dùng để đo: Cột số nào tăng thì Thu nhập tăng theo? (Thang đo từ -1.0 đến +1.0)
# -----------------------------------------------------------------------------
print("\n=== 2.1: SỐ vs SỐ (PEARSON CORRELATION) ===")

# .select_dtypes(include=[...]) -> Chỉ lấy cột số thực (float64) và số nguyên (int64)
# Phải loại bỏ các cột chữ như Loan_Purpose, Loan_ID vì không tính toán số học được
numeric_cols = df.select_dtypes(include=['float64', 'int64'])

# 1. Tính tương quan của tất cả các cột với Thu nhập, rồi BỎ CHÍNH NÓ RA (.drop):
t_quan_thu_nhap = numeric_cols.corr()['Monthly_Income'].drop('Monthly_Income')

# 2. Sắp xếp toàn bộ các cột theo ĐỘ MẠNH GIẢM DẦN (dựa trên giá trị tuyệt đối abs()):
t_quan_sap_xep = t_quan_thu_nhap.reindex(t_quan_thu_nhap.abs().sort_values(ascending=False).index)

print("--- BẢNG XẾP HẠNG TƯƠNG QUAN VỚI THU NHẬP (ĐÃ BỎ CHÍNH NÓ) ---")
for cot, diem in t_quan_sap_xep.items():
    # Máy tính tự so sánh với các ngưỡng chuẩn thống kê:
    if abs(diem) >= 0.7:
        danh_gia = "CỰC KỲ MẠNH (Đủ điều kiện dùng để dự đoán)"
    elif abs(diem) >= 0.3:
        danh_gia = "MỨC ĐỘ TRUNG BÌNH"
    else:
        danh_gia = "YẾU / KHÔNG ĐÁNG KỂ"
    
    print(f"- {cot:<15}: r = {diem:+.4f} --> {danh_gia}")

# 3. KẾT LUẬN TỰ ĐỘNG HOÀN TOÀN (Lấy trực tiếp từ dữ liệu, không hard-code):
cot_dau_bang = t_quan_sap_xep.index[0]
diem_dau_bang = t_quan_sap_xep.iloc[0]

if abs(diem_dau_bang) >= 0.7:
    print(f"\n👉 KẾT LUẬN TỰ ĐỘNG 2.1: Cột '{cot_dau_bang}' là ứng viên số 1 để dự đoán Thu nhập (r = {diem_dau_bang:+.4f})!")
else:
    print(f"\n👉 KẾT LUẬN TỰ ĐỘNG 2.1: Không có cột số nào đủ mạnh để dự đoán Thu nhập (cột mạnh nhất chỉ đạt r = {diem_dau_bang:+.4f})!")


# -----------------------------------------------------------------------------
# 2.2: CHỮ vs SỐ (KIỂM ĐỊNH ANOVA - PHÂN TÍCH PHƯƠNG SAI)
# Câu hỏi phản biện: Cột chữ Mục đích vay (Loan_Purpose) có liên quan đến Thu nhập không?
# -----------------------------------------------------------------------------
print("\n=== 2.2: CHỮ VỚI SỐ (Kiểm định ANOVA) ===")

# .dropna(subset=[...]) -> Bỏ tạm các dòng thiếu thu nhập ra để không làm lỗi phép toán ANOVA
df_clean = df.dropna(subset=['Monthly_Income'])

# Nhóm dữ liệu theo 5 Mục đích vay (Kinh doanh, Mua nhà, Tiêu dùng, Mua xe, Y tế)
# group['Monthly_Income'].values -> Lấy ra mảng các mức thu nhập của từng nhóm
# Kết quả: nhom_thu_nhap là 1 danh sách chứa 5 nhóm thu nhập riêng biệt
nhom_thu_nhap = [group['Monthly_Income'].values for name, group in df_clean.groupby('Loan_Purpose')]

# stats.f_oneway(...) -> Hàm chạy kiểm định One-way ANOVA
# Dấu sao (*)         -> Unpack (mở gói danh sách ra thành 5 nhóm riêng)
# Trả về 2 biến:
# - f_stat (F-statistic): Độ chênh lệch giữa các nhóm so với độ biến động ngẫu nhiên nội bộ
# - p_Val (p-value): Xác suất chênh lệch này chỉ là do may rủi ăn may
f_stat, p_Val = stats.f_oneway(*nhom_thu_nhap)

# In kết quả định dạng 2 chữ số thập phân (.2f) và 4 chữ số thập phân (.4f)
print(f"Giá trị F-statistic : {f_stat:.2f}")
print(f"Giá trị p-value     : {p_Val:.4f}")

# So sánh p-value với ngưỡng chuẩn 0.05 (5%):
# Nếu p-value < 0.05 -> Bác bỏ ngẫu nhiên, khẳng định là có liên quan thật
# Nếu p-value >= 0.05 -> Khác biệt chỉ là do ngẫu nhiên, không có liên quan
# Kết quả chạy hiện tại: p-value = 0.4766 (> 0.05) -> Mục đích vay KHÔNG liên quan đến thu nhập!
# Bác bỏ ý tưởng điền thu nhập dựa theo Mục đích vay!
if p_Val < 0.05:
    print("Kết luận: Mục đích vay LIÊN QUAN RẤT MẠNH đến Thu nhập (Có ý nghĩa thống kê)!")
else:
    print("Kết luận: Mục đích vay KHÔNG LIÊN QUAN đến Thu nhập (Không có ý nghĩa thống kê)!")


# =============================================================================
# PHẦN 3: ĐIỀN CÁC Ô THIẾU THU NHẬP — SO SÁNH 2 PHƯƠNG PHÁP RỒI CHỌN BẰNG SỐ LIỆU
#
# Quan sát khi đối soát dữ liệu:
# - Cột Debt_To_Income (DTI = Loan_Amount / (Monthly_Income x 12)) VẪN CÓ GIÁ TRỊ ở các dòng thiếu thu nhập.
#   => Thu nhập có thể SUY NGƯỢC theo đúng định nghĩa: Monthly_Income = Loan_Amount / (DTI x 12).
# - Nếu điền bằng hồi quy theo Loan_Amount thì bước 04 tính lại DTI từ thu nhập đã điền sẽ làm DTI bị sai lệch.
#
# Cách làm chuẩn kiểm toán: không chọn phương pháp theo cảm tính mà THI ĐẤU 2 phương pháp trên các hồ sơ
# đã biết thu nhập thật, đo sai số tuyệt đối trung bình theo % (MAPE - Mean Absolute Percentage Error),
# phương pháp nào sai ít hơn thì dùng.
# - Cách A: Hồi quy tuyến tính Thu_Nhap = a x Khoan_Vay + b (+ nhiễu ngẫu nhiên khi điền thật).
# - Cách B: Suy ngược từ DTI: Thu_Nhap = Khoan_Vay / (DTI x 12). Sai số chỉ đến từ việc DTI gốc làm tròn 2 chữ số.
#
# Lưu ý thực tế: trong dữ liệu ngân hàng thật, nếu thu nhập thiếu thì DTI thường cũng thiếu (vì DTI tính từ
# thu nhập). Ở bộ dữ liệu này DTI có sẵn từ hệ thống nguồn, nên dùng được — và phải gắn cờ Income_Imputed
# để các bước sau biết hồ sơ nào có thu nhập ước tính.
# =============================================================================

print("\n\n=== PHẦN 3: ĐIỀN THIẾU THU NHẬP — THI ĐẤU 2 PHƯƠNG PHÁP TRÊN DỮ LIỆU ĐÃ BIẾT ===")

# --- BƯỚC 3.1: HỌC CÔNG THỨC ĐƯỜNG THẲNG TỪ CÁC HỒ SƠ ĐÃ CÓ ĐỦ DỮ LIỆU ---
# Tách riêng tập các hồ sơ không bị thiếu thu nhập để tìm mối quan hệ
df_co_du_lieu = df.dropna(subset=['Monthly_Income'])

# np.polyfit(X, Y, 1) -> Tìm đường thẳng tuyến tính bậc 1: Y = a * X + b
# Ở đây: Thu_Nhap = a * Khoan_Vay + b
# Trả về:
# - a: Hệ số góc (cứ tăng 1 đồng tiền vay thì trung bình thu nhập tăng thêm bao nhiêu đồng)
# - b: Điểm cắt trục tung (khoản thu nhập cơ sở)
a, b = np.polyfit(df_co_du_lieu['Loan_Amount'], df_co_du_lieu['Monthly_Income'], deg=1)

# --- BƯỚC 3.2: ĐO ĐỘ RUNG LẮC TỰ NHIÊN NGOÀI ĐỜI (SAI SỐ CHUẨN CỦA PHẦN DƯ) ---
# Lấy công thức vừa tìm được dự đoán thử lại cho những hồ sơ này:
du_doan_thu_nghiem = a * df_co_du_lieu['Loan_Amount'] + b

# Phần dư (Residual) = Thực tế - Dự đoán
# .std() -> Tính độ lệch chuẩn của phần dư (độ rung lắc ngẫu nhiên quanh đường thẳng)
sai_so_chuan = (df_co_du_lieu['Monthly_Income'] - du_doan_thu_nghiem).std()

print(f"1. Cách A - Đường thẳng hồi quy: Thu_Nhap = {a:.4f} * Khoan_Vay + {b:,.0f} (sai số chuẩn ±{sai_so_chuan:,.0f} VND)")

# --- BƯỚC 3.3: THI ĐẤU 2 PHƯƠNG PHÁP TRÊN CÁC HỒ SƠ ĐÃ BIẾT THU NHẬP THẬT ---
# MAPE = trung bình của |Dự đoán - Thực tế| / Thực tế
thu_nhap_that = df_co_du_lieu['Monthly_Income']
du_doan_cach_b = df_co_du_lieu['Loan_Amount'] / (df_co_du_lieu['Debt_To_Income'] * 12)
mape_cach_a = ((du_doan_thu_nghiem - thu_nhap_that).abs() / thu_nhap_that).mean() * 100
mape_cach_b = ((du_doan_cach_b - thu_nhap_that).abs() / thu_nhap_that).mean() * 100
print(f"2. Sai số MAPE trên {len(df_co_du_lieu):,} hồ sơ đã biết:  Cách A (hồi quy) = {mape_cach_a:.2f}%  |  Cách B (suy ngược DTI) = {mape_cach_b:.2f}%")

# --- BƯỚC 3.4: ĐIỀN BẰNG PHƯƠNG PHÁP THẮNG ---
vi_tri_thieu = df['Monthly_Income'].isnull()
df['Income_Imputed'] = vi_tri_thieu.astype(int)   # cờ minh bạch: 1 = thu nhập là giá trị ước tính

if mape_cach_b < mape_cach_a and df.loc[vi_tri_thieu, 'Debt_To_Income'].notna().all():
    phuong_phap_chon = "Cách B - Suy ngược từ DTI"
    thu_nhap_dien_vao = df.loc[vi_tri_thieu, 'Loan_Amount'] / (df.loc[vi_tri_thieu, 'Debt_To_Income'] * 12)
else:
    # Dự phòng: hồi quy kèm nhiễu Gauss (Stochastic Regression Imputation) để giữ độ phân tán tự nhiên
    phuong_phap_chon = "Cách A - Hồi quy kèm nhiễu ngẫu nhiên"
    np.random.seed(42)
    nhieu_ngau_nhien = np.random.normal(loc=0, scale=sai_so_chuan, size=int(vi_tri_thieu.sum()))
    thu_nhap_dien_vao = np.maximum(a * df.loc[vi_tri_thieu, 'Loan_Amount'] + b + nhieu_ngau_nhien, 5000000)

# Làm tròn đến hàng nghìn đồng, cùng định dạng với dữ liệu gốc
df.loc[vi_tri_thieu, 'Monthly_Income'] = thu_nhap_dien_vao.round(-3)
print(f"3. Phương pháp được chọn tự động: {phuong_phap_chon}")


# --- BƯỚC 3.5: KIỂM TRA ĐỐI SOÁT SAU KHI ĐIỀN ---
print("\nKIỂM TRA ĐỐI SOÁT:")
print(f"- Số lượng ô thiếu ở cột Thu nhập hiện tại: {df['Monthly_Income'].isnull().sum()} ô (Đã sạch hoàn toàn!)")

# In ra 10 hồ sơ vừa được điền để kiểm tra mắt thường:
print("\n4. MẪU 10 HỒ SƠ VỪA ĐƯỢC ĐIỀN THU NHẬP (QUAN SÁT TÍNH TỰ NHIÊN):")
mau_kiem_tra = df.loc[vi_tri_thieu, ['Loan_ID', 'Loan_Amount', 'Monthly_Income']].head(n=10)
print(mau_kiem_tra.to_string(index=False))


# =============================================================================
# PHẦN 4: TÌM XU HƯỚNG LIÊN HỆ ĐỂ DỰ ĐOÁN CÁC Ô THIẾU TUỔI
# Câu hỏi đặt ra: Trong tất cả các cột còn lại, cột nào có mối quan hệ mạnh nhất 
# với Tuổi (Age) để dùng nó đoán 1.067 ô bị thiếu?
# =============================================================================
print("\n\n=== PHẦN 4: ĐO MỐI LIÊN HỆ GIỮA CÁC CỘT VỚI TUỔI ===")

# -----------------------------------------------------------------------------
# 4.1: SỐ vs SỐ (TƯƠNG QUAN PEARSON)
# Dùng để đo: Cột số nào tăng thì Tuổi tăng theo? (Thang đo từ -1.0 đến +1.0)
# -----------------------------------------------------------------------------
print("\n=== 4.1: SỐ vs SỐ (TƯƠNG QUAN TUYẾN TÍNH PEARSON) ===")

# .select_dtypes(include=[...]) -> Chỉ lấy cột số thực (float64) và số nguyên (int64)
# Lúc này Monthly_Income đã được điền sạch 100%, nên việc lấy lại numeric_cols sẽ cho độ chính xác cao nhất
# Riêng cột Age vẫn còn 1.067 ô NaN, hàm .corr() của Pandas tự động tính tương quan trên các cặp có đủ dữ liệu (Pairwise deletion)
numeric_cols = df.select_dtypes(include=['float64', 'int64']).drop(columns=['Income_Imputed'])
t_quan_tuoi = numeric_cols.corr()['Age'].drop('Age')

# Sắp xếp toàn bộ các cột theo ĐỘ MẠNH GIẢM DẦN:
t_quan_tuoi_sap_xep = t_quan_tuoi.reindex(t_quan_tuoi.abs().sort_values(ascending=False).index)

print("--- BẢNG XẾP HẠNG TƯƠNG QUAN VỚI TUỔI (ĐÃ BỎ CHÍNH NÓ) ---")
for cot, diem in t_quan_tuoi_sap_xep.items():
    if abs(diem) >= 0.7:
        danh_gia = "CỰC KỲ MẠNH (Đủ điều kiện dùng để dự đoán)"
    elif abs(diem) >= 0.3:
        danh_gia = "MỨC ĐỘ TRUNG BÌNH"
    else:
        danh_gia = "YẾU / KHÔNG ĐÁNG KỂ"
    
    print(f"- {cot:<15}: r = {diem:+.4f} --> {danh_gia}")

# KẾT LUẬN TỰ ĐỘNG HOÀN TOÀN:
cot_dau_bang_tuoi = t_quan_tuoi_sap_xep.index[0]
diem_dau_bang_tuoi = t_quan_tuoi_sap_xep.iloc[0]

if abs(diem_dau_bang_tuoi) >= 0.7:
    print(f"\n👉 KẾT LUẬN TỰ ĐỘNG 4.1: Cột '{cot_dau_bang_tuoi}' là ứng viên số 1 để dự đoán Tuổi (r = {diem_dau_bang_tuoi:+.4f})!")
else:
    print(f"\n👉 KẾT LUẬN TỰ ĐỘNG 4.1: Tuổi KHÔNG có tương quan tuyến tính với bất kỳ cột số nào (cột mạnh nhất chỉ đạt r = {diem_dau_bang_tuoi:+.4f})!")


# -----------------------------------------------------------------------------
# 4.2: CHỮ vs SỐ (KIỂM ĐỊNH ANOVA - PHÂN TÍCH PHƯƠNG SAI)
# Câu hỏi phản biện: Cột chữ Mục đích vay (Loan_Purpose) có liên quan đến Tuổi không?
# -----------------------------------------------------------------------------
print("\n=== 4.2: CHỮ VỚI SỐ (Kiểm định ANOVA) ===")

# .dropna(subset=[...]) -> Bỏ tạm các dòng thiếu tuổi ra để không làm lỗi phép toán ANOVA
df_clean = df.dropna(subset=['Age'])

# Nhóm dữ liệu theo 5 Mục đích vay
nhom_tuoi = [group['Age'].values for name, group in df_clean.groupby('Loan_Purpose')]

# Chạy kiểm định One-way ANOVA ():
f_stat, p_Val = stats.f_oneway(*nhom_tuoi)

# F-statistic (): Tỷ số phương sai giữa các nhóm so với trong nội bộ nhóm
# p-value (): Xác suất quan sát thấy sự chênh lệch nếu giả thuyết H0 là đúng
print(f"Giá trị F-statistic: {f_stat:.2f}")
print(f"Giá trị p-value    : {p_Val:.4f}")

# So sánh p-value với ngưỡng chuẩn 0.05:
# Kết quả chạy hiện tại: p-value = 0.0569 (> 0.05, sát ngưỡng) -> không đủ bằng chứng cho thấy mục đích vay liên quan đến tuổi
if p_Val < 0.05:
    print("Kết luận: Mục đích vay LIÊN QUAN RẤT MẠNH đến Tuổi (Có ý nghĩa thống kê)!")
else:
    print("Kết luận: Mục đích vay KHÔNG LIÊN QUAN đến Tuổi (Không có ý nghĩa thống kê)!")


# =============================================================================
# PHẦN 5: ĐIỀN CÁC Ô THIẾU TUỔI BẰNG TRUNG VỊ TỔNG THỂ (OVERALL MEDIAN)
# Lý do: Phần 4 cho thấy không có biến nào giúp dự đoán GIÁ TRỊ tuổi (tương quan yếu, ANOVA không ý nghĩa),
#        nên không có thông tin gì tốt hơn trung vị tổng thể.
# Lưu ý thuật ngữ: Phần 4 KHÔNG chứng minh được dữ liệu thiếu là MCAR (Missing Completely at Random
#). Muốn đánh giá MCAR phải kiểm tra việc BỊ THIẾU (cờ 0/1) có liên quan
#        đến biến khác hay không (ví dụ so sánh tỷ lệ nợ xấu nhóm thiếu tuổi vs nhóm đủ tuổi) — xem kiểm tra bên dưới.
# =============================================================================
# --- BƯỚC 5.1: GHI NHỚ VỊ TRÍ CÁC HỒ SƠ THIẾU TUỔI ---
vi_tri_thieu_tuoi = df['Age'].isnull()

# Kiểm tra cơ chế thiếu: nhóm thiếu tuổi có tỷ lệ nợ xấu khác nhóm đủ tuổi không? (Fisher's Exact Test)
bang_thieu = pd.crosstab(vi_tri_thieu_tuoi, df['Is_Default'])
_, p_thieu = stats.fisher_exact(bang_thieu.values)
print(f"\nKiểm tra cơ chế thiếu: nợ xấu nhóm thiếu tuổi = {df.loc[vi_tri_thieu_tuoi, 'Is_Default'].mean()*100:.2f}% "
      f"vs nhóm đủ tuổi = {df.loc[~vi_tri_thieu_tuoi, 'Is_Default'].mean()*100:.2f}% (Fisher p = {p_thieu:.4f})")
if p_thieu >= 0.05:
    print("-> Không phát hiện việc thiếu tuổi liên quan đến nợ xấu (phù hợp với giả định MCAR, nhưng không chứng minh được MCAR).")
else:
    print("-> CẢNH BÁO: việc thiếu tuổi liên quan đến nợ xấu -> dữ liệu thiếu có hệ thống, nên giữ thêm cờ Age_Missing.")

# --- BƯỚC 5.2: TÍNH TRUNG VỊ VÀ ĐIỀN VÀO ---
# Tuổi là số nguyên, ta ép kiểu int () để không bị số lẻ 36.0
tuoi_trung_vi = int(df['Age'].median())
print(f"\nTuổi trung vị của toàn bộ danh mục: {tuoi_trung_vi} tuổi")

df['Age'] = df['Age'].fillna(tuoi_trung_vi).astype(int)

# --- BƯỚC 5.3: IN RA 10 HỒ SƠ VỪA ĐƯỢC ĐIỀN TUỔI ĐỂ KIỂM TRA MẮT THƯỜNG ---
print("\n=== MẪU 10 HỒ SƠ VỪA ĐƯỢC ĐIỀN TUỔI (KIỂM TRA MẮT THƯỜNG) ===")
mau_kiem_tra_tuoi = df.loc[vi_tri_thieu_tuoi, ['Loan_ID', 'Loan_Purpose', 'Loan_Amount', 'Age']].head(10)
print(mau_kiem_tra_tuoi.to_string(index=False))

# --- BƯỚC 5.4: ĐỐI SOÁT TOÀN BỘ BẢNG ---
print(f"\nTổng số ô thiếu còn lại trên TOÀN BỘ bảng: {df.isnull().sum().sum()} ô")
if df.isnull().sum().sum() == 0:
    print("👉 DỮ LIỆU ĐÃ SẠCH HOÀN TOÀN 100%!")


# =============================================================================
# BƯỚC 6: LƯU TẬP DỮ LIỆU ĐÃ LÀM SẠCH RA Ổ ĐĨA (CHUẨN BỊ CHO BÀI TOÁN MACHINE LEARNING)
# =============================================================================
file_luu = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'credit_risk_cleaned.csv')
df.to_csv(file_luu, index=False, encoding='utf-8-sig')
print(f"\n📁 ĐÃ LƯU TẬP DỮ LIỆU SẠCH THÀNH CÔNG VÀO:\n{file_luu}")
