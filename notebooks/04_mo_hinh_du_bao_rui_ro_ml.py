# =============================================================================
# FILE 04: TÌM QUY TẮC PHÁT HIỆN KHÁCH VAY CÓ NGUY CƠ VỠ NỢ
# =============================================================================
# Câu hỏi: có quy tắc đơn giản nào (dựa trên DTI và số lần trễ hạn) để gắn cờ
#          khách có nguy cơ cao, và quy tắc đó có đáng tin không?
#
# Cách trình bày: mỗi BÀI có mô tả yêu cầu ở dòng chú thích, rồi tới code ngắn,
# rồi print kết quả có nhãn "Bài N: ...". Code viết từng bước một.
#
# File chạy qua 7 bước (mỗi bước có tiêu đề ở dưới):
#   Bước 1  Biến nào dự đoán rủi ro tốt nhất?                       : Bài 1, 2, 3
#   Bước 2  DTI bao nhiêu thì nợ xấu bắt đầu tăng vọt? (10 nhóm)    : Bài 4, 5, 6
#   Bước 3  Thử 80 quy tắc, chỉ giữ quy tắc đáng tin (Fisher + Bonferroni) : Bài 7, 8, 9
#   Bước 4  Chọn quy tắc tốt nhất (4), kiểm tra có "học vẹt" không (4.1),
#           kiểm tra cách tính tiền (4.2), so với cây quyết định (4.3)      : Bài 10 đến 15
#   Bước 5  Gắn cờ rủi ro cho từng khách                             : Bài 16
#   Bước 6  Phân luồng Đỏ / Vàng / Xanh và xếp hạng A–E              : Bài 17, 18, 19
#   Bước 7  Lưu kết quả                                              : Bài 20
#
# Đầu vào : data/credit_risk_cleaned.csv   (từ file 03)
# Đầu ra  : data/credit_risk_scored.csv         (dùng cho file 05)
# Giải thích thuật ngữ: xem mục "TỪ ĐIỂN TÊN" ngay bên dưới.
# =============================================================================
#
# TỪ ĐIỂN TÊN: cách đọc tên biến trong file này
# --- Từ khóa tiếng Việt trong tên biến: so_ (số lượng), ty_le_ (tỷ lệ), bang_ (bảng), nguong_ (ngưỡng), luat (quy tắc) ---
# --- Thuật ngữ tiếng Anh giữ nguyên (đây là tên chuẩn trong thống kê / thư viện) ---
#   df            : bảng dữ liệu chính (DataFrame), mỗi dòng là một khách
#   TP, FP, FN, TN: bắt đúng / báo nhầm / bỏ sót / đoán đúng người tốt (đếm số khách)
#   precision     : trong số khách bị gắn cờ, bao nhiêu phần vỡ nợ thật
#   recall        : trong số khách vỡ nợ thật, bắt được bao nhiêu phần
#   f1, f2        : điểm chung của precision và recall (f2 coi trọng recall hơn)
#   auc, gini     : thước đo một cột có phân biệt được khách vỡ nợ và khách bình thường (Gini = 2*AUC - 1)
#   p_value       : khả năng kết quả chỉ do may rủi (càng nhỏ càng đáng tin)
#   odds_ratio    : odds vỡ nợ của nhóm bị gắn cờ chia cho odds của nhóm không bị cờ.
#                   odds = số vỡ nợ / số không vỡ nợ. Ví dụ luật chính thức: (3126/4529) / (3174/21171) = 4,60
#                   (nghĩa là odds vỡ nợ của nhóm bị cờ gấp 4,60 lần; khác với "tỷ lệ gấp mấy lần")
#   fold          : một trong 5 phần của dữ liệu khi chia để kiểm tra chéo
#   train / test  : phần dùng để chọn quy tắc / phần chưa thấy dùng để chấm điểm
# =============================================================================

import os
import pandas as pd
import numpy as np
import scipy.stats as stats
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (roc_auc_score, confusion_matrix, precision_score,
                             recall_score, f1_score, fbeta_score, make_scorer)

# Mức ý nghĩa thống kê chuẩn (5%) do Ronald Fisher đề xuất, dùng ở Bước 1 và Bước 3
muc_y_nghia_goc = 0.05

# Hai kiểu quy tắc, và hai giả định để quy đổi ra tiền (KHÔNG phải số liệu thật, xem Bước 4.2)
CAC_KIEU_LUAT = ['VÀ', 'HOẶC']
TY_LE_MAT_GOC_KHI_VO_NO = 0.70        # khách vỡ nợ thì mất 70% khoản vay
TY_LE_MAT_LAI_KHI_CHAN_NHAM = 0.04    # khách tốt bị chặn nhầm thì mất 4% khoản vay (lãi 1 năm)


# -----------------------------------------------------------------------------
# CÁC HÀM DÙNG CHUNG (viết một lần, gọi nhiều lần)
# -----------------------------------------------------------------------------
def cham_diem_luat(nhan_vo_no_that, bi_gan_co):
    """Chấm một phương án gắn cờ bằng hàm có sẵn của sklearn.
    nhan_vo_no_that: 1 = vỡ nợ thật; bi_gan_co: True/False = bị gắn cờ.
    Trả về TP, FP, FN, TN, Precision, Recall, F1, F2.
    zero_division=0: nếu mẫu số bằng 0 (không ai bị cờ) thì trả 0, không báo lỗi."""
    nhan_vo_no_that = np.asarray(nhan_vo_no_that).astype(int) # lấy nhan_vo_no_that, bỏ index, đổi True/False thành 1/0, rồi gán kết quả lại vào nhan_vo_no_that
    bi_gan_co = np.asarray(bi_gan_co).astype(int) # lấy bi_gan_co, bỏ index, đổi True/False thành 1/0, rồi gán kết quả lại vào bi_gan_co
    tn, fp, fn, tp = confusion_matrix(nhan_vo_no_that, bi_gan_co, labels=[0, 1]).ravel()
    return {
        'TP': int(tp), 'FP': int(fp), 'FN': int(fn), 'TN': int(tn),
        'precision': precision_score(nhan_vo_no_that, bi_gan_co, zero_division=0),
        'recall': recall_score(nhan_vo_no_that, bi_gan_co, zero_division=0),
        'f1': f1_score(nhan_vo_no_that, bi_gan_co, zero_division=0),
        'f2': fbeta_score(nhan_vo_no_that, bi_gan_co, beta=2, zero_division=0),   # F2: coi trọng Recall hơn Precision
    }


def gan_co_theo_luat(bang_du_lieu, nguong_dti, nguong_tre_han, kieu_luat):
    """Trả về True/False cho từng khách: có bị gắn cờ theo quy tắc này không."""
    vuot_dti = bang_du_lieu['Debt_To_Income'] > nguong_dti            # DTI cao hơn ngưỡng?
    vuot_tre_han = bang_du_lieu['Past_Due_Times'] >= nguong_tre_han   # trễ hạn từ ngưỡng trở lên?
    if kieu_luat == 'VÀ':
        return vuot_dti & vuot_tre_han       # & = VÀ (dùng cho cột dữ liệu)
    return vuot_dti | vuot_tre_han           # | = HOẶC


def viet_luat_thanh_cau(nguong_dti, nguong_tre_han, kieu_luat):
    """Viết quy tắc thành câu để in ra màn hình."""
    return f"DTI > {nguong_dti} {kieu_luat} Past_Due >= {nguong_tre_han}"


# Đọc dữ liệu đã làm sạch (32.000 khách)
df = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'credit_risk_cleaned.csv'))

# Tính lại DTI = khoản vay / thu nhập cả năm (nhân 12 để đổi thu nhập tháng thành năm).
# Làm tròn CẢ PHÉP CHIA đến 4 chữ số (không chỉ làm tròn mẫu số).
df['Debt_To_Income'] = (df['Loan_Amount'] / (df['Monthly_Income'] * 12)).round(4)
print(df.shape)  # số hàng và số cột


def tinh_tiet_kiem_ty_dong(co_canh_bao):
    """Tiền tiết kiệm ròng (tỷ đồng) nếu chặn các khách bị cờ: vốn cứu được trừ lãi mất oan."""
    bat_dung = (df['Is_Default'] == 1) & (co_canh_bao == 1)
    bao_nham = (df['Is_Default'] == 0) & (co_canh_bao == 1)
    von_cuu_duoc = (df.loc[bat_dung, 'Loan_Amount'] * TY_LE_MAT_GOC_KHI_VO_NO).sum() / 1e9   # chia 1e9 để ra "tỷ đồng"
    lai_mat_oan = (df.loc[bao_nham, 'Loan_Amount'] * TY_LE_MAT_LAI_KHI_CHAN_NHAM).sum() / 1e9
    return von_cuu_duoc - lai_mat_oan


# =============================================================================
# BƯỚC 1. BIẾN NÀO DỰ ĐOÁN RỦI RO TỐT NHẤT?
# Cách làm: chấm từng cột bằng Gini (0 = vô dụng, 1 = hoàn hảo),
#           rồi kiểm tra bằng kiểm định Mann-Whitney xem Gini đó có phải do may rủi không.
# Lưu ý: chấm TẤT CẢ các cột để không bỏ sót biến mạnh (ở đây Credit_Score là biến mạnh nhất).
# =============================================================================

# Bài 1: Với 6 biến Credit_Score, Debt_To_Income, Past_Due_Times, Monthly_Income, Loan_Amount, Age,
# tính AUC, Gini (= 2*AUC - 1), p-value của kiểm định Mann-Whitney, biến có đạt kiểm định không
# (mức ý nghĩa 0,05 chia cho số biến, tức Bonferroni: thử 6 biến cùng lúc thì phải siết mức ý nghĩa),
# và chiều tác động. Sắp theo Gini giảm dần.
cac_bien = ['Credit_Score', 'Debt_To_Income', 'Past_Due_Times', 'Monthly_Income', 'Loan_Amount', 'Age']
muc_y_nghia_moi_bien = muc_y_nghia_goc / len(cac_bien)

ket_qua_bai_1 = []
for ten_bien in cac_bien:
    auc = roc_auc_score(df['Is_Default'], df[ten_bien])           # AUC: xác suất "xếp đúng cặp" khách vỡ nợ và khách bình thường
    chieu_tac_dong = "cao -> rủi ro" if auc >= 0.5 else "thấp -> rủi ro"   # AUC dưới 0,5 nghĩa là điểm càng thấp càng rủi ro
    auc = max(auc, 1 - auc)                                       # bỏ qua chiều, lật AUC về phía trên 0,5 để chỉ xét độ mạnh
    # Mann-Whitney: so sánh giá trị của nhóm vỡ nợ với nhóm bình thường.
    # p nhỏ => hai nhóm khác nhau thật. (Đây chính là kiểm định tương ứng với AUC.)
    nhom_vo_no = df.loc[df['Is_Default'] == 1, ten_bien]
    nhom_binh_thuong = df.loc[df['Is_Default'] == 0, ten_bien]
    p_value = stats.mannwhitneyu(nhom_vo_no, nhom_binh_thuong, alternative='two-sided').pvalue   # xét cả hai chiều
    ket_qua_bai_1.append({
        'Bien': ten_bien,
        'AUC': round(auc, 3),
        'Gini': round(2 * auc - 1, 3),   # AUC đo từ 0,5 (tệ nhất) đến 1 (tốt nhất) nên đọc hơi khó.
                                         # Gini kéo giãn khoảng đó thành 0 đến 1, nên "0 là vô dụng, 1 là hoàn hảo" dễ nhớ hơn.
                                         # Công thức này là cách đổi tuyến tính (lấy phần vượt trên 0,5 rồi nhân đôi), không thêm thông tin mới.
        'p_value': f"{p_value:.2e}",
        'Dat_Kiem_Dinh': p_value < muc_y_nghia_moi_bien,
        'Chieu_Tac_Dong': chieu_tac_dong,
    })
bang_bai_1 = pd.DataFrame(ket_qua_bai_1).sort_values('Gini', ascending=False).reset_index(drop=True)
print("\nBài 1: Sức mạnh dự báo từng biến: \n", bang_bai_1.to_string(index=False))

# Bài 2: Đối chiếu bằng cây quyết định độ sâu 2 trên 6 biến đó (chỉ để tham khảo, cây nông nên nhiều
# biến nhận 0%). In mức quan trọng (%) của từng biến, giảm dần.
cay_6_bien = DecisionTreeClassifier(max_depth=2, random_state=42)
cay_6_bien.fit(df[cac_bien], df['Is_Default'])
cap_ten_diem = sorted(zip(cac_bien, cay_6_bien.feature_importances_), key=lambda x: x[1], reverse=True)
print("\nBài 2: Mức quan trọng của từng biến theo cây quyết định (CART, max_depth=2):")
for ten_bien, diem in cap_ten_diem:
    print(f" - {ten_bien:<16}: {diem * 100:6.2f}%")

# Bài 3: Biến "có ích" = biến vượt kiểm định Mann-Whitney (p < 0,05 / 6). Cho biết biến mạnh nhất,
# các biến đạt và không đạt kiểm định. Rồi kiểm tra các biến mà pipeline đang dùng (1 biến cho thẻ điểm
# ở Bước 6, 2 biến cho luật cảnh báo sớm ở Bước 3) có được dữ liệu ủng hộ không.
cac_bien_co_ich = bang_bai_1[bang_bai_1['Dat_Kiem_Dinh']]
cac_bien_khong_co_ich = bang_bai_1[~bang_bai_1['Dat_Kiem_Dinh']]
bien_manh_nhat = bang_bai_1.iloc[0]
print("\nBài 3: Kết luận tự động từ số liệu:")
print(f"   - Biến mạnh nhất: {bien_manh_nhat['Bien']} (Gini = {bien_manh_nhat['Gini']}, {bien_manh_nhat['Chieu_Tac_Dong']}).")
print(f"   - Các biến đạt kiểm định (p < {muc_y_nghia_moi_bien:.4f}): {', '.join(cac_bien_co_ich['Bien'])}.")
print(f"   - Các biến không đạt (không phân biệt được với may rủi): {', '.join(cac_bien_khong_co_ich['Bien']) if len(cac_bien_khong_co_ich) else 'Không có'}.")

# Pipeline này được thiết kế dùng 1 biến cho thẻ điểm xếp hạng (Bước 6) và 2 biến cho luật cảnh báo sớm (Bước 3).
# Thay vì in sẵn "lựa chọn này đúng", code kiểm tra xem dữ liệu có ủng hộ lựa chọn đó không.
BIEN_DUNG_CHO_THE_DIEM = 'Credit_Score'
CAC_BIEN_DUNG_CHO_LUAT_CANH_BAO = ['Debt_To_Income', 'Past_Due_Times']
cac_bien_dang_dung = [BIEN_DUNG_CHO_THE_DIEM] + CAC_BIEN_DUNG_CHO_LUAT_CANH_BAO
ten_cac_bien_dat_kiem_dinh = cac_bien_co_ich['Bien'].tolist()
bien_dang_dung_nhung_khong_dat = [b for b in cac_bien_dang_dung if b not in ten_cac_bien_dat_kiem_dinh]
bien_dat_nhung_chua_dung = [b for b in ten_cac_bien_dat_kiem_dinh if b not in cac_bien_dang_dung]
print(f"   -> Thẻ điểm (Bước 6) dùng {BIEN_DUNG_CHO_THE_DIEM}; luật cảnh báo sớm (Bước 3) dùng {' & '.join(CAC_BIEN_DUNG_CHO_LUAT_CANH_BAO)}.")
if bien_dang_dung_nhung_khong_dat:
    print(f"   -> CẢNH BÁO: biến đang dùng nhưng KHÔNG đạt kiểm định: {', '.join(bien_dang_dung_nhung_khong_dat)}. Cần xem lại lựa chọn biến.")
else:
    print("   -> Cả các biến đang dùng đều đạt kiểm định: lựa chọn biến được dữ liệu ủng hộ.")
if bien_dat_nhung_chua_dung:
    print(f"   -> Biến đạt kiểm định nhưng chưa được dùng: {', '.join(bien_dat_nhung_chua_dung)}.")
print()


# =============================================================================
# BƯỚC 2. DTI BAO NHIÊU THÌ NỢ XẤU TĂNG VỌT?
# Cách làm: chia 32.000 khách thành 10 nhóm theo DTI (mỗi nhóm ~3.200 người),
#           xem tỷ lệ nợ xấu của từng nhóm.
# =============================================================================

# Bài 4: Tỷ lệ vỡ nợ chung của cả danh mục (%), làm tròn 2 chữ số. Dùng làm mốc so sánh.
ty_le_chung = round(df['Is_Default'].mean() * 100, 2)
print("Bài 4: Tỷ lệ vỡ nợ chung của danh mục (%): ", ty_le_chung)

# Bài 5: Chia khách thành 10 nhóm đông bằng nhau theo DTI (nhóm 1 thấp nhất, nhóm 10 cao nhất).
# Với mỗi nhóm cho biết DTI nhỏ nhất, DTI lớn nhất, số khách, số khách vỡ nợ, tỷ lệ vỡ nợ (%).
df['DTI_Decile'] = pd.qcut(
    df['Debt_To_Income'],
    q=10,
    labels=[f'Decile {i} (Top {i*10}%)' for i in range(1, 11)]
)
bang_10_nhom_dti = df.groupby('DTI_Decile', observed=False).agg(
    DTI_Tu=('Debt_To_Income', 'min'),
    DTI_Den=('Debt_To_Income', 'max'),
    Tong_Khach=('Is_Default', 'count'),
    So_No_Xau=('Is_Default', 'sum'),
    Ty_Le_No_Xau=('Is_Default', lambda x: round(x.mean() * 100, 2))
).reset_index()
print("\nBài 5: Thống kê 10 nhóm theo DTI: \n", bang_10_nhom_dti.to_string(index=False))

# Bài 6: Từ bảng 10 nhóm, cho biết:
#   (a) vùng an toàn: các nhóm có tỷ lệ vỡ nợ <= mức chung, DTI nằm từ đâu đến đâu;
#   (b) vùng vượt chuẩn: các nhóm có tỷ lệ > mức chung; DTI bắt đầu từ đâu, gồm bao nhiêu khách, tỷ lệ bao nhiêu;
#   (c) nhóm có mức tăng so với nhóm liền trước lớn nhất (diff = trừ dòng trước; idxmax = index của dòng lớn nhất);
#   (d) hình thái rủi ro: nếu nhóm đầu tiên vượt mức chung cũng là nhóm tăng vọt nhất thì là "vực thẳm đột ngột".
nhom_an_toan = bang_10_nhom_dti[bang_10_nhom_dti['Ty_Le_No_Xau'] <= ty_le_chung]
nhom_vuot_muc_chung = bang_10_nhom_dti[bang_10_nhom_dti['Ty_Le_No_Xau'] > ty_le_chung]

bang_10_nhom_dti['Muc_Tang_So_Voi_Truoc'] = bang_10_nhom_dti['Ty_Le_No_Xau'].diff().fillna(0).round(2)
vi_tri_nhom_tang_vot_nhat = bang_10_nhom_dti['Muc_Tang_So_Voi_Truoc'].idxmax()
dong_nhom_tang_vot_nhat = bang_10_nhom_dti.loc[vi_tri_nhom_tang_vot_nhat]

print("\nBài 6: Kết luận tự động từ bằng chứng số liệu:")
print(f" 1. Mốc tham chiếu nền (benchmark toàn danh mục): {ty_le_chung}%")
print(f" 2. Vùng an toàn: có {len(nhom_an_toan)}/10 nhóm có nợ xấu <= mức nền "
      f"(DTI từ {nhom_an_toan['DTI_Tu'].min()} đến {nhom_an_toan['DTI_Den'].max()}).")

if len(nhom_vuot_muc_chung) > 0:
    vi_tri_canh_bao_dau_tien = nhom_vuot_muc_chung.index[0]                  # nhóm đầu tiên vượt mức chung
    tong_khach_nguy_hiem = nhom_vuot_muc_chung['Tong_Khach'].sum()
    tong_no_xau_nguy_hiem = nhom_vuot_muc_chung['So_No_Xau'].sum()
    ty_le_nguy_hiem = round(tong_no_xau_nguy_hiem / tong_khach_nguy_hiem * 100, 2)
    print(f" 3. Vùng vượt chuẩn rủi ro: có {len(nhom_vuot_muc_chung)}/10 nhóm ({', '.join(nhom_vuot_muc_chung['DTI_Decile'].tolist())}):")
    print(f"    -> Cảnh báo sớm từ DTI >= {nhom_vuot_muc_chung['DTI_Tu'].min()} đến {nhom_vuot_muc_chung['DTI_Den'].max()}, "
          f"gồm {tong_khach_nguy_hiem} khách, tỷ lệ nợ xấu {ty_le_nguy_hiem}% (gấp {round(ty_le_nguy_hiem / ty_le_chung, 1)} lần mức nền).")
else:
    vi_tri_canh_bao_dau_tien = None
    print(" 3. Vùng vượt chuẩn rủi ro: không có nhóm nào vượt mức chung.")

print(f" 4. Điểm tăng vọt nhất (spike) tại {dong_nhom_tang_vot_nhat['DTI_Decile']}: "
      f"tăng thêm +{dong_nhom_tang_vot_nhat['Muc_Tang_So_Voi_Truoc']} điểm % so với nhóm liền trước, "
      f"đạt {dong_nhom_tang_vot_nhat['Ty_Le_No_Xau']}%.")
if vi_tri_canh_bao_dau_tien == vi_tri_nhom_tang_vot_nhat:
    print(" 5. Hình thái rủi ro: VỰC THẲM ĐỘT NGỘT (Sudden Cliff) - điểm cảnh báo sớm và điểm bùng nổ cực đại TRÙNG NHAU.")
else:
    print(" 5. Hình thái rủi ro: LEO DỐC TÍCH LŨY (Gradual Accumulation) - cảnh báo sớm và đỉnh nằm ở hai nhóm khác nhau.")

# Bước 3 sẽ chỉ thử các ngưỡng DTI từ trung vị (phân vị 50%) trở lên
phan_vi_bat_dau_quet = 0.50


# =============================================================================
# BƯỚC 3. THỬ 80 QUY TẮC, CHỈ GIỮ QUY TẮC ĐÁNG TIN
# Mỗi quy tắc gồm 3 phần: ngưỡng DTI + ngưỡng số lần trễ hạn + kiểu quy tắc
#   - Kiểu VÀ   : gắn cờ khi khách vi phạm CẢ HAI điều kiện (cờ hẹp)
#   - Kiểu HOẶC : gắn cờ khi khách vi phạm MỘT TRONG HAI   (cờ rộng)
# Mỗi quy tắc được kiểm tra bằng Fisher (có phải do may rủi không?) và
# Bonferroni (thử càng nhiều quy tắc, càng phải đòi p-value nhỏ).
# =============================================================================

# Bài 7: Lập danh sách ngưỡng DTI ứng viên (phân vị 50%, 55%, ..., 95%, làm tròn 2 chữ số, bỏ trùng),
# danh sách ngưỡng số lần trễ hạn (các giá trị lớn hơn 0 có trong dữ liệu), và 2 kiểu quy tắc VÀ / HOẶC.
# Tính tổng số quy tắc và mức ý nghĩa Bonferroni (0,05 chia cho tổng số quy tắc).
cac_muc_phan_vi = np.arange(phan_vi_bat_dau_quet, 1.00, 0.05).round(2)
danh_sach_nguong_dti = df['Debt_To_Income'].quantile(cac_muc_phan_vi).round(2).unique().tolist()
danh_sach_nguong_tre_han = sorted([int(x) for x in df['Past_Due_Times'].unique() if x > 0])

# Số quy tắc = số ngưỡng DTI x số ngưỡng trễ hạn x 2 kiểu. Mọi quy tắc thử thêm đều phải tính vào đây.
tong_so_luat = len(danh_sach_nguong_dti) * len(danh_sach_nguong_tre_han) * len(CAC_KIEU_LUAT)
muc_y_nghia_bonferroni = muc_y_nghia_goc / tong_so_luat   # mức p-value khắt khe: 0.05 / số quy tắc
print("\nBài 7: Ngưỡng DTI ứng viên (máy tự trích từ dữ liệu):", danh_sach_nguong_dti)
print("       Ngưỡng trễ hạn ứng viên:", danh_sach_nguong_tre_han)
print("       Kiểu quy tắc:", ' và '.join(CAC_KIEU_LUAT))
print(f"       Tổng số quy tắc: {len(danh_sach_nguong_dti)} x {len(danh_sach_nguong_tre_han)} x {len(CAC_KIEU_LUAT)} = {tong_so_luat}"
      f" | mức Bonferroni: {muc_y_nghia_bonferroni:.6f}")

# Bài 8: Chấm thử MỘT quy tắc: "DTI > 0,44 HOẶC trễ hạn >= 2". Cho biết TP, FP, FN, TN,
# precision, recall, F1, rồi kiểm định Fisher (odds ratio và p-value).
co_mot_luat = gan_co_theo_luat(df, 0.44, 2, 'HOẶC')
ket_qua_mot_luat = cham_diem_luat(df['Is_Default'], co_mot_luat)
TP, FP, FN, TN = (ket_qua_mot_luat['TP'], ket_qua_mot_luat['FP'],
                  ket_qua_mot_luat['FN'], ket_qua_mot_luat['TN'])
# Bảng 2x2: hàng 1 = bị cờ (vỡ nợ, không vỡ nợ); hàng 2 = không cờ. Ô trên-trái là điều ta mong chờ.
odds_ratio, p_value = stats.fisher_exact([[TP, FP], [FN, TN]], alternative='greater')
print("\nBài 8: Chấm thử quy tắc 'DTI > 0,44 HOẶC trễ hạn >= 2':")
print(" - TP, FP, FN, TN:", TP, FP, FN, TN)
print(" - Precision:", round(ket_qua_mot_luat['precision'] * 100, 2), "% | Recall:",
      round(ket_qua_mot_luat['recall'] * 100, 2), "% | F1:", round(ket_qua_mot_luat['f1'], 4))
print(" - Odds ratio:", round(odds_ratio, 2), "| p-value:", f"{p_value:.2e}")

# Bài 9: Quét toàn bộ 80 quy tắc (3 vòng for lồng nhau). Với mỗi quy tắc:
#   (a) gắn cờ rồi chấm điểm trên toàn bộ dữ liệu,
#   (b) kiểm định Fisher; nếu p-value không nhỏ hơn mức Bonferroni thì BỎ qua quy tắc (continue),
#   (c) chấm F1, F2 trên từng phần test của 5 phần chia (StratifiedKFold), lấy trung bình và độ lệch chuẩn,
#   (d) quy đổi ra tiền tiết kiệm ròng (chỉ để minh họa, xem Bước 4.2).
# Chia dữ liệu thành 5 phần, mỗi phần giữ tỷ lệ nợ xấu như nhau
bo_chia_5_phan = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

danh_sach_ket_qua = []
for nguong_dti in danh_sach_nguong_dti:
    for kieu_luat in CAC_KIEU_LUAT:
        for nguong_tre_han in danh_sach_nguong_tre_han:
            # (a) áp dụng quy tắc cho toàn bộ khách (1 = bị gắn cờ) rồi chấm điểm
            co_canh_bao = gan_co_theo_luat(df, nguong_dti, nguong_tre_han, kieu_luat).astype(int)
            so_khach_bi_co = int(co_canh_bao.sum())
            diem = cham_diem_luat(df['Is_Default'], co_canh_bao)

            # (b) Fisher trên bảng 2x2: quy tắc có thật sự tách được khách xấu không?
            odds_ratio, p_value = stats.fisher_exact([[diem['TP'], diem['FP']], [diem['FN'], diem['TN']]],
                                                     alternative='greater')
            if p_value >= muc_y_nghia_bonferroni:
                continue                                   # không đạt Bonferroni: bỏ, sang quy tắc tiếp

            # (c) chấm trên 5 phần test để xem điểm F1 có ổn định không
            danh_sach_f1, danh_sach_f2 = [], []
            for _, vi_tri_test in bo_chia_5_phan.split(df, df['Is_Default']):
                bang_test = df.iloc[vi_tri_test]
                co_phan_test = gan_co_theo_luat(bang_test, nguong_dti, nguong_tre_han, kieu_luat)
                diem_test = cham_diem_luat(bang_test['Is_Default'], co_phan_test)
                danh_sach_f1.append(diem_test['f1'])
                danh_sach_f2.append(diem_test['f2'])

            danh_sach_ket_qua.append({
                'Loai_Luat': kieu_luat,
                'DTI_Threshold': nguong_dti,
                'Past_Due_Threshold': nguong_tre_han,
                'So_Khach_Bi_Co': so_khach_bi_co,
                'Ty_Le_Co_%': round(so_khach_bi_co / len(df) * 100, 1),
                'So_No_Xau_Bat_Duoc': diem['TP'],
                'Odds_Ratio': round(odds_ratio, 2),
                'p_value': f"{p_value:.2e}",
                'Precision_%': round(diem['precision'] * 100, 2),
                'Recall_%': round(diem['recall'] * 100, 2),
                'Tiet_Kiem_Ty_VND': round(tinh_tiet_kiem_ty_dong(co_canh_bao), 2),   # (d)
                'CV_F1_Mean': round(np.mean(danh_sach_f1), 4),
                'CV_F1_Std': round(np.std(danh_sach_f1), 4),
                'CV_F2_Mean': round(np.mean(danh_sach_f2), 4),
            })
print("\nBài 9: Số quy tắc đạt Bonferroni:", len(danh_sach_ket_qua), "trên", tong_so_luat)


# =============================================================================
# BƯỚC 4. CHỌN QUY TẮC TỐT NHẤT
# Tiêu chí: F1 trung bình cao nhất; nếu bằng nhau thì chọn quy tắc dao động ít hơn.
# =============================================================================

# Bài 10: Sắp các quy tắc đạt kiểm định theo F1 trung bình giảm dần (bằng nhau thì độ lệch chuẩn nhỏ
# hơn xếp trước). In 15 quy tắc đầu, số quy tắc đạt của mỗi kiểu, và quy tắc tốt nhất của mỗi kiểu
# (để thấy kiểu VÀ kém xa kiểu HOẶC).
bang_xep_hang = pd.DataFrame(danh_sach_ket_qua).sort_values(
    by=['CV_F1_Mean', 'CV_F1_Std'], ascending=[False, True]).reset_index(drop=True)
so_luat_dat_theo_kieu = bang_xep_hang['Loai_Luat'].value_counts().reindex(CAC_KIEU_LUAT, fill_value=0)
print(f"\nBài 10a: Bảng xếp hạng {len(bang_xep_hang)}/{tong_so_luat} quy tắc vượt Bonferroni "
      f"({', '.join(f'{k}: {n}' for k, n in so_luat_dat_theo_kieu.items())}), 15 quy tắc đầu: \n",
      bang_xep_hang.head(15).to_string(index=False))
print("\nBài 10b: Quy tắc tốt nhất của từng kiểu: \n",
      bang_xep_hang.groupby('Loai_Luat', sort=False).head(1).to_string(index=False))

# Bài 11: Quy tắc chính thức là dòng đầu bảng xếp hạng. Lưu 3 phần của nó vào 3 biến
# (ngưỡng DTI, ngưỡng trễ hạn, kiểu), in các chỉ số, rồi đối chiếu: nếu xếp theo F2 hoặc theo
# tiền tiết kiệm thì quy tắc được chọn có khác không?
dong_tot_nhat = bang_xep_hang.iloc[0]
nguong_dti_chinh_thuc = dong_tot_nhat['DTI_Threshold']
nguong_tre_han_chinh_thuc = int(dong_tot_nhat['Past_Due_Threshold'])
kieu_chinh_thuc = dong_tot_nhat['Loai_Luat']
cau_mo_ta_luat_chinh_thuc = viet_luat_thanh_cau(nguong_dti_chinh_thuc, nguong_tre_han_chinh_thuc, kieu_chinh_thuc)

print("\nBài 11: Máy tự động chọn luật có F1 cao nhất (tiêu chí xếp hạng duy nhất là CV_F1_Mean):")
print(f"   {cau_mo_ta_luat_chinh_thuc}  (gắn cờ {dong_tot_nhat['Ty_Le_Co_%']}% danh mục)")
print(f"   - Odds ratio: gấp {dong_tot_nhat['Odds_Ratio']} lần (p = {dong_tot_nhat['p_value']} < {muc_y_nghia_bonferroni:.6f})")
print(f"   - F1 trung bình trên 5 tập con: {dong_tot_nhat['CV_F1_Mean']} (độ lệch chuẩn ±{dong_tot_nhat['CV_F1_Std']})")
print(f"   - F2 trung bình trên 5 tập con: {dong_tot_nhat['CV_F2_Mean']}")
print(f"   - Bắt đúng {dong_tot_nhat['So_No_Xau_Bat_Duoc']} ca nợ xấu (Precision = {dong_tot_nhat['Precision_%']}%, Recall = {dong_tot_nhat['Recall_%']}%)")

luat_theo_f2 = bang_xep_hang.sort_values('CV_F2_Mean', ascending=False).iloc[0]
luat_theo_tiet_kiem = bang_xep_hang.sort_values('Tiet_Kiem_Ty_VND', ascending=False).iloc[0]
cau_theo_f2 = viet_luat_thanh_cau(luat_theo_f2['DTI_Threshold'], int(luat_theo_f2['Past_Due_Threshold']), luat_theo_f2['Loai_Luat'])
cau_theo_tiet_kiem = viet_luat_thanh_cau(luat_theo_tiet_kiem['DTI_Threshold'], int(luat_theo_tiet_kiem['Past_Due_Threshold']), luat_theo_tiet_kiem['Loai_Luat'])
print(f"   - Đối chiếu: nếu xếp theo F2 -> {cau_theo_f2}; nếu xếp theo tiết kiệm ròng -> {cau_theo_tiet_kiem}.")


# =============================================================================
# BƯỚC 4.1. QUY TẮC CÓ "HỌC VẸT" KHÔNG? (KIỂM ĐỊNH NGOÀI MẪU)
# Ý tưởng "học trên đề cũ, chấm bằng đề mới":
#   mỗi lần dùng 4/5 dữ liệu để CHỌN quy tắc, 1/5 còn lại (chưa thấy) để CHẤM điểm.
# Nếu điểm chấm gần bằng điểm trên toàn bộ dữ liệu => quy tắc không học vẹt.
# =============================================================================
def chon_luat_tot_nhat_tren_tap_con(bang_con):
    """Quét lại các quy tắc CHỈ trên bang_con (bảng được đưa vào lúc gọi hàm, ở đây là phần train),
    trả về (ngưỡng DTI, ngưỡng trễ hạn, kiểu) có F1 cao nhất, hoặc None nếu không quy tắc nào đạt."""
    cac_nguong_dti_con = bang_con['Debt_To_Income'].quantile(cac_muc_phan_vi).round(2).unique().tolist()
    muc_y_nghia_con = muc_y_nghia_goc / (len(cac_nguong_dti_con) * len(danh_sach_nguong_tre_han) * len(CAC_KIEU_LUAT))
    luat_tot_nhat, f1_tot_nhat = None, -1.0
    for kieu in CAC_KIEU_LUAT:
        for nguong_dti in cac_nguong_dti_con:
            for nguong_tre_han in danh_sach_nguong_tre_han:
                diem = cham_diem_luat(bang_con['Is_Default'], gan_co_theo_luat(bang_con, nguong_dti, nguong_tre_han, kieu))
                _, p = stats.fisher_exact([[diem['TP'], diem['FP']], [diem['FN'], diem['TN']]], alternative='greater')
                if p >= muc_y_nghia_con:
                    continue
                if diem['f1'] > f1_tot_nhat:
                    luat_tot_nhat, f1_tot_nhat = (nguong_dti, nguong_tre_han, kieu), diem['f1']
    return luat_tot_nhat


# Bài 12: Kiểm tra "học vẹt". Mỗi lần dùng 4/5 dữ liệu (train) để CHỌN quy tắc tốt nhất
# (quét lại các quy tắc chỉ trên phần train), rồi chấm F1 trên 1/5 còn lại (test). In bảng từng phần
# (quy tắc được chọn, F1 test, tỷ lệ gắn cờ), F1 ngoài mẫu trung bình, và số cặp ngưỡng khác nhau qua 5 phần.
ket_qua_ngoai_mau = []
for so_thu_tu_fold, (vi_tri_train, vi_tri_test) in enumerate(bo_chia_5_phan.split(df, df['Is_Default']), start=1):
    luat_chon = chon_luat_tot_nhat_tren_tap_con(df.iloc[vi_tri_train])   # chọn quy tắc trên phần train
    bang_test = df.iloc[vi_tri_test]                                      # chấm trên phần test (chưa thấy)
    if luat_chon is None:
        ket_qua_ngoai_mau.append({'Fold': so_thu_tu_fold, 'Nguong_Chon_Tren_Train': 'Không có', 'F1_Test': 0.0})
        continue
    co_test = gan_co_theo_luat(bang_test, *luat_chon)                     # * = tách tuple thành 3 tham số
    f1_test = cham_diem_luat(bang_test['Is_Default'], co_test)['f1']
    ket_qua_ngoai_mau.append({'Fold': so_thu_tu_fold, 'Nguong_Chon_Tren_Train': viet_luat_thanh_cau(*luat_chon),
                              'F1_Test': round(f1_test, 4), 'Ty_Le_Co_Test_%': round(co_test.mean() * 100, 1)})
bang_ngoai_mau = pd.DataFrame(ket_qua_ngoai_mau)
f1_ngoai_mau = bang_ngoai_mau['F1_Test'].mean()
so_luat_khac_nhau = bang_ngoai_mau['Nguong_Chon_Tren_Train'].nunique()
print("\nBài 12: Kiểm định ngoài mẫu của cả quy trình chọn ngưỡng (chọn trên train, chấm trên test): \n",
      bang_ngoai_mau.to_string(index=False))
print(f" - F1 ngoài mẫu trung thực: {f1_ngoai_mau:.4f} (±{bang_ngoai_mau['F1_Test'].std(ddof=0):.4f}) "
      f"so với F1 trên toàn bộ dữ liệu {dong_tot_nhat['CV_F1_Mean']}.")
print(f" - Số cặp ngưỡng khác nhau được chọn qua 5 fold: {so_luat_khac_nhau}/5 "
      f"({'ổn định' if so_luat_khac_nhau <= 2 else 'kém ổn định - ngưỡng nhạy với mẫu dữ liệu'}).")


# =============================================================================
# BƯỚC 4.2. CÁCH TÍNH "TIẾT KIỆM BAO NHIÊU TIỀN" CÓ DÙNG ĐỂ CHỌN QUY TẮC ĐƯỢC KHÔNG?
# Kết luận: KHÔNG. Chặn thêm một khách chỉ có lợi nếu xác suất vỡ nợ của họ cao hơn
# "điểm hòa vốn" = NIM / (NIM + LGD) = 4 / 74 = 5,4%. Mọi nhóm khách ở đây đều vượt mức đó (thấp nhất khoảng 14,8%),
# nên cách tính này luôn khuyên chặn thêm, kể cả chặn TẤT CẢ khách.
# Vì vậy con số "tiết kiệm" chỉ để minh họa, còn quy tắc được chọn theo F1.
# =============================================================================

# Bài 13: Tính điểm hòa vốn của xác suất vỡ nợ (= lãi / (lãi + mất vốn)), tỷ lệ vỡ nợ thấp nhất trong
# 10 nhóm DTI, và tiền tiết kiệm nếu từ chối TOÀN BỘ khách, rồi so với tiết kiệm của quy tắc chính thức.
diem_hoa_von = TY_LE_MAT_LAI_KHI_CHAN_NHAM / (TY_LE_MAT_LAI_KHI_CHAN_NHAM + TY_LE_MAT_GOC_KHI_VO_NO)
ty_le_thap_nhat_10_nhom = df.groupby('DTI_Decile', observed=True)['Is_Default'].mean().min()
tiet_kiem_tu_choi_het = tinh_tiet_kiem_ty_dong(pd.Series(1, index=df.index))   # cờ = 1 cho mọi khách
print("\nBài 13: Kiểm tra giới hạn của chỉ số tiết kiệm ròng:")
print(f"   - Điểm hòa vốn PD = NIM / (NIM + LGD) = {diem_hoa_von * 100:.2f}%")
print(f"   - Tỷ lệ nợ xấu thấp nhất trong 10 nhóm DTI: {ty_le_thap_nhat_10_nhom * 100:.2f}%")
print(f"   - Nếu từ chối TOÀN BỘ danh mục: 'tiết kiệm' = {tiet_kiem_tu_choi_het:+.2f} tỷ VND "
      f"(so với {dong_tot_nhat['Tiet_Kiem_Ty_VND']:+.2f} tỷ của ngưỡng đã chọn)")
if ty_le_thap_nhat_10_nhom > diem_hoa_von:
    print("   -> CẢNH BÁO: mọi phân khúc đều trên điểm hòa vốn -> chỉ số tiết kiệm luôn tăng khi chặn thêm khách,")
    print("      nên KHÔNG dùng nó làm hàm mục tiêu. Cần bổ sung kỳ hạn vay (NIM x số năm) trước khi dùng cho quyết định.")
else:
    print("   -> Có phân khúc dưới điểm hòa vốn -> chỉ số tiết kiệm có thể dùng làm hàm mục tiêu tham khảo.")


# =============================================================================
# BƯỚC 4.3. SO SÁNH VỚI CÂY QUYẾT ĐỊNH
# Cây quyết định là thuật toán tự tìm quy tắc "Có/Không".
# So sánh 4 phương án bằng CÙNG một thước đo (F1) trên CÙNG dữ liệu:
#   - cây mặc định, cây "balanced" (coi trọng khách vỡ nợ hơn), quy tắc VÀ tốt nhất, quy tắc chính thức.
# =============================================================================
cac_bien_dua_vao_cay = ['Debt_To_Income', 'Past_Due_Times']
tong_so_khach_vo_no = int(df['Is_Default'].sum())


def cham_diem_phuong_an(ten_phuong_an, mo_ta_phuong_an, bi_gan_co):
    """Chấm một phương án gắn cờ: số khách bị cờ, Precision, Recall, F1."""
    ket_qua = cham_diem_luat(df['Is_Default'], bi_gan_co)
    return {'Phuong_Phap': ten_phuong_an, 'Nguong_Chon': mo_ta_phuong_an, 'So_Khach_Bi_Co': ket_qua['TP'] + ket_qua['FP'],
            'Precision_%': round(ket_qua['precision'] * 100, 2), 'Recall_%': round(ket_qua['recall'] * 100, 2),
            'So_No_Xau_Bat_Duoc': f"{ket_qua['TP']}/{tong_so_khach_vo_no} ca", 'F1_Toan_Bo': round(ket_qua['f1'], 4)}


# Bài 14: Huấn luyện hai cây (mặc định và class_weight='balanced') trên DTI và số lần trễ hạn, in luật mà
# hai cây tự tìm ra (export_text), rồi so sánh 4 phương án bằng cùng thước đo F1 trên toàn bộ dữ liệu:
# cây mặc định, cây balanced, quy tắc VÀ tốt nhất, quy tắc chính thức.
cay_mac_dinh = DecisionTreeClassifier(max_depth=2, random_state=42).fit(df[cac_bien_dua_vao_cay], df['Is_Default'])
cay_balanced = DecisionTreeClassifier(max_depth=2, random_state=42, class_weight='balanced').fit(df[cac_bien_dua_vao_cay], df['Is_Default'])
co_canh_bao_cay_mac_dinh = cay_mac_dinh.predict(df[cac_bien_dua_vao_cay])
co_canh_bao_cay_balanced = cay_balanced.predict(df[cac_bien_dua_vao_cay])
co_canh_bao_luat_chinh_thuc = gan_co_theo_luat(df, nguong_dti_chinh_thuc, nguong_tre_han_chinh_thuc, kieu_chinh_thuc)
dong_luat_kieu_va_tot_nhat = bang_xep_hang[bang_xep_hang['Loai_Luat'] == 'VÀ'].iloc[0]
nguong_va = (dong_luat_kieu_va_tot_nhat['DTI_Threshold'], int(dong_luat_kieu_va_tot_nhat['Past_Due_Threshold']))
co_canh_bao_luat_kieu_va_tot_nhat = gan_co_theo_luat(df, nguong_va[0], nguong_va[1], 'VÀ')

print("\nBài 14a: Luật của cây mặc định (ngưỡng xác suất 0.5): \n", export_text(cay_mac_dinh, feature_names=cac_bien_dua_vao_cay, decimals=3))
print("Bài 14b: Luật của cây class_weight='balanced': \n", export_text(cay_balanced, feature_names=cac_bien_dua_vao_cay, decimals=3))

bang_so_sanh_cac_phuong_an = pd.DataFrame([
    cham_diem_phuong_an('Cây quyết định (mặc định)', 'Xem luật cây mặc định ở trên', co_canh_bao_cay_mac_dinh),
    cham_diem_phuong_an("Cây quyết định (class_weight='balanced')", 'Xem luật cây balanced ở trên', co_canh_bao_cay_balanced),
    cham_diem_phuong_an('Grid Search - chỉ luật VÀ', viet_luat_thanh_cau(nguong_va[0], nguong_va[1], 'VÀ'), co_canh_bao_luat_kieu_va_tot_nhat),
    cham_diem_phuong_an('Grid Search VÀ + HOẶC (chính thức)', cau_mo_ta_luat_chinh_thuc, co_canh_bao_luat_chinh_thuc),
])
print("Bài 14c: Bảng đối chứng, cùng thước đo F1 trên toàn bộ dữ liệu: \n", bang_so_sanh_cac_phuong_an.to_string(index=False))

# Bài 15: Kiểm tra ngoài mẫu cho hai cây (học trên 4 phần, chấm trên phần còn lại, 5 lần).
# cross_validate tự làm vòng lặp 5 fold. Hai thước đo: F1, và tỷ lệ khách bị gắn cờ
# (= trung bình của dự đoán, vì 1 = bị cờ). In bảng từng phần, trung bình, và phương án có F1 cao nhất.
cac_thuoc_do_cho_cay = {'F1': 'f1', 'TyLeCo': make_scorer(lambda nhan_vo_no_that, du_doan: np.mean(du_doan))}
bang_ngoai_mau_cua_cay = pd.DataFrame({'Fold': range(1, 6)})
for ten_cay, trong_so_lop in [('Cay_MacDinh', None), ('Cay_Balanced', 'balanced')]:
    ket_qua_cross_validate = cross_validate(DecisionTreeClassifier(max_depth=2, random_state=42, class_weight=trong_so_lop),
                                            df[cac_bien_dua_vao_cay], df['Is_Default'], cv=bo_chia_5_phan,
                                            scoring=cac_thuoc_do_cho_cay)
    bang_ngoai_mau_cua_cay[f'F1_{ten_cay}'] = np.round(ket_qua_cross_validate['test_F1'], 4)
    bang_ngoai_mau_cua_cay[f'TyLeCo_{ten_cay}'] = np.round(ket_qua_cross_validate['test_TyLeCo'] * 100, 1)
bang_ngoai_mau_cua_cay = bang_ngoai_mau_cua_cay[['Fold', 'F1_Cay_MacDinh', 'TyLeCo_Cay_MacDinh', 'F1_Cay_Balanced', 'TyLeCo_Cay_Balanced']]
print("\nBài 15: Kiểm định ngoài mẫu cho cây quyết định (học trên train, chấm trên test): \n", bang_ngoai_mau_cua_cay.to_string(index=False))
print(f" - F1 ngoài mẫu: cây mặc định = {bang_ngoai_mau_cua_cay['F1_Cay_MacDinh'].mean():.4f} | "
      f"cây balanced = {bang_ngoai_mau_cua_cay['F1_Cay_Balanced'].mean():.4f} "
      f"(±{bang_ngoai_mau_cua_cay['F1_Cay_Balanced'].std(ddof=0):.4f}, gắn cờ TB {bang_ngoai_mau_cua_cay['TyLeCo_Cay_Balanced'].mean():.1f}% hồ sơ) "
      f"| Grid Search (Bài 12) = {f1_ngoai_mau:.4f}")

dong_phuong_an_f1_cao_nhat = bang_so_sanh_cac_phuong_an.loc[bang_so_sanh_cac_phuong_an['F1_Toan_Bo'].idxmax()]
dong_cay_mac_dinh = bang_so_sanh_cac_phuong_an.iloc[0]
print(f" - Phương án có F1 cao nhất: {dong_phuong_an_f1_cao_nhat['Phuong_Phap']} (F1 = {dong_phuong_an_f1_cao_nhat['F1_Toan_Bo']}).")
print(f"   Cây mặc định có Recall {dong_cay_mac_dinh['Recall_%']}% vì chỉ gắn nhãn khi xác suất vỡ nợ trong lá > 50% "
      f"(trong khi nợ xấu nền chỉ {df['Is_Default'].mean() * 100:.2f}%): lỗi do ngưỡng xác suất, không phải do thuật toán.")
print("   Ưu điểm thật của luật Grid Search: kiểm định được bằng Fisher + Bonferroni và giải trình được bằng 1 câu cho khách/thanh tra.")


# =============================================================================
# BƯỚC 5. GẮN CỜ RỦI RO CHO TỪNG KHÁCH
# High_Risk_Flag = 1 nếu khách thỏa quy tắc chính thức, 0 nếu không.
# =============================================================================

# Bài 16: Thêm cột High_Risk_Flag (1 nếu khách thỏa quy tắc chính thức, 0 nếu không).
# Với mỗi nhóm cờ, cho biết tổng số khách, số khách vỡ nợ, tỷ lệ vỡ nợ (%).
df['High_Risk_Flag'] = gan_co_theo_luat(df, nguong_dti_chinh_thuc, nguong_tre_han_chinh_thuc, kieu_chinh_thuc).astype(int)
bai_16 = df.groupby('High_Risk_Flag')['Is_Default'].agg(
    Tong_Khach='count',
    So_No_Xau='sum',
    Ty_Le_No_Xau=lambda x: round(x.mean() * 100, 2)
)
print(f"\nBài 16: Luật chính thức gán cho High_Risk_Flag: {cau_mo_ta_luat_chinh_thuc}")
print("        Đối soát tỷ lệ nợ xấu theo cờ rủi ro: \n", bai_16)


# =============================================================================
# BƯỚC 6A. PHÂN LUỒNG ĐỎ / VÀNG / XANH
#   Đỏ   : bị gắn cờ                                          -> chặn tự động
#   Xanh : không cờ, chưa trễ hạn lần nào, điểm tín dụng >= 580 -> duyệt tự động
#   Vàng : các khách còn lại                                   -> người thẩm định xem lại
# (Cần thêm điều kiện điểm tín dụng, nếu không Xanh và Vàng có tỷ lệ nợ xấu gần bằng nhau.)
# =============================================================================
CAC_MOC_DIEM_FICO = [0, 580, 670, 740, 851]   # các mốc điểm FICO (dùng cho cả luồng Xanh và xếp hạng A–E ở Bài 18)
NHAN_CAC_HANG = ['A - Rất tốt', 'B - Tốt', 'C - Trung bình', 'D - Dưới chuẩn', 'E - Rủi ro cao']
DIEM_TOI_THIEU_DE_VAO_LUONG_XANH = CAC_MOC_DIEM_FICO[1]   # = 580, dưới mốc này là nhóm điểm "Poor"; không khai báo số 580 riêng


def xac_dinh_luong_tham_dinh(row):
    """Nhận một dòng (một khách), trả về tên luồng."""
    if row['High_Risk_Flag'] == 1:
        return '1. Luồng Đỏ (Chặn / Từ chối tự động)'
    elif row['Past_Due_Times'] == 0 and row['Credit_Score'] >= DIEM_TOI_THIEU_DE_VAO_LUONG_XANH:
        return '3. Luồng Xanh (Phê duyệt tự động)'
    else:
        return '2. Luồng Vàng (Thẩm định chuyên sâu / Bù trừ VIP)'


# Bài 17: Phân khách vào 3 luồng Đỏ / Vàng / Xanh theo quy tắc ở trên. Với mỗi luồng cho biết
# số khách, số vỡ nợ, tỷ lệ vỡ nợ (%).
# apply(axis=1): chạy hàm trên từng dòng
df['Review_Routing'] = df.apply(xac_dinh_luong_tham_dinh, axis=1)
bai_17 = df.groupby('Review_Routing')['Is_Default'].agg(
    Tong_Khach='count',
    So_No_Xau='sum',
    Ty_Le_No_Xau=lambda x: round(x.mean() * 100, 2)
).reset_index()
print("\nBài 17: Phân luồng thẩm định 3 màu (traffic light routing): \n", bai_17.to_string(index=False))


# =============================================================================
# BƯỚC 6B. XẾP HẠNG TÍN DỤNG A–E
# Bước 1: hạng gốc theo điểm tín dụng: A >= 740, B 670–739, C 580–669, D < 580
# Bước 2: nếu khách bị gắn cờ thì HẠ 1 BẬC (A->B, B->C, C->D, D->E)
# (Hạ 1 bậc thay vì đẩy thẳng xuống E, để giữ đúng thứ tự rủi ro: nếu đẩy thẳng, E có thể có nợ xấu thấp hơn D.)
# =============================================================================

# Bài 18: Xếp hạng A–E. Hạng gốc theo điểm tín dụng với các mốc FICO [0, 580, 670, 740, 851]
# (khoảng đóng bên trái): từ 740 là A, 670-739 là B, 580-669 là C, dưới 580 là D.
# Khách bị gắn cờ thì hạ 1 bậc (tối đa tới E). Cho biết mỗi hạng: số khách, số vỡ nợ, tỷ lệ (%),
# và tỷ lệ vỡ nợ có tăng dần từ A đến E không (kiểm định rank ordering).
bac_goc_theo_diem = pd.cut(df['Credit_Score'], bins=CAC_MOC_DIEM_FICO, right=False, labels=False)   # 0 = dưới 580 ... 3 = từ 740
bac_tu_tot_den_xau = 3 - bac_goc_theo_diem                                      # đảo lại: 0 = A ... 3 = D
bac_sau_khi_ha_bac_neu_bi_co = (bac_tu_tot_den_xau + df['High_Risk_Flag']).clip(upper=4)   # cộng 1 nếu bị cờ, tối đa là E (4)
df['Credit_Rating'] = pd.Categorical([NHAN_CAC_HANG[int(b)] for b in bac_sau_khi_ha_bac_neu_bi_co],
                                     categories=NHAN_CAC_HANG, ordered=True)

bai_18 = df.groupby('Credit_Rating', observed=False)['Is_Default'].agg(
    Tong_Khach='count',
    So_No_Xau='sum',
    Ty_Le_No_Xau=lambda x: round(x.mean() * 100, 2)
).reset_index()
print("\nBài 18: Phân tầng rủi ro theo hạng tín dụng nội bộ (credit rating): \n", bai_18.to_string(index=False))

# Kiểm tra đúng thứ tự: tỷ lệ nợ xấu phải tăng dần từ A đến E
ty_le_theo_hang = bai_18.loc[bai_18['Tong_Khach'] > 0, 'Ty_Le_No_Xau']
if ty_le_theo_hang.is_monotonic_increasing:
    print(" - Kiểm định rank ordering: ĐẠT - tỷ lệ nợ xấu tăng dần từ Hạng A đến Hạng E.")
else:
    print(" - Kiểm định rank ordering: KHÔNG ĐẠT - có hạng tốt hơn nhưng nợ xấu cao hơn, cần hiệu chỉnh lại mốc điểm.")

# Bài 19: Bài 18 chỉ so sánh các con số, không biết chỗ chênh có đáng kể hay chỉ do may rủi (hạng ít khách
# thì mỗi khách vỡ nợ thêm hoặc bớt làm tỷ lệ đổi nhiều). Kiểm tra kỹ hơn: với từng cặp hạng liền kề
# (A-B, B-C, C-D, D-E), hạng tốt hơn có vỡ nợ ÍT HƠN hạng xấu hơn một cách đáng kể không?
# Dùng Fisher như Bài 8 (alternative='less': hàng 1 là hạng tốt hơn, nên hỏi "hạng tốt hơn có ít vỡ nợ hơn không").
# Chạy 4 cặp nên siết mức ý nghĩa: 0,05 chia 4 (Bonferroni, giống Bài 9).
muc_y_nghia_moi_cap = muc_y_nghia_goc / (len(NHAN_CAC_HANG) - 1)
ket_qua_bai_19 = []
for hang_tot, hang_xau in zip(NHAN_CAC_HANG[:-1], NHAN_CAC_HANG[1:]):
    nhan_hang_tot = df.loc[df['Credit_Rating'] == hang_tot, 'Is_Default']
    nhan_hang_xau = df.loc[df['Credit_Rating'] == hang_xau, 'Is_Default']
    if len(nhan_hang_tot) == 0 or len(nhan_hang_xau) == 0:
        continue                                   # hạng không có khách thì không so sánh được
    bang_2x2 = [[int(nhan_hang_tot.sum()), int(len(nhan_hang_tot) - nhan_hang_tot.sum())],
                [int(nhan_hang_xau.sum()), int(len(nhan_hang_xau) - nhan_hang_xau.sum())]]
    _, p_value = stats.fisher_exact(bang_2x2, alternative='less')
    ket_qua_bai_19.append({
        'Hang_Tot_Hon': hang_tot,
        'Hang_Xau_Hon': hang_xau,
        'Ty_Le_Tot_Hon_%': round(nhan_hang_tot.mean() * 100, 2),
        'Ty_Le_Xau_Hon_%': round(nhan_hang_xau.mean() * 100, 2),
        'p_value': f"{p_value:.2e}",
        'Tach_Ro': p_value < muc_y_nghia_moi_cap,
    })
bang_bai_19 = pd.DataFrame(ket_qua_bai_19)
print(f"\nBài 19: Hạng tốt hơn có vỡ nợ ít hơn hạng xấu hơn một cách đáng kể không (p < {muc_y_nghia_moi_cap:.4f})? \n",
      bang_bai_19.to_string(index=False))
so_cap_chua_tach_ro = int((~bang_bai_19['Tach_Ro']).sum())
if so_cap_chua_tach_ro == 0:
    print(" - Mọi cặp hạng liền kề đều tách rõ.")
else:
    print(f" - Có {so_cap_chua_tach_ro} cặp hạng chưa tách rõ: chênh lệch có thể chỉ do may rủi, nên thận trọng khi diễn giải.")


# =============================================================================
# BƯỚC 7. LƯU KẾT QUẢ
# Ghi ra file riêng (không ghi đè file đầu vào) để chạy lại bao nhiêu lần cũng ra cùng kết quả.
# encoding='utf-8-sig' giúp Excel hiển thị đúng tiếng Việt.
# =============================================================================

# Bài 20: Lưu bảng df (đã có đủ cột cờ rủi ro, hạng tín dụng, luồng thẩm định) ra file CSV cho file 05.
duong_dan_file_ket_qua = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'credit_risk_scored.csv')
df.to_csv(duong_dan_file_ket_qua, index=False, encoding='utf-8-sig')
print(f"\nBài 20: Đã lưu dữ liệu đầy đủ cờ rủi ro, credit rating và review routing vào: {duong_dan_file_ket_qua}")
print("        -> Chạy tiếp 05_xuat_bao_cao_powerbi.py để xuất các file cho dashboard Power BI.")
