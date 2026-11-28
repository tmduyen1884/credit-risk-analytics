# =============================================================================
# FILE THỰC HÀNH SQL NGÂN HÀNG
# =============================================================================
import os
import sqlite3
import pandas as pd

# Kết nối cơ sở dữ liệu
conn = sqlite3.connect(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'loans.db'))

def chay_sql(tieu_de, cau_lenh_sql):
    print("\n" + "="*80)
    print(f"📝 {tieu_de}")
    print("="*80)
    try:
        ket_qua = pd.read_sql_query(cau_lenh_sql, conn)
        if len(ket_qua) == 0:
            print("Khong co ban ghi nao thoa man dieu kien.")
        else:
            print(ket_qua.to_string(index=False))
    except Exception as e:
        print(f"❌ Loi cu phap SQL: {e}")

# =============================================================================
# 1. BÀI THỰC HÀNH 1: ĐỐI SOÁT TÍNH TOÀN VẸN CỦA DỮ LIỆU
# =============================================================================
sql_1 = """
SELECT 
    COUNT(*) AS Tong_So_Ho_So,
    SUM(CASE WHEN Age IS NULL THEN 1 ELSE 0 END) AS Thieu_Tuoi,
    SUM(CASE WHEN Monthly_Income IS NULL THEN 1 ELSE 0 END) AS Thieu_Thu_Nhap,
    SUM(CASE WHEN Monthly_Income <= 0 THEN 1 ELSE 0 END) AS Loi_Thu_Nhap_Am,
    SUM(CASE WHEN Loan_Amount <= 0 THEN 1 ELSE 0 END) AS Loi_Khoan_Vay_Am
FROM loans;
"""
chay_sql("BÀI 1: BÁO CÁO ĐỐI SOÁT TÍNH TOÀN VẸN CƠ SỞ DỮ LIỆU", sql_1)

# =============================================================================
# 2. BÀI THỰC HÀNH 2: TỶ LỆ NỢ XẤU THEO MỤC ĐÍCH VAY
# =============================================================================
sql_2 = """
SELECT 
    Loan_Purpose AS Muc_Dich_Vay,
    COUNT(*) AS So_Luong_Vay,
    ROUND(SUM(Loan_Amount) / 1000000000.0, 2) AS Tong_Du_No_Ty_VND,
    SUM(Is_Default) AS So_Ca_No_Xau,
    ROUND(AVG(Is_Default) * 100.0, 2) AS Ty_Le_No_Xau_Pct,
    ROUND(AVG(Debt_To_Income), 2) AS DTI_Binh_Quan
FROM loans
GROUP BY Loan_Purpose
ORDER BY Ty_Le_No_Xau_Pct DESC;
"""
chay_sql("BÀI 2: DANH MỤC CHO VAY & TỶ LỆ NỢ XẤU THEO MỤC ĐÍCH VAY", sql_2)

# =============================================================================
# 3. BÀI THỰC HÀNH 3: PHÂN TẦNG TÍN DỤNG THEO MỐC ĐIỂM BẰNG CASE WHEN
# =============================================================================
sql_3 = """
SELECT 
    CASE 
        WHEN Credit_Score >= 740 THEN '1. Tot (>=740)'
        WHEN Credit_Score >= 670 THEN '2. Kha (670-739)'
        WHEN Credit_Score >= 580 THEN '3. Trung binh (580-669)'
        ELSE '4. Kem (<580)'
    END AS Hang_Tin_Dung,
    COUNT(*) AS So_Luong_Khach,
    ROUND(AVG(Is_Default) * 100.0, 2) AS Ty_Le_No_Xau_Pct,
    ROUND(AVG(Monthly_Income) / 1000000.0, 1) AS Thu_Nhap_TB_Trieu_VND
FROM loans
GROUP BY 
    CASE 
        WHEN Credit_Score >= 740 THEN '1. Tot (>=740)'
        WHEN Credit_Score >= 670 THEN '2. Kha (670-739)'
        WHEN Credit_Score >= 580 THEN '3. Trung binh (580-669)'
        ELSE '4. Kem (<580)'
    END
ORDER BY Hang_Tin_Dung;
"""
chay_sql("BÀI 3: PHÂN TẦNG RỦI RO THEO MỐC ĐIỂM TÍN DỤNG (KIỂU FICO)", sql_3)

# =============================================================================
# 4. BÀI THỰC HÀNH 4: TOP 5 KHÁCH HÀNG NỢ XẤU CÓ ĐÒN BẨY CAO NHẤT
# Yêu cầu: Tìm 5 khách hàng có tỷ lệ đòn bẩy DTI cao nhất trong nhóm nợ xấu (Is_Default = 1)
# =============================================================================
sql_bai_tap = """
SELECT 
    Loan_ID,
    Age,
    ROUND(Monthly_Income / 1000000.0, 1) AS Thu_Nhap_Trieu,
    ROUND(Loan_Amount / 1000000.0, 1) AS So_Tien_Vay_Trieu,
    Debt_To_Income,
    Past_Due_Times,
    Loan_Purpose
FROM loans
WHERE Is_Default = 1
ORDER BY Debt_To_Income DESC
LIMIT 5;
"""
chay_sql("BÀI 4: TOP 5 KHÁCH HÀNG NỢ XẤU CÓ ĐÒN BẨY CAO NHẤT", sql_bai_tap)

conn.close()
