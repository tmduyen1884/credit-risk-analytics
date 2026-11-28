# =============================================================================
# BÀI THỰC HÀNH SQL NÂNG CAO
# Kỹ thuật: CTE (Common Table Expressions) & Window Functions (RANK, ROW_NUMBER)
# =============================================================================
import os
import sqlite3
import pandas as pd

db_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'loans.db')
conn = sqlite3.connect(db_path)

def execute_and_print(title, query):
    print("\n" + "="*75)
    print(f"📌 {title}")
    print("="*75)
    df = pd.read_sql_query(query, conn)
    print(df.to_string(index=False))
    return df

# 1. WINDOW FUNCTION: Tìm Top 2 khoản vay có dư nợ cao nhất trong từng Mục Đích Vay
execute_and_print(
    "TOP 2 KHOẢN VAY LỚN NHẤT THEO TỪNG MỤC ĐÍCH (ROW_NUMBER OVER PARTITION BY)",
    """
    WITH RankedLoans AS (
        SELECT 
            Loan_ID,
            Loan_Purpose,
            Loan_Amount,
            Monthly_Income,
            Credit_Score,
            ROW_NUMBER() OVER (
                PARTITION BY Loan_Purpose 
                ORDER BY Loan_Amount DESC
            ) AS Rank_In_Purpose
        FROM loans
    )
    SELECT 
        Loan_Purpose,
        Rank_In_Purpose,
        Loan_ID,
        Loan_Amount,
        Monthly_Income,
        Credit_Score
    FROM RankedLoans
    WHERE Rank_In_Purpose <= 2;
    """
)

# 2. CTE & AGGREGATE: Phân tích danh mục nợ theo 4 nhóm thu nhập cố định (không phải ngũ phân vị/quintile)
#    Dùng mốc nửa mở [a, b) bằng toán tử < để không có khe hở hay chồng lấn giữa các nhóm.
#    Thu nhập bị thiếu được tách thành nhóm riêng thay vì loại bỏ âm thầm.
execute_and_print(
    "PHÂN TÍCH RỦI RO NỢ XẤU THEO CÁC NHÓM THU NHẬP (CTE + CASE WHEN)",
    """
    WITH IncomeSegments AS (
        SELECT 
            Loan_ID,
            Loan_Amount,
            Is_Default,
            CASE
                WHEN Monthly_Income IS NULL THEN '5. Thieu thu nhap'
                WHEN Monthly_Income < 15000000 THEN '1. Duoi 15 tr'
                WHEN Monthly_Income < 30000000 THEN '2. Tu 15 - duoi 30 tr'
                WHEN Monthly_Income < 50000000 THEN '3. Tu 30 - duoi 50 tr'
                ELSE '4. Tu 50 tr tro len'
            END AS Nhom_Thu_Nhap
        FROM loans
    )
    SELECT 
        Nhom_Thu_Nhap,
        COUNT(*) AS So_Luong_Khoan_Vay,
        SUM(Loan_Amount) AS Tong_Du_No,
        ROUND(AVG(Is_Default) * 100, 2) AS Ty_Le_No_Xau_Pct
    FROM IncomeSegments
    GROUP BY Nhom_Thu_Nhap
    ORDER BY Nhom_Thu_Nhap;
    """
)

# 3. ADVANCED RECONCILIATION: Phát hiện bất thường chéo (Cross-check Anomaly Detection)
execute_and_print(
    "ĐỐI SOÁT BẤT THƯỜNG: THU NHẬP CAO (>40tr) NHƯNG ĐIỂM TÍN DỤNG KÉM (<550)",
    """
    SELECT 
        Loan_ID,
        Age,
        Monthly_Income,
        Credit_Score,
        Debt_To_Income,
        Past_Due_Times,
        Is_Default
    FROM loans
    WHERE Monthly_Income > 40000000 
      AND Credit_Score < 550
    ORDER BY Monthly_Income DESC
    LIMIT 5;
    """
)

conn.close()

