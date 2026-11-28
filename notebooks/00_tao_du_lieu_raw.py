# =============================================================================
# TẠO DATASET TÀI CHÍNH / TÍN DỤNG (Credit Risk)
# =============================================================================
import numpy as np
import pandas as pd
import os
import sqlite3

np.random.seed(42)
n_samples = 32000   # số hồ sơ mô phỏng
TY_LE_THIEU_AGE = 40 / 1200      # tỷ lệ ô thiếu tuổi: 3,33%
TY_LE_THIEU_INCOME = 30 / 1200   # tỷ lệ ô thiếu thu nhập: 2,5%

loan_ids = [f"LN{10000 + i}" for i in range(n_samples)]
ages = np.random.normal(loc=36, scale=10, size=n_samples).astype(int)
ages = np.clip(ages, 20, 68)

income = np.random.exponential(scale=25000000, size=n_samples) + 8000000
loan_amount = income * np.random.uniform(1.5, 6.0, size=n_samples)

credit_score = np.random.normal(loc=650, scale=80, size=n_samples).astype(int)
credit_score = np.clip(credit_score, 300, 850)

loan_purpose = np.random.choice(
    ['Kinh doanh', 'Mua nha', 'Tieu dung', 'Mua xe', 'Y te'],
    size=n_samples,
    p=[0.35, 0.25, 0.20, 0.12, 0.08]
)

debt_to_income = (loan_amount / (income * 12)).round(2)
num_delinquencies = np.random.choice([0, 1, 2, 3, 4], size=n_samples, p=[0.70, 0.15, 0.08, 0.05, 0.02])

# Xác suất vỡ nợ (Loan Default - Rủi ro tín dụng)
prob_default = (
    0.35 * (debt_to_income > 0.45) +
    0.30 * (credit_score < 600) +
    0.25 * (num_delinquencies >= 2) +
    0.10 * (loan_purpose == 'Tieu dung')
)
prob_default = np.clip(prob_default, 0.05, 0.90)
is_default = (np.random.rand(n_samples) < prob_default).astype(int)

df = pd.DataFrame({
    'Loan_ID': loan_ids,
    'Age': ages,
    'Monthly_Income': income.round(-3),
    'Loan_Amount': loan_amount.round(-3),
    'Credit_Score': credit_score,
    'Loan_Purpose': loan_purpose,
    'Debt_To_Income': debt_to_income,
    'Past_Due_Times': num_delinquencies,
    'Is_Default': is_default  # 1: Vỡ nợ / Rủi ro cao, 0: Bình thường
})

# Cố tình đưa vào một tỷ lệ nhỏ dữ liệu thiếu (tuổi, thu nhập) để thực hành làm sạch dữ liệu
nan_indices_age = np.random.choice(n_samples, size=round(n_samples * TY_LE_THIEU_AGE), replace=False)
df.loc[nan_indices_age, 'Age'] = np.nan

nan_indices_income = np.random.choice(n_samples, size=round(n_samples * TY_LE_THIEU_INCOME), replace=False)
df.loc[nan_indices_income, 'Monthly_Income'] = np.nan

out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
os.makedirs(out_dir, exist_ok=True)
csv_out = os.path.join(out_dir, "credit_risk_raw.csv")
df.to_csv(csv_out, index=False, encoding='utf-8-sig')

# Nạp cùng dữ liệu vào SQLite (bảng 'loans') cho các bài SQL 01 & 02 — để pipeline tái lập được từ đầu
db_out = os.path.join(out_dir, "loans.db")
conn = sqlite3.connect(db_out)
df.to_sql("loans", conn, if_exists="replace", index=False)  # if_exists="replace": chạy lại không bị trùng bảng
conn.close()  # 'with sqlite3.connect()' chỉ commit chứ KHÔNG đóng kết nối, nên đóng thủ công

print(f"✅ Đã tạo dataset tài chính: {csv_out}")
print(f"✅ Đã nạp bảng 'loans' vào SQLite: {db_out}")
print(f"   Số dòng: {len(df)}, Tỷ lệ vỡ nợ (Rủi ro): {df['Is_Default'].mean()*100:.1f}%")
