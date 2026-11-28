# =============================================================================
# BÀI 5: TRỰC QUAN HÓA & EXPORT SANG POWER BI / DASHBOARD
# =============================================================================
# Mục tiêu:
#   - Tạo bảng biểu trực quan hóa (Power BI / Tableau)
#   - Phân tích rủi ro phục vụ báo cáo quản trị / phòng chống gian lận
# =============================================================================

import os
import pandas as pd

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
scored_csv = os.path.join(base_dir, "data", "credit_risk_scored.csv")
dashboard_dir = os.path.join(base_dir, "dashboard")
os.makedirs(dashboard_dir, exist_ok=True)

df = pd.read_csv(scored_csv)

# 1. Báo cáo Tóm tắt Rủi ro theo Mục đích Vay
# NPL theo số hồ sơ (count) và NPL theo dư nợ (amount) là 2 chỉ số KHÁC NHAU — xuất cả hai để đối chiếu với DAX.
summary_purpose = df.groupby('Loan_Purpose').agg(
    Tong_Khoan_Vay=('Loan_ID', 'count'),
    Tong_Du_No_VND=('Loan_Amount', 'sum'),
    So_Khoan_No_Xau=('Is_Default', 'sum'),
    Ty_Le_No_Xau_Pct=('Is_Default', lambda x: round(x.mean() * 100, 2)),
    DTI_Trung_Binh=('Debt_To_Income', lambda x: round(x.mean(), 4))
).reset_index()
du_no_xau = df[df['Is_Default'] == 1].groupby('Loan_Purpose')['Loan_Amount'].sum()
summary_purpose['NPL_Theo_Du_No_Pct'] = (summary_purpose['Loan_Purpose'].map(du_no_xau).fillna(0)
                                         / summary_purpose['Tong_Du_No_VND'] * 100).round(2)
summary_purpose = summary_purpose.sort_values('NPL_Theo_Du_No_Pct', ascending=False)

summary_purpose_path = os.path.join(dashboard_dir, "rpt_risk_by_purpose.csv")
summary_purpose.to_csv(summary_purpose_path, index=False, encoding='utf-8-sig')

# 2. Báo cáo Phân tầng Điểm Tín Dụng & Cảnh báo Nợ xấu
summary_rating = df.groupby('Credit_Rating').agg(
    So_Khach_Hang=('Loan_ID', 'count'),
    Thu_Nhap_TB=('Monthly_Income', lambda x: round(x.mean(), 0)),
    Ty_Le_No_Xau_Pct=('Is_Default', lambda x: round(x.mean() * 100, 2))
).reset_index()  # nhãn 'A - ...' đến 'E - ...' nên groupby đã tự sắp đúng thứ tự A -> E

# 3. Các con số KPI để đối chiếu với thẻ (Card) trên dashboard Power BI
tong_du_no = df['Loan_Amount'].sum()
print("📌 SỐ LIỆU ĐỐI CHIẾU CHO DASHBOARD (phải khớp với các measure DAX):")
print(f"   - Total_Loan_Amount        : {tong_du_no/1e9:.2f} tỷ VND")
print(f"   - NPL_Ratio (theo dư nợ)   : {df.loc[df['Is_Default'] == 1, 'Loan_Amount'].sum()/tong_du_no*100:.2f}%")
print(f"   - Tỷ lệ nợ xấu (theo số hồ sơ): {df['Is_Default'].mean()*100:.2f}%")
print(f"   - High_Risk_Customer_Rate  : {df['High_Risk_Flag'].mean()*100:.2f}%")
print(df['Review_Routing'].value_counts().sort_index().to_string())

summary_rating_path = os.path.join(dashboard_dir, "rpt_risk_by_rating.csv")
summary_rating.to_csv(summary_rating_path, index=False, encoding='utf-8-sig')

# 4. Export toàn bộ dữ liệu đã kèm nhãn rủi ro để import trực tiếp vào Power BI
powerbi_dataset_path = os.path.join(dashboard_dir, "credit_risk_for_powerbi.csv")
df.to_csv(powerbi_dataset_path, index=False, encoding='utf-8-sig')

print("✅ Đã xuất dữ liệu sẵn sàng cho Power BI:")
print(f"   1. {summary_purpose_path}")
print(f"   2. {summary_rating_path}")
print(f"   3. {powerbi_dataset_path}")
print("\n📊 Bạn có thể mở Power BI Desktop -> 'Get Data' -> 'Text/CSV' và chọn file số 3 để kéo thả dashboard ngay!")
