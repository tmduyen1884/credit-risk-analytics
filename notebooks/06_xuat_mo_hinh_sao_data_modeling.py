# =============================================================================
# FILE 06: DATA MODELING - TÁCH BẢNG PHẲNG THÀNH MÔ HÌNH SAO (STAR SCHEMA)
# =============================================================================
# Câu hỏi: bảng phẳng credit_risk_for_powerbi (14 cột) có thể tách thành các bảng
#          gọn hơn, nối với nhau bằng khóa, để Power BI và SQL dùng được không?
#
# Ví dụ quán cà phê: thay vì ghi "tên món, giá" lặp lại trên mọi dòng hóa đơn,
# ta ghi hóa đơn (FACT) chỉ có "mã món", và có một bảng thực đơn (DIMENSION) tra mã.
#
# Mô hình tạo ra (1 fact + 4 dimension):
#   Fact_Loan     : mỗi dòng 1 khoản vay (số liệu + 4 cột khóa)
#   Dim_Purpose   : mục đích vay                (Purpose_Key)
#   Dim_Rating    : xếp hạng tín dụng A-E       (Rating_Key, 1 = A ... 5 = E)
#   Dim_Routing   : luồng thẩm định Đỏ/Vàng/Xanh (Routing_Key, 1 = Đỏ ... 3 = Xanh)
#   Dim_DTI       : 10 nhóm DTI                 (DTI_Key, 1 = thấp nhất ... 10 = cao nhất)
#
# Mỗi bài có mô tả yêu cầu ở dòng chú thích, code ngắn, rồi print kết quả có nhãn "Bài N".
#
# Đầu vào : data/credit_risk_scored.csv   (từ file 04)
# Đầu ra  : dashboard/star_schema/*.csv   (5 file, nạp vào Power BI bằng Get Data)
#           data/loans.db                 (thêm 5 bảng cùng tên, để chạy SQL JOIN ở Bài 7)
#
# TỪ ĐIỂN:
#   fact table     : bảng ghi sự kiện / số liệu (ở đây: khoản vay), nhiều dòng
#   dimension table: bảng tra cứu mô tả (mục đích, hạng...), ít dòng, mỗi giá trị 1 dòng
#   primary key    : cột có giá trị duy nhất ở mỗi dòng của bảng đó (vd Purpose_Key trong Dim_Purpose)
#   foreign key    : cột trong fact trỏ về primary key của dimension (vd Purpose_Key trong Fact_Loan)
# =============================================================================

import os
import sqlite3
import pandas as pd

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
scored_csv = os.path.join(base_dir, "data", "credit_risk_scored.csv")
out_dir = os.path.join(base_dir, "dashboard", "star_schema")
db_path = os.path.join(base_dir, "data", "loans.db")
os.makedirs(out_dir, exist_ok=True)

df = pd.read_csv(scored_csv)
print("Bảng phẳng ban đầu:", df.shape)


def tao_dim(bang, ten_cot, ten_khoa, thu_tu=None):
    """Tạo bảng dimension: mỗi giá trị khác nhau của ten_cot là 1 dòng, kèm khóa số 1, 2, 3...
    thu_tu: danh sách giá trị theo thứ tự mong muốn (khóa 1 là phần tử đầu). Nếu None thì sắp theo chữ cái."""
    gia_tri = thu_tu if thu_tu is not None else sorted(bang[ten_cot].unique())
    dim = pd.DataFrame({ten_khoa: range(1, len(gia_tri) + 1), ten_cot: list(gia_tri)})
    return dim


# Bài 1: Tạo Dim_Purpose (mục đích vay) và Dim_Rating (hạng A-E).
# Dim_Rating phải đi theo thứ tự A -> E (khóa 1 = A), không sắp theo chữ cái của nhãn đầy đủ.
dim_purpose = tao_dim(df, 'Loan_Purpose', 'Purpose_Key')
thu_tu_hang = sorted(df['Credit_Rating'].unique())          # nhãn bắt đầu bằng 'A -', 'B -'... nên sắp chữ cái = đúng A -> E
dim_rating = tao_dim(df, 'Credit_Rating', 'Rating_Key', thu_tu_hang)
print("\nBài 1: Dim_Purpose và Dim_Rating:\n", dim_purpose.to_string(index=False), "\n", dim_rating.to_string(index=False))

# Bài 2: Tạo Dim_Routing (3 luồng). Nhãn đã có số đứng đầu ('1. Luồng Đỏ...'), sắp chữ cái là đúng thứ tự.
dim_routing = tao_dim(df, 'Review_Routing', 'Routing_Key')
print("\nBài 2: Dim_Routing:\n", dim_routing.to_string(index=False))

# Bài 3: Tạo Dim_DTI (10 nhóm). Nhãn là chữ ('Decile 10 (Top 100%)') nên sắp chữ cái sẽ SAI
# (Decile 10 đứng sau Decile 1). Lấy số trong nhãn làm khóa để đúng thứ tự 1..10,
# kèm DTI nhỏ nhất và lớn nhất của từng nhóm.
dim_dti = (df.groupby('DTI_Decile', observed=True)['Debt_To_Income']
             .agg(DTI_Min='min', DTI_Max='max').reset_index())
dim_dti['DTI_Key'] = dim_dti['DTI_Decile'].str.extract(r'Decile (\d+)', expand=False).astype(int)
dim_dti = dim_dti.sort_values('DTI_Key').reset_index(drop=True)[['DTI_Key', 'DTI_Decile', 'DTI_Min', 'DTI_Max']]
print("\nBài 3: Dim_DTI (khóa 1..10 đúng thứ tự):\n", dim_dti.to_string(index=False))

# Bài 4: Tạo Fact_Loan: thay 4 cột chữ bằng 4 cột khóa số (foreign key), giữ nguyên các cột số liệu.
# Dùng .map(dict) (tra từ điển) thay vì merge để chắc chắn không đổi thứ tự dòng và không nhân đôi dòng.
tra_khoa = {
    'Purpose_Key': ('Loan_Purpose', dim_purpose),
    'Rating_Key': ('Credit_Rating', dim_rating),
    'Routing_Key': ('Review_Routing', dim_routing),
    'DTI_Key': ('DTI_Decile', dim_dti),
}
fact = df.copy()
for ten_khoa, (cot_chu, dim) in tra_khoa.items():
    tu_dien = dict(zip(dim[cot_chu], dim[ten_khoa]))
    fact[ten_khoa] = fact[cot_chu].map(tu_dien)
cac_cot_fact = ['Loan_ID', 'Purpose_Key', 'Rating_Key', 'Routing_Key', 'DTI_Key',
                'Age', 'Monthly_Income', 'Loan_Amount', 'Credit_Score', 'Debt_To_Income',
                'Past_Due_Times', 'Is_Default', 'Income_Imputed', 'High_Risk_Flag']
fact = fact[cac_cot_fact]
print("\nBài 4: Fact_Loan:", fact.shape, "| 3 dòng đầu:\n", fact.head(3).to_string(index=False))

# Bài 5: Kiểm tra mô hình không làm sai dữ liệu (làm trước khi lưu):
#   (a) số dòng fact = số dòng bảng phẳng,
#   (b) tổng Loan_Amount không đổi (sai lệch dưới 1 đồng, vì cộng số thực có thể lệch rất nhỏ),
#   (c) Loan_ID duy nhất, mỗi khóa trong dimension duy nhất,
#   (d) không có khóa rỗng (mọi khoản vay đều tra được dimension),
#   (e) "nối ngược" fact với 4 dimension thì ra lại đúng 4 cột chữ ban đầu.
kiem_tra = {
    '(a) Số dòng fact = bảng phẳng': len(fact) == len(df),
    '(b) Tổng Loan_Amount không đổi': abs(fact['Loan_Amount'].sum() - df['Loan_Amount'].sum()) < 1,
    '(c1) Loan_ID duy nhất': fact['Loan_ID'].is_unique,
    '(c2) Khóa các dimension duy nhất': all(d[k].is_unique for k, (_, d) in tra_khoa.items()),
    '(d) Không có khóa rỗng': int(fact[list(tra_khoa)].isna().sum().sum()) == 0,
}
noi_nguoc = fact
for ten_khoa, (cot_chu, dim) in tra_khoa.items():
    noi_nguoc = noi_nguoc.merge(dim[[ten_khoa, cot_chu]], on=ten_khoa, how='left')
noi_nguoc = noi_nguoc.set_index('Loan_ID')
goc = df.set_index('Loan_ID')
kiem_tra['(e) Nối ngược ra lại 4 cột chữ ban đầu'] = all(
    (noi_nguoc.loc[goc.index, cot].astype(str) == goc[cot].astype(str)).all()
    for cot, _ in tra_khoa.values())
print("\nBài 5: Kiểm tra mô hình:")
for ten, dat in kiem_tra.items():
    print(f"   - {ten}: {'ĐẠT' if dat else 'KHÔNG ĐẠT'}")
assert all(kiem_tra.values()), "Mô hình sao KHÔNG khớp bảng phẳng, dừng lại, không lưu file."

# Bài 6: Lưu 5 bảng ra dashboard/star_schema/ (utf-8-sig để Excel / Power BI đọc đúng tiếng Việt).
cac_bang = {'Fact_Loan': fact, 'Dim_Purpose': dim_purpose, 'Dim_Rating': dim_rating,
            'Dim_Routing': dim_routing, 'Dim_DTI': dim_dti}
print("\nBài 6: Đã lưu:")
for ten_bang, bang in cac_bang.items():
    duong_dan = os.path.join(out_dir, f"{ten_bang}.csv")
    bang.to_csv(duong_dan, index=False, encoding='utf-8-sig')
    print(f"   - {duong_dan}  ({len(bang)} dòng)")

# Bài 7: Chứng minh mô hình dùng được trong SQL. Nạp 5 bảng vào SQLite (data/loans.db, cạnh bảng phẳng 'loans'),
# tính tỷ lệ nợ xấu theo mục đích vay bằng JOIN Fact_Loan với Dim_Purpose, rồi so với kết quả
# tính trực tiếp trên bảng phẳng. Hai kết quả phải giống hệt nhau.
conn = sqlite3.connect(db_path)
for ten_bang, bang in cac_bang.items():
    bang.to_sql(ten_bang, conn, if_exists='replace', index=False)
sql_join = """
SELECT p.Loan_Purpose,
       COUNT(*) AS So_Khoan_Vay,
       ROUND(AVG(f.Is_Default) * 100.0, 2) AS Ty_Le_No_Xau_Pct
FROM Fact_Loan f
JOIN Dim_Purpose p ON f.Purpose_Key = p.Purpose_Key
GROUP BY p.Loan_Purpose
ORDER BY p.Loan_Purpose;
"""
ket_qua_join = pd.read_sql_query(sql_join, conn)
conn.close()
ket_qua_phang = (df.groupby('Loan_Purpose')['Is_Default']
                   .agg(So_Khoan_Vay='count', Ty_Le_No_Xau_Pct=lambda x: round(x.mean() * 100, 2))
                   .reset_index().sort_values('Loan_Purpose').reset_index(drop=True))
giong_nhau = (ket_qua_join['Loan_Purpose'].tolist() == ket_qua_phang['Loan_Purpose'].tolist()
              and ket_qua_join['So_Khoan_Vay'].tolist() == ket_qua_phang['So_Khoan_Vay'].tolist()
              and (ket_qua_join['Ty_Le_No_Xau_Pct'] - ket_qua_phang['Ty_Le_No_Xau_Pct']).abs().max() < 0.005)
print("\nBài 7: Tỷ lệ nợ xấu theo mục đích vay, tính bằng SQL JOIN trên mô hình sao:\n", ket_qua_join.to_string(index=False))
print(f"   - Đối chiếu với bảng phẳng: {'ĐẠT (giống hệt)' if giong_nhau else 'KHÔNG ĐẠT'}")
assert giong_nhau, "Kết quả JOIN khác kết quả trên bảng phẳng."

print("\n   -> Power BI: Get Data -> Text/CSV, nạp lần lượt 5 file, rồi tạo quan hệ ở Model view")
print("      (mỗi bảng dimension nối với Fact_Loan bằng cột khóa cùng tên, quan hệ 1 - nhiều).")
