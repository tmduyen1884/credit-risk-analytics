English version: [README.md](README.md)

# Phân tích rủi ro tín dụng trên danh mục cho vay bán lẻ (dữ liệu mô phỏng)

[![pipeline](https://github.com/tmduyen1884/credit-risk-analytics/actions/workflows/pipeline.yml/badge.svg)](https://github.com/tmduyen1884/credit-risk-analytics/actions/workflows/pipeline.yml)

Dự án cá nhân: dựng một quy trình phân tích từ dữ liệu thô đến dashboard cho một danh mục khoản vay bán lẻ **mô phỏng** gồm 32.000 hồ sơ. Quy trình gồm đối soát và làm sạch dữ liệu, tìm yếu tố dự báo nợ xấu, đề xuất luật cảnh báo sớm, xếp hạng khách hàng A–E, phân luồng thẩm định 3 màu, dashboard Power BI và mô hình dữ liệu dạng sao (star schema).

## Lưu ý quan trọng (đọc trước)

1. **Dữ liệu là mô phỏng.** File `notebooks/00_tao_du_lieu_raw.py` tự sinh dữ liệu bằng Python (`numpy`, `seed = 42`). Đây không phải số liệu của ngân hàng thật, nên các kết quả chỉ có ý nghĩa để minh họa phương pháp, không dùng để kết luận về thực tế.
2. **Dự án được làm với sự hỗ trợ của các công cụ AI** (trợ lý lập trình).
3. **Phát hiện một phần chỉ là diễn lại cách sinh dữ liệu.** Bộ sinh dữ liệu tăng xác suất vỡ nợ khi DTI trên 0,45, điểm tín dụng dưới 600, số lần quá hạn từ 2 trở lên hoặc mục đích vay là tiêu dùng. Vì vậy luật tìm được ("DTI trên 0,46 hoặc quá hạn từ 2 lần") phần lớn là tìm lại các điều kiện đã cài sẵn. Dự án minh họa quy trình làm việc (kiểm định, chọn luật, kiểm tra lại), không phải phát hiện mới về rủi ro tín dụng.
4. **Tên file và các bước:** một số tên script/file là tiếng Việt không dấu (ví dụ `01_sql_doi_soat_ngan_hang.py`), và các bước thực hành trong script được đánh nhãn "Bài 1, Bài 2..." theo dạng bài tập. Đó là các bước làm bài tập, không phải một khóa học.

## Cấu trúc thư mục

| Thư mục / file | Nội dung |
|---|---|
| `notebooks/00` – `06` | 7 script chạy theo thứ tự (tạo dữ liệu, SQL, làm sạch, mô hình, xuất báo cáo, mô hình dữ liệu dạng sao) |
| `sql/queries.sql` | Bộ truy vấn SQL thực hành trên bảng `loans` |
| `dashboard/` | File Power BI `credit_risk_dashboard.pbix`, ảnh `dashboard_screenshot.png`, dữ liệu CSV cho dashboard, công thức DAX, các bảng mô hình sao trong `star_schema/` |
| `data/` | Được tạo ra khi chạy script (không đưa vào kho mã) |

## Cách chạy

Môi trường đã dùng: Python 3.14 và các thư viện trong `requirements.txt`.

```
pip install -r requirements.txt
cd notebooks
python 00_tao_du_lieu_raw.py
python 01_sql_doi_soat_ngan_hang.py
python 02_sql_nang_cao_window_functions.py
python 03_kham_pha_va_lam_sach_data.py
python 04_mo_hinh_du_bao_rui_ro_ml.py
python 05_xuat_bao_cao_powerbi.py
python 06_xuat_mo_hinh_sao_data_modeling.py
```

Chạy lại cho cùng kết quả (hạt giống ngẫu nhiên cố định). Đường dẫn trong script đều tính từ thư mục dự án, không phụ thuộc vị trí đặt thư mục.

## Kết quả chính (trên dữ liệu mô phỏng)

1. **Đối soát dữ liệu:** 800 hồ sơ thiếu thu nhập được khôi phục từ tỷ lệ nợ/thu nhập có sẵn, sai số phần trăm tuyệt đối trung bình (MAPE) 0,93% (so với 30,85% khi ước lượng bằng hồi quy). Khôi phục gần như chính xác vì DTI được định nghĩa bằng khoản vay / (thu nhập tháng x 12) nên có thể suy ngược ra thu nhập; sai số còn lại chỉ do DTI đã được làm tròn.
2. **Yếu tố dự báo nợ xấu mạnh nhất:** điểm tín dụng, tỷ lệ nợ/thu nhập, số lần trễ hạn. Nhóm 10% khách có tỷ lệ nợ/thu nhập cao nhất có nợ xấu 47,55%, so với 19,69% mức chung.
3. **Luật cảnh báo sớm:** "tỷ lệ nợ/thu nhập trên 0,46 hoặc trễ hạn từ 2 lần". Luật gắn cờ 23,9% hồ sơ. Nhóm bị gắn cờ có nợ xấu 40,84%, nhóm còn lại 13,04%. Luật bắt được 49,62% số hồ sơ nợ xấu. Luật được chọn từ 80 phương án và kiểm tra lại trên dữ liệu không dùng để chọn (điểm F1 0,448 ± 0,011).
4. **Thang xếp hạng A–E:** nợ xấu tăng từ 5,98% (hạng A) lên 62,59% (hạng E); hạng tốt hơn luôn có nợ xấu thấp hơn hạng kém hơn liền kề.
5. **Phân luồng 3 màu:** luồng xanh (phê duyệt tự động) chiếm 50,6% hồ sơ, có nợ xấu 8,57% so với 19,69% mức chung.

## Dashboard Power BI

![Dashboard](dashboard/dashboard_screenshot.png)

- 4 chỉ số: tổng dư nợ, nợ xấu theo dư nợ (21,69%), nợ xấu theo số hồ sơ (19,69%), tỷ lệ hồ sơ nguy cơ cao (23,92%).
- 3 biểu đồ: nợ xấu theo mục đích vay, nợ xấu theo hạng tín dụng, phân luồng thẩm định.
- Công thức DAX nằm trong `dashboard/DAX_measures.txt`.
- File `.pbix` được dựng trên mô hình sao bên dưới (1 bảng fact và 4 bảng dimension), chứa sẵn dữ liệu đã nạp. Nếu bấm Refresh, hãy trỏ lại 5 nguồn tới các file trong `dashboard/star_schema/` trên máy của bạn.

## Mô hình dữ liệu dạng sao (star schema)

`notebooks/06_xuat_mo_hinh_sao_data_modeling.py` tách bảng phẳng `credit_risk_for_powerbi` (14 cột) thành 1 bảng fact và 4 bảng dimension. Power BI và SQL lọc, nối bảng qua các khóa, không phải lặp lại chữ trên từng dòng.

```
Dim_Purpose   Dim_Rating   Dim_Routing   Dim_DTI
  (5 dòng)     (5 dòng)     (3 dòng)    (10 dòng)
      |            |            |            |
      +------------+-----+------+------------+
                         |
                    Fact_Loan
          (32.000 dòng, mỗi dòng 1 khoản vay)
```

| Bảng | Số dòng | Khóa | Nội dung |
|---|---|---|---|
| `Fact_Loan` | 32.000 | `Loan_ID`; khóa ngoại `Purpose_Key`, `Rating_Key`, `Routing_Key`, `DTI_Key` | mỗi dòng 1 khoản vay: thu nhập, số tiền vay, điểm tín dụng, DTI, số lần trễ hạn, cờ vỡ nợ, cờ nguy cơ cao |
| `Dim_Purpose` | 5 | `Purpose_Key` | mục đích vay |
| `Dim_Rating` | 5 | `Rating_Key` (1 = A ... 5 = E) | hạng tín dụng A–E |
| `Dim_Routing` | 3 | `Routing_Key` (1 = Đỏ ... 3 = Xanh) | luồng thẩm định |
| `Dim_DTI` | 10 | `DTI_Key` (1 = thấp nhất ... 10 = cao nhất) | nhóm DTI kèm DTI nhỏ nhất và lớn nhất |

Mỗi bảng dimension nối với `Fact_Loan` bằng cột khóa cùng tên (quan hệ 1 - nhiều).

Script tự kiểm tra mô hình trước khi lưu và dừng với lỗi nếu có kiểm tra không đạt: số dòng không đổi, tổng dư nợ không đổi, khóa duy nhất, không có khóa rỗng, và nối ngược các bảng ra lại đúng các cột chữ ban đầu. Script cũng nạp 5 bảng vào `data/loans.db` và xác nhận một câu `JOIN` trong SQL cho cùng tỷ lệ nợ xấu theo mục đích vay như bảng phẳng.

Cách dùng:
- **Power BI:** Get Data, Text/CSV, nạp lần lượt từng file trong 5 file ở `dashboard/star_schema/` (mỗi lần chọn 1 file), rồi kiểm tra quan hệ ở Model view (Power BI thường tự nhận theo tên cột khóa trùng nhau; nếu chưa có thì tạo).
- **SQL:** Câu 6 trong `sql/queries.sql` nối `Fact_Loan` với `Dim_Purpose` và `Dim_Rating`.
- File `.pbix` trong repo được dựng trên mô hình sao này: 4 quan hệ nhiều-một (lọc một chiều) từ các dimension về `Fact_Loan`, công thức DAX nằm trong `dashboard/DAX_measures.txt`. Bảng phẳng `credit_risk_for_powerbi.csv` được giữ lại để tham khảo.

## Hạn chế

1. Dữ liệu mô phỏng (xem mục "Lưu ý quan trọng").
2. Với 32.000 hồ sơ, cả 80/80 luật đều vượt hiệu chỉnh Bonferroni, nên kiểm định ý nghĩa thống kê không còn dùng để chọn luật; luật được chọn theo điểm F1 trên dữ liệu kiểm tra riêng.
3. Cây quyết định có trọng số (F1 0,457) nhỉnh hơn luật đã chọn (0,448) một chút. Luật được giữ vì giải thích được bằng một câu.
4. Chỉ số "tiết kiệm ròng" (dựa trên giả định LGD 70%, NIM 4%) **không dùng làm mục tiêu tối ưu**, vì từ chối toàn bộ danh mục cho kết quả cao hơn luật đã chọn.
5. Kết quả kiểm định liên quan đến dữ liệu thiếu tuổi (p = 0,0379) chỉ là trùng hợp, vì các ô thiếu được tạo ngẫu nhiên.
6. Luật gắn cờ gần một phần tư danh mục, nên cần cân nhắc tải công việc cho khâu thẩm định thủ công.
