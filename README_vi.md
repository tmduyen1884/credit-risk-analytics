English version: [README.md](README.md)

# Phân tích rủi ro tín dụng trên danh mục cho vay bán lẻ (dữ liệu mô phỏng)

Dự án cá nhân: dựng một quy trình phân tích từ dữ liệu thô đến dashboard cho một danh mục khoản vay bán lẻ **mô phỏng** gồm 32.000 hồ sơ. Quy trình gồm đối soát và làm sạch dữ liệu, tìm yếu tố dự báo nợ xấu, đề xuất luật cảnh báo sớm, xếp hạng khách hàng A–E, phân luồng thẩm định 3 màu, và dashboard Power BI.

## Lưu ý quan trọng (đọc trước)

1. **Dữ liệu là mô phỏng.** File `notebooks/00_tao_du_lieu_raw.py` tự sinh dữ liệu bằng Python (`numpy`, `seed = 42`). Đây không phải số liệu của ngân hàng thật, nên các kết quả chỉ có ý nghĩa để minh họa phương pháp, không dùng để kết luận về thực tế.
2. **Dự án được làm với sự hỗ trợ của các công cụ AI** (trợ lý lập trình).
3. Cách sinh dữ liệu cộng dồn xác suất vỡ nợ theo từng điều kiện, nên một số kết quả (ví dụ luật nào thắng) có thể phản ánh cách sinh dữ liệu hơn là quy luật tự nhiên.

## Cấu trúc thư mục

| Thư mục / file | Nội dung |
|---|---|
| `notebooks/00` – `05` | 6 script chạy theo thứ tự (tạo dữ liệu, SQL, làm sạch, mô hình, xuất báo cáo) |
| `sql/queries.sql` | Bộ truy vấn SQL thực hành trên bảng `loans` |
| `dashboard/` | File Power BI `credit_risk_dashboard.pbix`, ảnh `dashboard_screenshot.png`, dữ liệu CSV cho dashboard, công thức DAX |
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
```

Chạy lại cho cùng kết quả (hạt giống ngẫu nhiên cố định). Đường dẫn trong script đều tính từ thư mục dự án, không phụ thuộc vị trí đặt thư mục.

## Kết quả chính (trên dữ liệu mô phỏng)

1. **Đối soát dữ liệu:** 800 hồ sơ thiếu thu nhập được khôi phục từ tỷ lệ nợ/thu nhập có sẵn, sai số trung bình 0,93% (so với 30,85% khi ước lượng bằng hồi quy).
2. **Yếu tố dự báo nợ xấu mạnh nhất:** điểm tín dụng, tỷ lệ nợ/thu nhập, số lần trễ hạn. Nhóm 10% khách có tỷ lệ nợ/thu nhập cao nhất có nợ xấu 47,55%, so với 19,69% mức chung.
3. **Luật cảnh báo sớm:** "tỷ lệ nợ/thu nhập trên 0,46 hoặc trễ hạn từ 2 lần". Luật gắn cờ 23,9% hồ sơ. Nhóm bị gắn cờ có nợ xấu 40,84%, nhóm còn lại 13,04%. Luật bắt được 49,62% số hồ sơ nợ xấu. Luật được chọn từ 80 phương án và kiểm tra lại trên dữ liệu không dùng để chọn (điểm F1 0,448 ± 0,011).
4. **Thang xếp hạng A–E:** nợ xấu tăng từ 5,98% (hạng A) lên 62,59% (hạng E); hạng tốt hơn luôn có nợ xấu thấp hơn hạng kém hơn liền kề.
5. **Phân luồng 3 màu:** luồng xanh (phê duyệt tự động) chiếm 50,6% hồ sơ, có nợ xấu 8,57% so với 19,69% mức chung.

## Dashboard Power BI

![Dashboard](dashboard/dashboard_screenshot.png)

- 4 chỉ số: tổng dư nợ, nợ xấu theo dư nợ (21,69%), nợ xấu theo số hồ sơ (19,69%), tỷ lệ hồ sơ nguy cơ cao (23,92%).
- 3 biểu đồ: nợ xấu theo mục đích vay, nợ xấu theo hạng tín dụng, phân luồng thẩm định.
- Công thức DAX nằm trong `dashboard/DAX_DAN_MOT_LAN.txt`.
- File `.pbix` chứa sẵn dữ liệu đã nạp. Nếu bấm Refresh, hãy trỏ lại nguồn tới `dashboard/credit_risk_for_powerbi.csv` trên máy của bạn.

## Hạn chế

1. Dữ liệu mô phỏng (xem mục "Lưu ý quan trọng").
2. Với 32.000 hồ sơ, cả 80/80 luật đều vượt hiệu chỉnh Bonferroni, nên kiểm định ý nghĩa thống kê không còn dùng để chọn luật; luật được chọn theo điểm F1 trên dữ liệu kiểm tra riêng.
3. Cây quyết định có trọng số (F1 0,457) nhỉnh hơn luật đã chọn (0,448) một chút. Luật được giữ vì giải thích được bằng một câu.
4. Chỉ số "tiết kiệm ròng" (dựa trên giả định LGD 70%, NIM 4%) **không dùng làm mục tiêu tối ưu**, vì từ chối toàn bộ danh mục cho kết quả cao hơn luật đã chọn.
5. Kết quả kiểm định liên quan đến dữ liệu thiếu tuổi (p = 0,0379) chỉ là trùng hợp, vì các ô thiếu được tạo ngẫu nhiên.
6. Luật gắn cờ gần một phần tư danh mục, nên cần cân nhắc tải công việc cho khâu thẩm định thủ công.
