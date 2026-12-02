-- =============================================================================
-- BỘ TRUY VẤN SQL THỰC HÀNH DỮ LIỆU TÀI CHÍNH / TÍN DỤNG
-- Áp dụng cho bảng: loans trong data/loans.db (do notebooks/00_tao_du_lieu_raw.py tạo ra)
-- =============================================================================

-- CÂU 1: LỌC DANH MỤC CÓ NGUY CƠ RỦI RO CAO
-- Điều kiện: Tỷ lệ nợ/thu nhập (DTI) > 0.40 và đã từng quá hạn thanh toán
SELECT 
    Loan_ID,
    Monthly_Income,
    Loan_Amount,
    Debt_To_Income,
    Past_Due_Times,
    Loan_Purpose
FROM loans
WHERE Debt_To_Income > 0.40 
  AND Past_Due_Times >= 1
ORDER BY Debt_To_Income DESC;


-- CÂU 2: BÁO CÁO TỶ LỆ NỢ XẤU THEO MỤC ĐÍCH VAY
-- Giúp nhận diện danh mục cho vay nào đang có rủi ro cao nhất
SELECT 
    Loan_Purpose AS Muc_Dich_Vay,
    COUNT(*) AS Tong_So_Khoan_Vay,
    SUM(Loan_Amount) AS Tong_Du_No,
    SUM(Is_Default) AS So_Khoan_No_Xau,
    ROUND(AVG(Is_Default) * 100, 2) AS Ty_Le_No_Xau_Pct,
    ROUND(AVG(Debt_To_Income), 2) AS DTI_Trung_Binh
FROM loans
GROUP BY Loan_Purpose
ORDER BY Ty_Le_No_Xau_Pct DESC;


-- CÂU 3: PHÂN TẦNG RỦI RO THEO ĐIỂM TÍN DỤNG (CASE WHEN)
-- Báo cáo quản trị phân loại khách hàng theo các mốc điểm tín dụng kiểu FICO (580 / 670 / 740)
SELECT 
    CASE 
        WHEN Credit_Score >= 740 THEN '1. Rất tốt (Very Good)'
        WHEN Credit_Score >= 670 THEN '2. Khá (Good)'
        WHEN Credit_Score >= 580 THEN '3. Trung bình (Fair)'
        ELSE '4. Kém (Poor)'
    END AS Hang_Tin_Dung,
    COUNT(*) AS So_Luong_Khach,
    ROUND(AVG(Is_Default) * 100, 2) AS Ty_Le_No_Xau_Pct,
    ROUND(AVG(Monthly_Income), 0) AS Thu_Nhap_Binh_Quan
FROM loans
GROUP BY 
    CASE 
        WHEN Credit_Score >= 740 THEN '1. Rất tốt (Very Good)'
        WHEN Credit_Score >= 670 THEN '2. Khá (Good)'
        WHEN Credit_Score >= 580 THEN '3. Trung bình (Fair)'
        ELSE '4. Kém (Poor)'
    END
ORDER BY Hang_Tin_Dung;


-- CÂU 4: TRUY VẤN LỒNG (SUBQUERY) - PHÁT HIỆN KHOẢN VAY BẤT THƯỜNG
-- Tìm các khoản vay có giá trị vượt mức bình quân của chính mục đích vay đó
SELECT 
    l.Loan_ID,
    l.Loan_Purpose,
    l.Loan_Amount,
    l.Monthly_Income
FROM loans l
WHERE l.Loan_Amount > (
    SELECT AVG(sub.Loan_Amount) 
    FROM loans sub 
    WHERE sub.Loan_Purpose = l.Loan_Purpose
)
ORDER BY l.Loan_Purpose, l.Loan_Amount DESC;


-- CÂU 5: ĐỐI SOÁT TOÀN VẸN SỐ LIỆU (RECONCILIATION QUERY)
-- Kiểm tra xem có dòng nào thiếu dữ liệu trọng yếu hoặc thu nhập âm/bằng 0 không
SELECT 
    COUNT(*) AS Tong_Ho_So,
    SUM(CASE WHEN Age IS NULL THEN 1 ELSE 0 END) AS So_Ho_So_Thieu_Tuoi,
    SUM(CASE WHEN Monthly_Income IS NULL OR Monthly_Income <= 0 THEN 1 ELSE 0 END) AS So_Ho_So_Loi_Thu_Nhap,
    SUM(CASE WHEN Loan_Amount <= 0 THEN 1 ELSE 0 END) AS So_Khoan_Vay_Loi_So_Tien
FROM loans;


-- CÂU 6: TRUY VẤN TRÊN MÔ HÌNH SAO (STAR SCHEMA) - JOIN FACT VỚI DIMENSION
-- Áp dụng cho các bảng Fact_Loan, Dim_Purpose, Dim_Rating (do notebooks/06_xuat_mo_hinh_sao_data_modeling.py nạp vào data/loans.db)
-- Cho cùng kết quả như tính trên bảng phẳng loans, nhưng tên mục đích và hạng chỉ lưu một lần ở bảng dimension
SELECT
    p.Loan_Purpose AS Muc_Dich_Vay,
    r.Credit_Rating AS Hang_Tin_Dung,
    COUNT(*) AS So_Khoan_Vay,
    ROUND(AVG(f.Is_Default) * 100, 2) AS Ty_Le_No_Xau_Pct
FROM Fact_Loan f
JOIN Dim_Purpose p ON f.Purpose_Key = p.Purpose_Key
JOIN Dim_Rating r ON f.Rating_Key = r.Rating_Key
GROUP BY p.Loan_Purpose, r.Credit_Rating
ORDER BY p.Loan_Purpose, r.Credit_Rating;
