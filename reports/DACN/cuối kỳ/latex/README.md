# Dự án LaTeX — Báo cáo Đồ án Chuyên ngành (KHMT — HK261)

## Cách biên dịch nhanh (Overleaf hoặc TeX Live)
1. **Trên Overleaf (khuyên dùng cho nhóm 3 người sửa song song):**
   - Nén toàn bộ thư mục `latex/` thành file `.zip` → chọn **New Project → Upload Project** trên Overleaf.
   - Trong **Menu → Compiler**, giữ mặc định **`pdfLaTeX`** và **Main document** là **`main.tex`**.
   - Bấm **Recompile** để xuất PDF đầy đủ tiếng Việt (`babel[vietnamese]` + `T5`), mục lục, biểu đồ `pgfplots`, sơ đồ `TikZ` và tài liệu tham khảo `IEEEtran`.
2. **Biên dịch cục bộ (nếu máy có cài TeX Live / MiKTeX):**
   ```bash
   latexmk -pdf -interaction=nonstopmode main.tex
   ```

## Danh sách các ô `editnote` cần 3 thành viên điền bổ sung trước khi nộp (21/12/2026)
- `chapters/frontmatter.tex`: Điền tên **Hội đồng**, **Giảng viên hướng dẫn**, và xác nhận lại bảng phân công 3 thành viên.
- `chapters/ch3_thiet_ke.tex` (Mục 3.3), `chapters/ch4_hien_thuc.tex` (Mục 4.2), `chapters/ch5_thuc_nghiem.tex` (Mục 5.3 & Bảng 5.4): **Anh Nguyễn Tấn Lộc** điền kiến trúc, benchmark và ưu/nhược điểm của **LCVN Phiên bản 2**.
- `chapters/ch4_hien_thuc.tex` (Mục 4.3.3) & `chapters/ch5_thuc_nghiem.tex` (Mục 5.5.2, Bảng 5.6): Điền thông số và ảnh chụp **Robot thật RX238 bước đi ngoài đời thực** + kết quả đo **Scale Calibration (C2)** và **IMU Drift (C3)**.
- Sau khi điền xong, xóa các khối `\begin{editnote}...\end{editnote}` trước khi xuất PDF nộp Khoa.
