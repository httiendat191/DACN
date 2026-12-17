# Đồ án chuyên ngành về phân tích song song dữ liệu không gian địa lý

Đồ án đánh giá khả năng đi bộ đến công viên và trường tiểu học ở TP.HCM. Phương pháp dùng Dijkstra đa nguồn làm đối chứng tuần tự và đo hai cách thực thi song song trên một máy, gồm multiprocessing và Spark cục bộ.

| Thư mục | Nội dung |
| --- | --- |
| `thesis/` | Bản toàn văn LaTeX, hình và tài liệu tham khảo. Tệp chính là `main.tex`. |
| `scripts/` | Chuẩn bị dữ liệu, dựng mạng đi bộ, tìm đường và đo hiệu năng. |
| `tests/` | Kiểm thử mô hình, thuật toán và các bước phân tích. |
| `documents/` | Hướng dẫn tái lập, danh mục đợt chạy và bảng trích dùng để kiểm tra số liệu. |
| `data/processed/` | Bảng số liệu và nhật ký của các đợt thực nghiệm dùng trong báo cáo. |

## Biên dịch và đối chiếu kết quả

Từ thư mục gốc, dùng TeX Live với hỗ trợ tiếng Việt và chạy các lệnh sau trong PowerShell.

```powershell
Push-Location thesis
try {
    latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
    if ($LASTEXITCODE -ne 0) { throw 'Biên dịch LaTeX thất bại' }
} finally { Pop-Location }
```

Sau khi có `thesis/main.aux`, dùng môi trường Python đã cài theo hướng dẫn để chạy `python scripts/verify_report.py documents/report_runs.json`. Phép đối chiếu đọc các số liệu đã lưu trong repository. Để tính lại trên bộ GIS gốc, cần chuẩn bị riêng dữ liệu và môi trường theo phiên bản đã ghi. [Hướng dẫn tái lập](documents/TaiLap.md)
