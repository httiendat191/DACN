# Tái lập kết quả DACN tháng 12/2026

Các lệnh PowerShell chạy từ thư mục gốc có `thesis/`, `scripts/` và `documents/`.

## 1. Biên dịch và đối chiếu các con số đã báo cáo

Repository gồm nguồn LaTeX, hình, chương trình, kiểm thử, nhật ký thực nghiệm và các cột cần cho đối chiếu. Biên dịch bằng pdfLaTeX với hỗ trợ tiếng Việt. Các hình của bản toàn văn nằm trong `thesis/Images/`.

```powershell
Push-Location thesis
try {
    foreach ($pass in 1..3) {
        pdflatex -interaction=nonstopmode -halt-on-error main.tex
        if ($LASTEXITCODE -ne 0) { throw "Lỗi biên dịch lần $pass" }
    }
    Select-String -Path main.log -Pattern 'undefined|Overfull|^!|Rerun to|multiply defined'
} finally { Pop-Location }
```

Dùng Python 3.11 với NumPy, pandas và PyArrow để đối chiếu các bảng đã lưu. Có thể dùng chung môi trường tính toán ở mục 2 nếu đã cài đặt.

```powershell
python scripts/verify_report.py documents/report_runs.json
```

Tệp `report_runs.json` xác định sáu thư mục kết quả và hai bảng trích trong `documents/verification/`. Hai bảng chứa mã và tên 168 đơn vị cùng bốn cột khoảng cách và nhãn công viên của 468.877 ô. Chương trình kiểm tra tổng dân số, các ngưỡng, bốn phường, chuyển trạng thái, lịch, thời gian, hệ số tăng tốc và thứ tự trích dẫn trong `main.aux`. Chạy ở chế độ thông thường để các kiểm tra `assert` được thực hiện. Thời gian của một đợt chạy mới có thể khác.

`documents/checksums.sha256` ghi SHA-256 của các tệp trong bản chụp dự án dùng để đối chiếu. Dùng các mục dưới `data/raw/` để xác nhận phiên bản GIS gốc. Trong repository, Git ghi nhận phiên bản mã nguồn, hình và các bảng đối chiếu.

## 2. Tạo môi trường và chuẩn bị dữ liệu gốc

Môi trường GIS dùng Python 3.12. Môi trường tính toán dùng Python 3.11 và chạy Spark cục bộ với Java 17 qua `jdk4py`. Tạo các môi trường trên Windows bằng PowerShell.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
$config = Get-Content .env -Raw | ConvertFrom-StringData
$gis = $config.DACN_GIS_PYTHON
$py = $config.DACN_SPARK_PYTHON
py -3.12 -m venv .venv
py -3.11 -m venv .spark-env
& $gis -m pip install -r scripts/requirements.txt
& $py -m pip install -r scripts/requirements-spark-linux.txt
```

Tạo hai môi trường tại đường dẫn mặc định trên. Nếu đã có môi trường, sửa đường dẫn trình thông dịch trong `.env` để dùng lại. Với WSL2, tạo môi trường Python 3.11 riêng trong Linux và cài `scripts/requirements-spark-linux.txt` bằng môi trường đó.

Trong mỗi môi trường chạy Spark, tạo thư mục `jars/` ngay dưới thư mục môi trường. Tải [Sedona Shaded 3.5 cho Scala 2.12 bản 1.7.2](https://repo.maven.apache.org/maven2/org/apache/sedona/sedona-spark-shaded-3.5_2.12/1.7.2/sedona-spark-shaded-3.5_2.12-1.7.2.jar) và [GeoTools Wrapper 1.7.2-28.5](https://repo.maven.apache.org/maven2/org/datasyslab/geotools-wrapper/1.7.2-28.5/geotools-wrapper-1.7.2-28.5.jar) vào thư mục đó.

- Đầu vào gồm `data/raw/boundary/HCMC_Ward.gpkg`, `data/raw/osm/vietnam-261216.osm.pbf` và ba lưới WorldPop 2026 R2025A v1 100 m (`T_F`, `T_M`, `t_05`) trong `data/raw/worldpop/`. Giữ các bảng `reviewed.csv`, `map_key.csv`, `school_reference.csv` và lớp `review_areas` trong `quality_review.gpkg` thuộc `data/validation/hcmgis/`. Đây là dữ liệu phiên bản đã rà soát, không suy lại nhãn từ tên trường.
- Các lệnh sau ghi lại lớp trung gian và bảng v1. Dùng bản sao riêng nếu cần giữ nguyên kết quả cũ. Kiểm tra mã thoát từng lệnh trước khi dùng đầu ra.

```powershell
& $gis scripts/prepare_accessibility_data.py --data data --year 2026 --buffer-m 2000 --reviewed data/validation/hcmgis/reviewed.csv
& $gis scripts/validate_services.py
& $py scripts/benchmark_routing.py --data data --workers 4 --repeats 5 --limits 500 300 800 1000
```

Tệp trung gian có 1.888 bản ghi. Sau quyết định bổ sung về VT-P01, v1 có 1.887 bản ghi dịch vụ. Lệnh cuối dựng mạng dựa trên mã nút OSM và ghi một thư mục đợt chạy mới dưới `data/processed/routing_benchmark`. Khi dùng mạng mới, đặt `$graph` ở bước 3 bằng thư mục có trạng thái PASS vừa tạo. Mạng gộp theo tọa độ dành riêng cho so sánh gắn đỉnh và gắn cạnh, được tạo bằng `scripts/chapter05.py` rồi `scripts/compare_snapping.py` trong môi trường tính toán. Giữ từng mảng khoảng cách cùng mạng đã sinh ra nó.

## 3. Đo lại trên Windows với mạng lưu sẵn

```powershell
$runs = Get-Content documents/report_runs.json -Raw | ConvertFrom-Json
$graph = $runs.graph # Dùng thư mục đợt chạy PASS mới nếu vừa dựng lại mạng ở mục 2.
$services = 'data/validation/hcmgis/v1/services_v1.parquet'
$stamp = Get-Date -Format yyyyMMdd_HHmmss
& $py scripts/pipeline_benchmark.py data/processed/accessibility $services data/raw/osm/vietnam-261216.osm.pbf $graph "data/processed/pipeline_$stamp" --repeat 7
& $py scripts/source_experiments.py $graph "data/processed/source_$stamp"
& $py scripts/hourly_pilot.py $graph $services "documents/hourly_$stamp.csv"
& $gis scripts/report_maps.py data "maps/report_$stamp"
```

- `times.csv` đo từ lúc đọc các lớp đã chuẩn hóa cùng tệp đường đến khi có bảng trong bộ nhớ. Không tính tải dữ liệu, tiền xử lý GIS ban đầu, vẽ hình hay xuất bảng. Lần 0 là khởi động. Mỗi biến thể có bảy lần đo. `sensitivity.csv` chứa kết quả thay giới hạn gắn và ngưỡng đi bộ. Để dựng lại hình đã nộp, chương trình vẽ đọc bảng của `pipeline_v1`.
- `partitions.csv` ghi 24 cấu hình, mỗi cấu hình có một lần khởi động và mười lần đo. `scenarios.csv` và `gains.csv` mô tả phép thử 1.000 vị trí giả định. Đọc cấu hình máy trong `environment.json` hoặc `run.json` của từng đợt.
- `hourly_pilot.csv` có 96 dòng. W chỉ thứ Tư, S chỉ Chủ nhật trong tuần không có ngày lễ. `known` đếm bản ghi có lịch đọc được, `open` đếm số đang mở, `reachable_weight` cộng trọng số các ô đến được ít nhất một điểm mở ở ngưỡng 500 m. Trọng số là dân số cho công viên và trẻ 5–9 tuổi cho trường. Các điểm chưa rõ lịch nằm ngoài mẫu.

## 4. Đo truy vấn với Spark và chạy kiểm thử

Chạy `& $py scripts/profile_spark.py --run $graph` trên Windows. Trong WSL2, từ cùng thư mục dự án với môi trường Linux đã kích hoạt, chạy lần lượt `python scripts/compare_wsl.py` và `python scripts/scale_linux.py`. Các lệnh tự chọn đợt tham chiếu hợp lệ gần nhất. Kiểm tra mã đợt và mã băm mạng trước khi so sánh. Báo cáo sử dụng các phép đo WSL2 đã lưu, trên một máy.

Các tệp kiểm thử có cả lệnh chạy trực tiếp và unittest. Trên Windows, đường dẫn thư mục tạm của Spark nên tránh dấu chấm than.

```powershell
New-Item -ItemType Directory -Force tmp | Out-Null
$env:TEMP = (Resolve-Path tmp).Path
$env:TMP = $env:TEMP
foreach ($test in (Get-ChildItem tests/test_*.py)) {
    $exe = if ($test.Name -match 'preparation|network_audit') { $gis } else { $py }
    & $exe -X utf8 $test.FullName
    if ($LASTEXITCODE -ne 0) { throw $test.Name }
}
```

## 5. Đối chiếu ngoài thực địa

`documents/DoiChieu46.csv` tách các bản ghi chưa có kết luận. Cột `evidence` là đầu mối tra cứu. Chỉ điền `reviewer`, `date`, `source`, `verdict` và `notes` sau khi kiểm tra độc lập. Việc sửa nhãn cần tạo phiên bản dữ liệu mới và tính lại các bảng liên quan.


## Ghi chú kiểm thử trên Windows

Cả bảy tệp kiểm thử đã chạy riêng với mã thoát 0. Trong môi trường kiểm thử, ba chương trình dùng Spark in thêm thông báo "The user name or password is incorrect" sau dòng PASS khi thoát. Các phép so sánh bên trong đã hoàn tất. Chưa xác định nguyên nhân thông báo cuối phiên.
