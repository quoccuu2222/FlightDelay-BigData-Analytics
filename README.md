# FlightDelay-BigData-Analytics

Hệ thống phân tích dữ liệu lớn và dự đoán chuyến bay bị trễ (flight delay) kết hợp **Hadoop HDFS**, **PySpark**, **XGBoost**, **MapReduce** và giao diện web **Flask / Gunicorn**.

## Tính năng chính

### 1. Quản lý lưu trữ HDFS (Web UI)
- Duyệt thư mục và tập tin trực tiếp trên HDFS (`/browse`).
- Tải file lên HDFS (`/upload`) với giới hạn dung lượng (`MAX_UPLOAD_MB`), kiểm tra phần mở rộng hợp lệ (`ALLOWED_EXTENSIONS`) và chống path traversal (`sanitize_hdfs_path`, `sanitize_entry_name`).
- Tạo thư mục mới (`/mkdir`), tải xuống file lẻ (`/download`), nén thư mục thành `.zip` (`/download_zip`).
- Xóa file/thư mục (`/delete`, chặn xóa nhầm thư mục gốc `/`).
- Endpoint kiểm tra trạng thái `/health` trả JSON (`status`, `hdfs_connected`, `models_loaded`, `spark_initialized`).

### 2. Phân tích dữ liệu lớn với PySpark
- **Tỷ lệ chuyến bay trễ theo sân bay (Top 10)** — nhóm theo `Origin`, lọc theo ngưỡng `ArrDelay` và trực quan hóa biểu đồ.
- **Tỷ trọng nguyên nhân độ trễ** — tổng hợp 5 nhóm nguyên nhân: `CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, `LateAircraftDelay`.
- **Phân tích văn bản cơ bản** — `line_count` và `word_count` (Top 10 từ xuất hiện nhiều nhất kèm biểu đồ).
- Kèm cặp script Hadoop Streaming MapReduce mẫu (`mapper_ipcount.py`, `reducer_ipcount.py`) đã có unit test.

### 3. Dự đoán bằng Machine Learning (XGBoost 2 giai đoạn)
- **Giai đoạn 1 — Binary Classification (`flight_delay_model.json`):** Dự đoán chuyến bay có bị trễ (`DepDelay > 15` phút) hay không.
- **Giai đoạn 2 — Multi-class Classification (`flight_cause_model.json` + `label_encoder.pkl`):** Nếu dự đoán bị trễ, tiếp tục phân loại nguyên nhân chính gây trễ.
- **Cải tiến ML rigor trong `train.py` & `train_causes.py`:**
  - Tách **`train_test_split(..., stratify=y)` trước khi oversampling** (`resample`) để loại bỏ data leakage giữa tập train và test.
  - Hỗ trợ chế độ `--mode preflight` *(mặc định, loại bỏ `TaxiOut` vì chỉ biết sau pushback)* và `--mode post-pushback` *(tương thích model cũ)*.
  - Tự động xuất báo cáo đánh giá (`delay_metrics.json`, `cause_metrics.json`: `roc_auc`, `confusion_matrix`, `classification_report`) khi huấn luyện.

## Công nghệ sử dụng

| Lớp | Công nghệ |
|---|---|
| Storage & Batch | Hadoop HDFS, MapReduce (Python Streaming) |
| Data Processing | Apache Spark (PySpark), pandas, NumPy |
| Machine Learning | XGBoost, scikit-learn, joblib |
| Visualization | Matplotlib |
| Web & Serving | Flask, Gunicorn, HTML/CSS/JavaScript |
| DevOps & Quality | Docker, docker-compose, GitHub Actions CI, pytest, ruff |

## Cấu trúc thư mục

```text
.
├── .github/workflows/ci.yml     # CI: compileall, ruff lint, pytest
├── Dockerfile                   # Container image chạy Flask qua Gunicorn
├── docker-compose.yml           # Cấu hình chạy nhanh web service
├── hdfs_web/
│   ├── app.py                   # Flask server tích hợp HDFS, PySpark, XGBoost & /health
│   ├── security_utils.py        # Helper sanitize path, validate extension, tìm model
│   ├── flight_delay_model.json  # Mô hình dự đoán chuyến bay trễ (legacy)
│   ├── flight_cause_model.json  # Mô hình phân loại nguyên nhân trễ (legacy)
│   ├── label_encoder.pkl        # Encoder nhãn nguyên nhân trễ
│   ├── mapper_ipcount.py        # MapReduce mapper đếm IP
│   ├── reducer_ipcount.py       # MapReduce reducer đếm IP
│   ├── static/                  # CSS / JS
│   └── templates/               # Jinja2 HTML templates
├── tests/
│   ├── test_security_utils.py   # Unit tests cho path traversal & upload validation
│   └── test_mapreduce.py        # Unit tests cho MapReduce pipeline
├── train.py                     # Train mô hình delay (không leakage, CLI args)
├── train_causes.py              # Train mô hình nguyên nhân (stratified, CLI args)
├── predict.py                   # Kiểm thử mô hình delay
├── predict_cause.py             # Kiểm thử pipeline 2 giai đoạn
├── test_random_sample.py        # Chạy thử trên 1 mẫu ngẫu nhiên
├── requirements.txt
├── requirements-dev.txt
├── .env.example
└── .gitignore
```

## Cài đặt & chạy thử

### Cách 1: Chạy trực tiếp bằng Python

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Sao chép `.env.example` và cấu hình `SPARK_HOME`, `HADOOP_HOME`, `HDFS_WEB_URL`, `HDFS_RPC_URL`, `HDFS_USER`.

```bash
# Đưa model lên HDFS gốc (/)
hdfs dfs -put hdfs_web/label_encoder.pkl /
hdfs dfs -put hdfs_web/flight_delay_model.json /
hdfs dfs -put hdfs_web/flight_cause_model.json /

# Chạy Web Dashboard
cd hdfs_web
python app.py
# Hoặc production WSGI:
gunicorn --bind 0.0.0.0:5000 --workers 2 --timeout 120 app:app
```

### Cách 2: Chạy Web Service bằng Docker Compose

```bash
cp .env.example .env
docker compose up --build
```

> Lưu ý: Web container kết nối tới cụm HDFS đang chạy bên ngoài qua `HDFS_WEB_URL` / `HDFS_RPC_URL` trong `.env`.

### Huấn luyện lại mô hình

```bash
# Chế độ preflight (mặc định, loại bỏ TaxiOut để tránh feature leakage)
python train.py --data-dir data --output-dir hdfs_web --mode preflight
python train_causes.py --data-dir data --output-dir hdfs_web --mode preflight
```

### Chạy kiểm thử tự động

```bash
pip install -r requirements-dev.txt
pytest tests -v
ruff check hdfs_web/security_utils.py hdfs_web/mapper_ipcount.py hdfs_web/reducer_ipcount.py train.py train_causes.py tests
```

*(Hoặc không cần cài thêm package: `python -m unittest discover -s tests -v`.)*

## Ghi chú về mô hình có sẵn & lộ trình nâng cấp

- Các file model hiện có trong `hdfs_web/` được huấn luyện từ phiên bản đồ án ban đầu (sử dụng đặc trưng có `TaxiOut`). Để đồng bộ sang pipeline không leakage, hãy chạy lại `train.py` và `train_causes.py` trên bộ dữ liệu CSV 2002–2008 và lưu `delay_metrics.json` / `cause_metrics.json` mới.
- Lộ trình tiếp theo: tích hợp cụm Hadoop/Spark vào `docker-compose.yml`, thêm xác thực người dùng/TLS cho HDFS, và theo dõi thử nghiệm bằng MLflow.
