# BigData — Flight Delay Analytics & Prediction System

Hệ thống phân tích dữ liệu lớn và dự đoán chuyến bay bị trễ (flight delay) kết hợp **Hadoop HDFS**, **PySpark**, **XGBoost**, **MapReduce** và giao diện web **Flask**.

## Tính năng chính

### 1. Quản lý lưu trữ HDFS (Web UI)
- Duyệt thư mục và tập tin trực tiếp trên HDFS (`/browse`).
- Tải file lên HDFS (`/upload`) và tạo thư mục mới (`/mkdir`).
- Tải xuống file lẻ (`/download`) hoặc nén thư mục thành file `.zip` (`/download_zip`).
- Xóa file/thư mục trên HDFS (`/delete`).

### 2. Phân tích dữ liệu lớn với PySpark
- **Tỷ lệ chuyến bay trễ theo sân bay (Top 10)** — nhóm theo `Origin`, lọc theo ngưỡng `ArrDelay` và trực quan hóa biểu đồ.
- **Tỷ trọng nguyên nhân độ trễ** — tổng hợp 5 nhóm nguyên nhân: `CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, `LateAircraftDelay`.
- **Phân tích văn bản cơ bản** — `line_count` và `word_count` (Top 10 từ xuất hiện nhiều nhất kèm biểu đồ).
- Kèm cặp script Hadoop Streaming MapReduce mẫu (`mapper_ipcount.py`, `reducer_ipcount.py`).

### 3. Dự đoán bằng Machine Learning (XGBoost 2 giai đoạn)
- **Giai đoạn 1 — Binary Classification (`flight_delay_model.json`):** Dự đoán chuyến bay có bị trễ (`DepDelay > 15` phút) hay không từ các đặc trưng `Month`, `DayofMonth`, `DayOfWeek`, `TaxiOut`, `Distance`.
- **Giai đoạn 2 — Multi-class Classification (`flight_cause_model.json` + `label_encoder.pkl`):** Nếu dự đoán bị trễ, tiếp tục phân loại nguyên nhân chính gây trễ.
- Hỗ trợ tự động dùng GPU (`cuda` / `gpu_hist`) khi khả dụng và fallback sang CPU (`hist`) khi huấn luyện.

## Công nghệ sử dụng

| Lớp | Công nghệ |
|---|---|
| Storage & Batch | Hadoop HDFS, MapReduce (Python Streaming) |
| Data Processing | Apache Spark (PySpark), pandas, NumPy |
| Machine Learning | XGBoost, scikit-learn, joblib |
| Visualization | Matplotlib |
| Web Backend & UI | Flask, HTML/CSS/JavaScript |

## Cấu trúc thư mục

```text
.
├── hdfs_web/
│   ├── app.py                   # Flask server tích hợp HDFS, PySpark & XGBoost
│   ├── flight_delay_model.json  # Mô hình dự đoán chuyến bay trễ
│   ├── flight_cause_model.json  # Mô hình phân loại nguyên nhân trễ
│   ├── label_encoder.pkl        # Encoder cho nhãn nguyên nhân trễ
│   ├── mapper_ipcount.py        # MapReduce mapper đếm IP
│   ├── reducer_ipcount.py       # MapReduce reducer đếm IP
│   ├── static/                  # CSS / JS
│   └── templates/               # Jinja2 HTML templates
├── train.py                     # Huấn luyện mô hình dự đoán delay
├── train_causes.py              # Huấn luyện mô hình dự đoán nguyên nhân
├── predict.py                   # Kiểm thử mô hình delay trên dữ liệu mẫu
├── predict_cause.py             # Kiểm thử pipeline dự đoán 2 giai đoạn
├── test_random_sample.py        # Chạy thử trên 1 mẫu ngẫu nhiên
├── prediction_results.csv       # Kết quả xuất thử nghiệm từ predict.py
├── requirements.txt
├── .env.example
└── .gitignore
```

## Cài đặt & chạy thử

### 1. Cài thư viện Python

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Cấu hình biến môi trường

Sao chép `.env.example` và thiết lập các biến môi trường phù hợp với máy chạy (đặc biệt là `SPARK_HOME`, `HADOOP_HOME`, `HDFS_WEB_URL`, `HDFS_RPC_URL`, `HDFS_USER`).

> **Lưu ý trên Windows:** Cần `winutils.exe` trong `%HADOOP_HOME%\bin` để PySpark hoạt động ổn định.

### 3. Đưa model lên HDFS (cho Web App)

Ứng dụng web tải 3 file model từ thư mục gốc HDFS (`/`):

```bash
hdfs dfs -put hdfs_web/label_encoder.pkl /
hdfs dfs -put hdfs_web/flight_delay_model.json /
hdfs dfs -put hdfs_web/flight_cause_model.json /
```

### 4. Khởi chạy Web Dashboard

```bash
cd hdfs_web
python app.py
```

Truy cập `http://localhost:5000` (hoặc cổng cấu hình qua biến `PORT`).

### 5. Huấn luyện lại / kiểm thử CLI

Các script `train.py`, `train_causes.py`, `predict.py`, `predict_cause.py` đọc dữ liệu CSV các chuyến bay giai đoạn 2002–2008 trong thư mục `data/*.csv` (ví dụ bộ dữ liệu Airline On-Time Performance, không commit trực tiếp vào repo vì dung lượng lớn).

```bash
# Huấn luyện mô hình
python train.py
python train_causes.py

# Kiểm thử (đảm bảo file model nằm cùng thư mục làm việc hoặc điều chỉnh đường dẫn)
python predict.py
python predict_cause.py
```

## Hướng phát triển thêm

- Bổ sung Docker Compose (Hadoop NameNode/DataNode + Spark + Flask) để chạy một lệnh duy nhất.
- Ghi nhận và lưu lại các chỉ số đánh giá (precision/recall/F1, ROC-AUC, confusion matrix) trên tập validation.
- Bổ sung unit test cho API Flask và hàm xử lý dữ liệu.
