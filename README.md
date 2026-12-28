# Customer Churn Prediction and Behavioral Pattern Mining

Dự án môn **Phân tích và khai phá dữ liệu — UET (HK I 2026–2027)** trên bộ dữ liệu **Telco Customer Churn (IBM sample)** (`7.043` khách hàng gốc → `7.032` khách trong tập phân tích `tenure > 0`, `1.869` rời bỏ, tỷ lệ nền **26,58%**).

Dự án giải quyết song song **2 mục tiêu**:
- **M1 — Khai phá hành vi:** Tìm các tổ hợp đặc điểm và phân khúc gắn với rủi ro rời bỏ cao bằng phân cụm T-M-S, luật kết hợp FP-Growth, Contrast Patterns và Subgroup Discovery.
- **M2 — Dự đoán Churn:** Huấn luyện các mô hình phân loại có xử lý mất cân bằng lớp, đánh giá theo **PR-AUC** & **Lift@20%**, giải thích đóng góp đặc trưng bằng **TreeSHAP** và kiểm chứng việc dùng luật hành vi làm đặc trưng (RQ4).

---

## 1. Thành viên nhóm & Phân công

| Thành viên | MSSV | Vai trò | Phạm vi phụ trách chính |
|---|---|---|---|
| **Bùi Quang Hưng** | `24022345` | Trưởng nhóm & ML Lead | Thiết kế kiến trúc, `src/config.py`, `src/models.py`, `06_models.ipynb`, `07_shap.ipynb`, tổng hợp báo cáo |
| **Lê Huy Hiếu** | `24022327` | Data & Feature Engineer | `src/data_loader.py`, `src/features.py`, `01_data_cleaning.ipynb`, `04_tms_cluster.ipynb`, kiểm chứng tái lập |
| **Nguyễn Hữu Hòa** | `24022333` | EDA, Visualization & Slide Lead | `src/viz.py`, `02_eda_demographics_churn.ipynb`, `03_eda_services_contract.ipynb`, chuẩn hóa biểu đồ & Slide |
| **Trần Trung Kiên** | `24022375` | Pattern Mining & Research Lead | `docs/problem_definition.md`, `docs/pattern_mining_approach.md`, `src/mining.py`, `05_pattern_mining.ipynb` |

---

## 2. Cấu trúc thư mục

```text
Customer-Churn-Prediction-and-Behavioral-Pattern-Mining/
├── docs/                                # Tài liệu chính thức của dự án
│   ├── problem_definition.md            # Định nghĩa bài toán, mốc thời gian, RQ1–RQ5 & quyết định D1–D10
│   └── pattern_mining_approach.md       # Phương pháp khai phá mẫu hành vi, kiểm chứng & kết quả
├── data/
│   ├── raw/WA_Fn-UseC_-Telco-Customer-Churn.csv   # Dữ liệu gốc (7.043 × 21) — Read-only
│   └── processed/clean_data.csv                   # Dữ liệu sạch (7.043 × 21, 0 null)
├── src/                                 # Các module Python dùng chung
│   ├── data_loader.py                   # Nạp & làm sạch dữ liệu
│   ├── config.py                        # Hằng số, đường dẫn, seed=42, ngưỡng D7–D10
│   ├── features.py                      # Tập phân tích 7.032, chia 70/30, T-M-S, ma trận 51 items
│   ├── viz.py                           # Cấu hình style & hàm vẽ dùng chung
│   ├── mining.py                        # FP-Growth, lọc minimum improvement, Fisher, Holdout, Subgroups
│   └── models.py                        # Pipeline chống leakage, Stratified 5-Fold CV, SMOTE, tuning, RQ4
├── notebooks/                           # Chạy tuần tự 01 → 07 sau khi Restart Kernel
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda_demographics_churn.ipynb
│   ├── 03_eda_services_contract.ipynb
│   ├── 04_tms_cluster.ipynb
│   ├── 05_pattern_mining.ipynb
│   ├── 06_models.ipynb
│   └── 07_shap.ipynb
├── models/                              # Mô hình đã huấn luyện (*.joblib — bị .gitignore bỏ qua)
├── reports/
│   ├── figures/                         # Biểu đồ 300 dpi (.png)
│   └── tables/                          # Bảng kết quả (.csv, best_model_metadata.json)
├── results/
│   └── high_risk_customers.csv          # Danh sách phân tầng rủi ro trên tập Test (2.110 KH)
└── requirements.txt
```

---

## 3. Quy ước & Nguyên tắc kỹ thuật cốt lõi (D1–D10)

- **Hai tầng dữ liệu (D3):** `clean_data.csv` giữ đủ **7.043** dòng (dùng cho kiểm tra làm sạch và EDA tổng quan ở notebook `02`); mọi phân tích chuyên sâu, phân cụm, khai phá mẫu và mô hình từ `03` đến `07` lọc **`tenure > 0` → 7.032 khách** (`1.869` churn, `26,58%`).
- **Phép chia chuẩn & Tái lập (D4, D6):** Chia ngẫu nhiên có phân tầng **70/30** (`4.922` Train / `2.110` Test) và **Stratified 5-Fold CV** trên Train với `random_state = 42`. Dùng chung duy nhất hàm `get_train_test_split()` trong `src/features.py`.
- **Bộ đặc trưng T-M-S thay RFM (D5):** Do dữ liệu cắt ngang không có lịch sử giao dịch theo ngày, sử dụng `tenure`, `MonthlyCharges` và `n_addon` (số dịch vụ cộng thêm `0–6`).
- **Chống rò rỉ dữ liệu:** Loại `customerID` (D10) và bỏ `TotalCharges` khỏi giao dịch khai phá mẫu; toàn bộ `StandardScaler`, `OneHotEncoder`, tam phân vị `MonthlyCharges`, `SMOTE` (`ImbPipeline`), khai phá luật cho RQ4 và dò ngưỡng cắt xác suất (`OOF`) đều **chỉ thực hiện trên tập Train / trong từng fold CV**.
- **Đánh giá cho lớp mất cân bằng (D7):** Không dùng Accuracy làm tiêu chí chính; ưu tiên **PR-AUC**, kết hợp **Recall** (mục tiêu `≥ 0,75`), **F1**, **ROC-AUC** và **Lift@20%** (mục tiêu `≥ 2,0x`).

---

## 4. Cài đặt & Thứ tự chạy

### Cài đặt môi trường (Python 3.10+)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Thứ tự chạy notebooks

Chạy tuần tự từ trên xuống dưới (Restart Kernel and Run All Cells) trong thư mục `notebooks/`:

| Thứ tự | Notebook | Nội dung chính | Đầu ra tiêu biểu |
|---:|---|---|---|
| 1 | [01_data_cleaning.ipynb](notebooks/01_data_cleaning.ipynb) | Xử lý 11 ô rỗng `TotalCharges`, kiểm tra trùng lặp, ép kiểu, ghi chú D3 | `data/processed/clean_data.csv` |
| 2 | [02_eda_demographics_churn.ipynb](notebooks/02_eda_demographics_churn.ipynb) | EDA tổng quan (`7.043` KH), Chi-square, Cramér's V, BH/Holm, Odds Ratio | `eda_demographics_*.csv`, 9 PNG |
| 3 | [03_eda_services_contract.ipynb](notebooks/03_eda_services_contract.ipynb) | EDA hợp đồng, dịch vụ lõi, 6 add-ons, thanh toán & biến số (`7.032` KH) | `eda_*_stats.csv`, 17 PNG |
| 4 | [04_tms_cluster.ipynb](notebooks/04_tms_cluster.ipynb) | Phân cụm K-Means theo T-M-S (scaler fit trên Train), đối chiếu độ ổn định Train/Test | `tms_clusters_profile.csv`, 4 PNG |
| 5 | [05_pattern_mining.ipynb](notebooks/05_pattern_mining.ipynb) | FP-Growth (`Churn=Yes/No`), lọc minimum improvement, Fisher, Holdout, Contrast, Subgroups | `rules_*.csv`, `subgroups.csv`, `mining_segments.csv` |
| 6 | [06_models.ipynb](notebooks/06_models.ipynb) | 5 họ mô hình × 3 chiến lược mất cân bằng, tuning PR-AUC, ngưỡng OOF, đánh giá Test | `model_*.csv`, `best_model_metadata.json`, `high_risk_customers.csv` |
| 7 | [07_shap.ipynb](notebooks/07_shap.ipynb) | TreeSHAP toàn cục/cục bộ, thí nghiệm RQ4 trong fold CV, ánh xạ Top 20% → `S1–S6` | `shap_*.csv`, `rq4_*.csv`, `high_risk_segment_mapping.csv` |

---

## 5. Tóm tắt kết quả chính

### 5.1 EDA (`02`, `03`)
- **Hợp đồng (`Contract`):** `Month-to-month` có tỷ lệ churn **42,71%** (đóng góp **88,55%** tổng lượng rời bỏ), so với `One year` (**11,28%**) và `Two year` (**2,85%**).
- **Dịch vụ Internet & Add-ons:** `Fiber optic` churn **41,89%** (đóng góp **69,40%**); thiếu `OnlineSecurity` (**41,78%** vs **14,64%**, chênh **27,14 pp**) và thiếu `TechSupport` (**41,65%** vs **15,20%**, chênh **26,45 pp**).
- **Thanh toán & Gắn bó:** `Electronic check` churn **45,29%** (đóng góp **57,30%**); nhóm `tenure 0–6` tháng churn **53,33%**.

### 5.2 Phân cụm khách hàng T-M-S (`04` — K-Means, `K = 4`)

| Cụm | Đặc trưng chính | Số KH (`7.032`) | Tỷ trọng | Tỷ lệ Churn (Train / Test / Tổng) |
|---|---|---:|---:|---:|
| **C1** | Rủi ro cao — Ngắn hạn, cước cao, ít add-on | 2.382 | 33,87% | 46,92% / 48,35% / **47,36%** |
| **C2** | Khách mới — Gói cơ bản, cước thấp | 1.525 | 21,69% | 24,35% / 24,26% / **24,33%** |
| **C3** | Lâu năm giá trị cao — Gắn bó hệ sinh thái | 2.137 | 30,39% | 15,83% / 14,24% / **15,35%** |
| **C4** | Trung thành cơ bản — Lâu năm, cước thấp | 988 | 14,05% | 4,49% / 3,70% / **4,25%** |

### 5.3 Khai phá mẫu hành vi (`05` — FP-Growth)
- **Phễu lọc luật `Churn=Yes`:** `68.761` tập phổ biến → `907` luật đạt `conf ≥ 0,5, lift ≥ 1,5` → **`444`** luật sau lọc trùng `minimum improvement (δ = 0,02)` và kiểm định Fisher + Bonferroni → **`331`** luật giữ vững trên Holdout (`2.110` KH).
- **Luật giữ chân (`Churn=No`, `conf ≥ 0,97`):** `265` → **`19`** luật sau lọc trùng → **`10`** luật giữ vững trên Holdout.
- **Phân khúc rủi ro cao tiêu biểu (`S1` trong 6 phân khúc `S1–S6`):** `InternetService=Fiber optic & OnlineSecurity=No & tenure_bin=0-6` đạt `confidence = 77,27%` (`lift = 2.91x`) trên Train và **`74,30%`** trên Holdout.

### 5.4 Mô hình dự đoán Churn (`06` — Tập Test `2.110` khách hàng)

| Mô hình (chiến lược) | Ngưỡng OOF | PR-AUC *(chính)* | ROC-AUC | Recall | Precision | F1 | Lift@20% | Capture@20% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lightgbm` (`class_weight`) | 0.47 | **0.6444** | **0.8382** | 0.8164 | 0.4941 | 0.6156 | 2.44x | 48,84% |
| **`xgboost` (`class_weight`) — Best CV** | **0.47** | **0.6424** | **0.8379** | **0.8164** | 0.4984 | 0.6189 | **2.49x** | **49,73%** |
| `random_forest` (`class_weight`) | 0.53 | 0.6273 | 0.8370 | 0.7558 | **0.5408** | **0.6305** | 2.42x | 48,48% |
| `baseline_lr_default` (`class_weight`) | 0.57 | 0.6166 | 0.8377 | 0.7415 | 0.5340 | 0.6209 | 2.49x | 49,73% |
| `logistic_regression` (`smote`) | 0.52 | 0.6140 | 0.8357 | 0.7611 | 0.5163 | 0.6153 | **2.52x** | **50,45%** |

Mô hình vô địch **XGBoost** (chọn theo **CV PR-AUC = 0.6748** trước khi mở Test) vượt cả 3 mục tiêu thành công: PR-AUC > Baseline LR (`0.6424` vs `0.6166`), Recall `≥ 0,75` (`81,64%`), và Lift@20% `≥ 2,0x` (`2.49x`, bắt được **49,73%** tổng lượng rời bỏ chỉ khi tiếp cận Top 20% = `422` khách hàng).

### 5.5 Giải thích SHAP & Thí nghiệm RQ4 (`07`)
- **Top 6 đặc trưng gốc (gom nhóm theo tính cộng tính Shapley):** `Contract` (**24,01%**), `tenure` (**15,68%**), `OnlineSecurity` (**8,69%**), `MonthlyCharges` (**8,50%**), `TechSupport` (**7,06%**), `InternetService` (**6,86%**) — tổng chiếm **> 70,8%** ảnh hưởng toàn cục.
- **Thí nghiệm RQ4 (thêm luật kết hợp làm đặc trưng, khai phá luật riêng trong từng fold CV):** luật hành vi **không cải thiện** mô hình dự đoán.
  - **Trên 5-Fold CV (bằng chứng chính):** thêm 10, 20, 30 luật đều làm PR-AUC **giảm nhẹ** với cả `LogisticRegression` (`0.6700 → 0.6667 → 0.6619 → 0.6605`) và `XGBoost` (`0.6748 → 0.6700 → 0.6678 → 0.6652`). Mức giảm nhỏ hơn độ lệch chuẩn giữa các fold (`~0.03–0.05`), tức là không khác biệt; nguyên nhân là luật được dựng từ chính các đặc trưng gốc nên không thêm thông tin mới. Riêng 20 luật đứng một mình chỉ đạt PR-AUC `~0.45–0.46`.
  - **Trên Test (một lần chia):** `LogisticRegression` + 10 luật tăng `0.6166 → 0.6321`, còn `XGBoost` gần như không đổi (`0.6424` vs `0.6400`). Mức tăng của LR ngược chiều với CV và nằm trong dao động giữa các fold, nên không được dùng làm bằng chứng cải thiện.
  - **Giá trị của luật nằm ở khả năng giải thích** danh sách rủi ro (xem dòng tiếp theo).
- **Kết nối M1 + M2:** **324 / 422 khách Top 20% High Risk (76,78%)** khớp ít nhất 1 phân khúc `S1–S6` (so với `25,36%` trên toàn tập Test). Riêng `S1` có `174 / 179` khách (`97,21%`) nằm trong nhóm Top 20% High Risk.

---

## 6. Tài liệu dự án

- [docs/problem_definition.md](docs/problem_definition.md) — Định nghĩa bài toán, mốc thời gian $T_0$, câu hỏi nghiên cứu RQ1–RQ5, tiêu chí thành công & các quyết định phương pháp luận D1–D10.
- [docs/pattern_mining_approach.md](docs/pattern_mining_approach.md) — Phương pháp khai phá mẫu hành vi (FP-Growth, Contrast Patterns, Subgroup Discovery), kiểm chứng Holdout, 6 phân khúc S1–S6 & tài liệu tham khảo.
