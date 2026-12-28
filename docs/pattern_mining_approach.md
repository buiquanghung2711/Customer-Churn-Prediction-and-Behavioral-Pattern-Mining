# Phương pháp Khai phá Mẫu Hành vi cho Bài toán Khách hàng Rời bỏ

> **Phiên bản:** Bản chính thức (Final)  
> **Môn học:** Phân tích và Khai phá dữ liệu — Trường Đại học Công nghệ, ĐHQGHN (UET)  
> **Tài liệu nền tảng:** [Định nghĩa Bài toán (`problem_definition.md`)](./problem_definition.md) — tập phân tích `7.032` khách hàng, tỷ lệ churn nền `26,58%`  
> **Triển khai mã nguồn:** `src/features.py`, `src/mining.py`, `notebooks/05_pattern_mining.ipynb`

Tài liệu này trình bày đầy đủ cơ sở lý thuyết, cách mã hóa dữ liệu giao dịch, quy trình khai phá và kiểm định thống kê, kiến trúc mã nguồn cùng toàn bộ kết quả thực nghiệm chính thức trên bộ dữ liệu Telco Customer Churn.

---

## 1. Vai trò của khai phá mẫu hành vi trong dự án

Các mô hình dự đoán hiệu năng cao như XGBoost hay LightGBM trả lời chính xác câu hỏi **"khách hàng này có khả năng rời bỏ hay không"**, nhưng bản thân đầu ra xác suất chưa diễn giải trực tiếp **"tổ hợp điều kiện hành vi nào dẫn tới rủi ro cao"**. Khai phá mẫu hành vi lấp khoảng trống này bằng các luật có cấu trúc rõ ràng và kiểm chứng được ngoài mẫu, chẳng hạn:

```text
NẾU  InternetService = Fiber optic  VÀ  OnlineSecurity = No  VÀ  tenure 0–6 tháng
THÌ  Churn = Yes   (confidence 77,3%, lift 2,91x trên Train; 74,3% trên Holdout)
```

Các kết quả khai phá đảm nhiệm ba vai trò chính trong nghiên cứu:

| Đầu ra khai phá | Vai trò trong nghiên cứu và ứng dụng |
|---|---|
| Luật kết hợp và các phân khúc rủi ro cao (`S1–S6`) | Xây dựng chân dung khách hàng nguy cơ cao và đề xuất hành động giữ chân theo từng phân khúc |
| Luật được mã hóa thành đặc trưng nhị phân (`rule_k`) | Bổ sung vào mô hình học máy nhằm kiểm chứng giả thuyết **RQ4** trên cùng quy trình kiểm định chéo |
| Phễu lọc, luật tương phản, nhóm con và kiểm tra độ nhạy | Cung cấp bằng chứng thống kê minh bạch và trực quan cho báo cáo học thuật |

---

## 2. Tổng quan tài liệu

### 2.1 Các họ phương pháp liên quan

| Họ phương pháp | Ý tưởng cốt lõi | Công trình nền tảng | Áp dụng trong dự án |
|---|---|---|---|
| **Frequent itemset & association rules** | Tìm tổ hợp thuộc tính đồng xuất hiện thường xuyên và sinh luật `X → Y` | Agrawal & Srikant (1994) — Apriori; Han, Pei & Yin (2000) — FP-Growth | Bước nền tảng. Lựa chọn **FP-Growth** do hiệu quả tính toán vượt trội Apriori trên dữ liệu dày |
| **Class association rules (CAR)** | Chỉ giữ các luật có vế phải là nhãn lớp (`Churn = Yes` / `Churn = No`) | Liu, Hsu & Ma (1998) — CBA; Li, Han & Pei (2001) — CMAR | **Phương pháp chính** trả lời **RQ1** |
| **Contrast sets / emerging patterns** | Tìm mẫu có tần suất khác biệt lớn giữa hai nhóm lớp | Bay & Pazzani (2001) — STUCCO; Dong & Li (1999) — Emerging Patterns | Trả lời **RQ2**: nhận diện đặc trưng phân biệt giữa nhóm rời bỏ và nhóm ở lại |
| **Subgroup discovery** | Khám phá nhóm con có phân bố nhãn lệch đáng kể, cân bằng giữa độ phủ và độ lệch | Wrobel (1997); Lavrač và cộng sự (2004) — CN2-SD | Bổ trợ **RQ3**: xác định các nhóm khách hàng rộng phù hợp cho chiến dịch đại trà |
| **Significant pattern mining** | Kiểm định thống kê để loại bỏ mẫu ngẫu nhiên khi khảo sát hàng nghìn tổ hợp | Webb (2007); Bayardo, Agrawal & Gunopulos (2000) — *minimum improvement* | Bước lọc bắt buộc nhằm đảm bảo độ tin cậy trước khi diễn giải |
| **Churn trong viễn thông** | Đánh giá bài toán dự đoán rời bỏ dựa trên giá trị kinh doanh thay vì chỉ Accuracy | Verbeke và cộng sự (2012) | Cơ sở lựa chọn khung đánh giá theo **PR-AUC** và **Lift@20%** |

### 2.2 Các nguyên tắc phương pháp luận rút ra

1. **Số lượng luật lớn không đồng nghĩa với chất lượng cao:** Với `49` item mô tả, ngưỡng `min_support = 0,03` và `max_len = 4` đã tạo ra **`68.761` tập phổ biến** trên tập Train; phần lớn luật sinh ra là biến thể dư thừa của nhau. Do đó, cần áp dụng bộ lọc *minimum improvement* và kiểm định thống kê.
2. **Độ tin cậy (`confidence`) đơn lẻ dễ gây hiểu nhầm:** Một luật có `confidence = 30%` vẫn cao hơn tỷ lệ rời bỏ nền `26,58%`. Mọi đánh giá phải đối chiếu trực tiếp với tỷ lệ nền thông qua **lift** hoặc **leverage**.
3. **Bắt buộc kiểm chứng trên dữ liệu độc lập:** Theo Webb (2007), chỉ hiệu chỉnh `p-value` trên cùng tập huấn luyện là chưa đủ để tránh quá khớp. Toàn bộ luật khai phá trên Train phải được kiểm chứng lại trên tập Holdout (`2.110` khách hàng).
4. **Phân biệt tương quan với nhân quả:** Các luật phản ánh mối liên hệ đồng xuất hiện trong dữ liệu (ví dụ `PaymentMethod=Electronic check → Churn=Yes`), không chứng minh quan hệ nhân quả trực tiếp. Để kết luận tác động can thiệp cần thực hiện thử nghiệm A/B trong thực tiễn.

---

## 3. Chuẩn bị dữ liệu giao dịch

Thuật toán khai phá luật làm việc trên **tập item nhị phân**, do đó mỗi khách hàng được chuyển đổi thành một giao dịch gồm các item dạng `thuộc_tính=giá_trị`. Ví dụ biểu diễn thực tế của khách hàng `7590-VHVEG`:

```text
Khách 7590-VHVEG  →  { gender=Female, SeniorCitizen=No, Partner=Yes, Dependents=No,
                       PhoneService=No, InternetService=DSL, OnlineSecurity=No,
                       OnlineBackup=Yes, DeviceProtection=No, TechSupport=No,
                       StreamingTV=No, StreamingMovies=No, Contract=Month-to-month,
                       PaperlessBilling=Yes, PaymentMethod=Electronic check,
                       auto_pay=No, tenure_bin=0-6, mc_bin=low, addon_bin=1-2, Churn=No }
```

### 3.1 Rời rạc hóa biến số

| Biến nguồn | Phương pháp rời rạc hóa | Các nhóm giá trị | Lý do lựa chọn |
|---|---|---|---|
| `tenure` → `tenure_bin` | Mốc nghiệp vụ cố định | `0-6`, `7-12`, `13-24`, `25-48`, `49-72` tháng | Khớp với chu kỳ hợp đồng và tách riêng giai đoạn hòa mạng đầu tiên |
| `MonthlyCharges` → `mc_bin` | Tam phân vị học trên tập Train (`N = 4.922`) | `low` (`≤ 50,20`); `mid` (`50,20–84,28`); `high` (`> 84,28`) USD | Cân bằng kích thước ba nhóm (~1/3 khách hàng mỗi nhóm), tránh rò rỉ dữ liệu |
| `TotalCharges` | Loại bỏ | — | Gần cộng tuyến với `tenure × MonthlyCharges`, tránh sinh luật thừa |
| `n_addon` → `addon_bin` | Nhóm theo mức độ gắn kết | `0`, `1-2`, `3+` | Đại diện trực tiếp cho trục **S** trong khung T-M-S |

**Kiểm tra độ nhạy (*sensitivity analysis*):** Quy trình được chạy lặp lại với phương án rời rạc hóa `tenure` thay thế theo tứ phân vị trên tập Train (các mốc **`9 / 29 / 56` tháng**). Độ ổn định của Top 30 luật rời bỏ được lượng hóa bằng chỉ số Jaccard (ngưỡng ổn định `≥ 0,70`); kết quả chi tiết được báo cáo tại Mục 6.4.

### 3.2 Làm sạch và chuẩn hóa tập item

| Thao tác | Nội dung thực hiện |
|---|---|
| Loại item cấu trúc | Bỏ toàn bộ `*=No internet service` và `MultipleLines=No phone service` để tránh các luật hiển nhiên kéo theo từ `InternetService=No` và `PhoneService=No` |
| Chuẩn hóa nhãn nhị phân | Chuyển `SeniorCitizen` từ `0`/`1` sang `No`/`Yes` |
| Bổ sung item suy diễn | Tạo `auto_pay=Yes/No` bằng cách gộp hai phương thức tự động (`Bank transfer (automatic)` và `Credit card (automatic)`) |
| Loại cột không phù hợp | Loại bỏ `customerID` (định danh) và `TotalCharges` (gần cộng tuyến) |

Sau chuẩn hóa, ma trận giao dịch có **51 cột boolean**, bao gồm **49 item mô tả đặc điểm khách hàng** và **2 item nhãn** (`Churn=Yes`, `Churn=No`).

---

## 4. Quy trình khai phá

```text
 Dữ liệu (7.032 KH) ──► [B1] Giao dịch ──► [B2] FP-Growth ──► [B3] Luật lớp đích (Churn=Yes)
                                                                          │
               [B6] Phân khúc S1–S6 ◄── [B5] Kiểm chứng Holdout ◄── [B4] Lọc trùng + Fisher
                                                                          │
                        [B7] Luật giữ chân, Contrast Patterns & Subgroup Discovery (song song)
```

| Bước | Nội dung thực hiện | Công cụ / Module | Tham số chính thức |
|---|---|---|---|
| **B1** | Chia Stratified 70/30 (`4.922` Train / `2.110` Test), rời rạc hóa `fit` trên Train và dựng ma trận giao dịch | `src/features.py` | `random_state = 42` |
| **B2** | Khai phá tập phổ biến **trên tập Train** | `mlxtend.frequent_patterns.fpgrowth` | `min_support = 0,03` (~`148` KH), `max_len = 4` |
| **B3** | Sinh luật kết hợp có vế phải `Churn=Yes` | `mlxtend.frequent_patterns.association_rules` | `min_confidence = 0,50`, `lift ≥ 1,50` |
| **B4a** | Lọc trùng bằng *minimum improvement*: chỉ giữ luật có `confidence` cao hơn mọi tập con tổng quát hơn ít nhất `δ` | `src/mining.py::min_improvement_filter` | `δ = 0,02` |
| **B4b** | Kiểm định Fisher exact một phía cho từng luật, hiệu chỉnh đa kiểm định Bonferroni | `scipy.stats.fisher_exact` | `α = 0,05 / số luật` |
| **B5** | Kiểm chứng độc lập trên tập Holdout (`2.110` KH): luật phải duy trì ngưỡng `confidence` và có đủ khách khớp | `src/mining.py::holdout_check` | `confidence ≥ 0,50`, `≥ 30` KH khớp |
| **B6** | Xếp hạng luật giữ vững theo `lift` và tuyển chọn tham lam các phân khúc ít chồng lấn `S1–S6` | `src/mining.py::select_segments` | Tối đa `6` phân khúc; chồng lấn `≤ 50%` trên nhóm nhỏ hơn |
| **B7a** | **Luật giữ chân (`Churn=No`):** lặp lại quy trình B3–B5 cho vế phải `Churn=No` | `src/mining.py::run_rule_pipeline` | `min_confidence = 0,97`, `δ = 0,02`, Holdout `≥ 30` KH |
| **B7b** | **Contrast Patterns tối giản:** tìm mẫu có tỷ lệ xuất hiện vượt trội giữa hai lớp `Churn=Yes` và `Churn=No` | `src/mining.py::mine_contrast_patterns` | `growth_rate ≥ 3,0` |
| **B7c** | **Subgroup Discovery:** tối đa hóa chỉ số `WRAcc` với đích `Churn=Yes` | `pysubgroup` (beam search) | `depth = 3`, `top 20` nhóm con |

### 4.1 Các độ đo đánh giá mẫu

| Độ đo | Công thức | Ý nghĩa diễn giải |
|---|---|---|
| **Support** | $P(X \land Y)$ | Tỷ lệ khách hàng trong toàn tập thỏa mãn đồng thời điều kiện $X$ và nhãn $Y$ |
| **Confidence** | $P(Y \mid X)$ | Tỷ lệ mang nhãn $Y$ trong nội bộ nhóm khách hàng thỏa mãn $X$ |
| **Lift** | $\text{Confidence} / P(Y)$ | Mức độ khuếch đại rủi ro so với tỷ lệ nền (`26,58%` đối với `Churn=Yes`) |
| **Leverage** | $P(X \land Y) - P(X)\cdot P(Y)$ | Phần chênh lệch xác suất đồng xuất hiện so với giả thuyết độc lập |
| **WRAcc** | $P(X)\cdot(P(Y \mid X) - P(Y))$ | Cân bằng giữa quy mô nhóm con và độ lệch rủi ro — dùng trong Subgroup Discovery |
| **Growth rate** | $\text{Supp}(X \mid \text{lớp đích}) / \text{Supp}(X \mid \text{lớp còn lại})$ | Đo khả năng phân biệt hai nhóm trong Contrast Patterns (ngưỡng áp dụng `≥ 3,0`) |

### 4.2 Biến đổi mẫu hành vi thành đặc trưng dự đoán (RQ4)

Quy trình kiểm chứng giả thuyết **RQ4** được thiết kế nghiêm ngặt nhằm loại bỏ hoàn toàn rò rỉ dữ liệu:

1. Ở từng fold của **Stratified 5-Fold CV**, thực hiện khai phá và lọc luật thuần túy trên phần huấn luyện của fold đó.
2. Chọn top `K` luật rời bỏ xếp hạng cao nhất (`K = 10, 20, 30`).
3. Mã hóa mỗi luật thành một cột nhị phân qua hàm `rules_to_features()`: `rule_k = 1` nếu khách hàng thỏa mãn toàn bộ điều kiện ở vế trái của luật thứ `k`, ngược lại bằng `0`.
4. So sánh đối chứng ba cấu hình trên cùng các fold CV: `(a)` đặc trưng gốc (`raw`), `(b)` đặc trưng gốc kết hợp đặc trưng luật (`combined_k10/20/30`), và `(c)` chỉ sử dụng đặc trưng luật (`rules_only_k10/20/30`); sau đó kiểm chứng cấu hình đại diện trên tập Test (`notebooks/07_shap.ipynb`, `src/models.py`).

---

## 5. Kiến trúc triển khai mã nguồn

```text
src/
├── config.py                  # Hằng số, đường dẫn, seed=42 và tham số D7–D10
├── features.py                # load_analysis_data(), get_train_test_split(), FeatureDiscretizer,
│                              # build_transaction_matrix(), rules_to_features()
└── mining.py                  # prepare_mining_data(), mine_frequent_itemsets(), generate_class_rules(),
                               # min_improvement_filter(), fisher_filter(), holdout_check(),
                               # run_rule_pipeline(), mine_contrast_patterns(), run_subgroup_discovery(),
                               # select_segments(), sensitivity_check()
notebooks/
└── 05_pattern_mining.ipynb    # Thực thi toàn bộ B1–B7, xuất bảng và biểu đồ
reports/
├── tables/
│   ├── mining_funnel.csv
│   ├── rules_churn.csv
│   ├── rules_retention.csv
│   ├── contrast_patterns.csv
│   ├── subgroups.csv
│   ├── mining_sensitivity.csv
│   └── mining_segments.csv
└── figures/
    ├── mining_rules_funnel_holdout.png
    └── mining_segments.png
```

Đoạn mã minh họa cốt lõi cho bước B2–B3 trong `src/mining.py`:

```python
from mlxtend.frequent_patterns import fpgrowth, association_rules

itemsets = fpgrowth(T_train, min_support=0.03, use_colnames=True, max_len=4)
rules = association_rules(itemsets, metric="confidence", min_threshold=0.50)
churn_rules = rules[
    (rules["consequents"] == frozenset({"Churn=Yes"})) & (rules["lift"] >= 1.50)
].sort_values("lift", ascending=False)
```

---

## 6. Kết quả thực nghiệm chính thức

Toàn bộ kết quả dưới đây được chạy trên phép chia chuẩn của `src/features.py`: **`4.922` khách hàng Train** (tỷ lệ rời bỏ `26,57%`) và **`2.110` khách hàng Test** (tỷ lệ rời bỏ `26,59%`), Stratified 70/30, `random_state = 42`. Nguồn dữ liệu đối chiếu: `reports/tables/mining_funnel.csv`, `rules_churn.csv`, `rules_retention.csv`, `contrast_patterns.csv`, `subgroups.csv`, `mining_sensitivity.csv`, `mining_segments.csv`, `rq4_test_comparison.csv` và `high_risk_segment_mapping.csv`.

### 6.1 Phễu lọc luật qua từng giai đoạn

| Giai đoạn lọc | `Churn=Yes` | `Churn=No` |
|---|---:|---:|
| Item mô tả đặc điểm khách hàng (không tính 2 item nhãn) | 49 | 49 |
| Tập phổ biến (`min_support = 0,03`, `max_len = 4`) | 68.761 | 68.761 |
| Luật đạt ngưỡng (`Churn=Yes`: `conf ≥ 0,50, lift ≥ 1,50` · `Churn=No`: `conf ≥ 0,97`) | 907 | 265 |
| Sau lọc trùng *minimum improvement* (`δ = 0,02`) | **444** | **19** |
| Sau kiểm định Fisher exact + hiệu chỉnh Bonferroni (`α = 0,05`) | 444 | 19 |
| Giữ vững trên tập Holdout (`2.110` KH, `≥ 30` KH khớp) | **331 / 444 (74,5%)** | **10 / 19 (52,6%)** |

**Nhận xét chính:**
- Bộ lọc *minimum improvement* phát huy hiệu quả mạnh nhất khi loại bỏ **`51,0%`** số luật rời bỏ (từ `907` xuống `444`) và **`92,8%`** số luật giữ chân (từ `265` xuống `19`).
- Kiểm định Fisher + Bonferroni không loại thêm luật nào do ngưỡng `min_support = 0,03` đủ lớn (~`148` trường hợp mục tiêu trở lên), nên mọi luật đạt `lift ≥ 1,50` đều có ý nghĩa thống kê rất cao.
- Tỷ lệ luật rời bỏ giữ vững trên Holdout là **`74,5%`**, thấp hơn mục tiêu `≥ 80%` đặt ra tại [Định nghĩa Bài toán](./problem_definition.md) Mục 7. Phân tích sâu cho thấy toàn bộ `113` luật bị loại đều có tối thiểu **`95` khách hàng khớp** trên tập Test; lý do rơi là `confidence` giảm về vùng `0,40–0,50` sát ngưỡng cắt `0,50`, phản ánh bản chất các luật này vốn yếu ngay trên tập Train (trung vị `confidence` đạt `0,524` so với `0,565` ở nhóm giữ vững). Nhóm luật mạnh ở đầu bảng đều giữ vững ổn định ngoài mẫu.

### 6.2 Top 10 luật rời bỏ giữ vững trên tập Holdout (xếp theo `lift` trên Train)

| # | Điều kiện luật (vế trái) | Số KH Train | Support | Confidence (Train) | Lift (Train) | Confidence (Test) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `Fiber optic` + `OnlineSecurity=No` + `tenure 0-6` | 396 | 6,22% | **77,27%** | **2,91** | 74,30% |
| 2 | `Fiber optic` + `PaperlessBilling=Yes` + `tenure 0-6` | 333 | 5,22% | 77,18% | 2,90 | 76,19% |
| 3 | `Fiber optic` + `gender=Female` + `tenure 0-6` | 226 | 3,54% | 76,99% | 2,90 | 73,64% |
| 4 | `Fiber optic` + `tenure 0-6` | 428 | 6,48% | 74,53% | 2,80 | 73,44% |
| 5 | `OnlineSecurity=No` + `Electronic check` + `tenure 0-6` | 424 | 6,22% | 72,17% | 2,72 | 70,83% |
| 6 | `OnlineSecurity=No` + `PaperlessBilling=Yes` + `tenure 0-6` | 479 | 6,97% | 71,61% | 2,69 | 70,47% |
| 7 | `PaperlessBilling=Yes` + `Electronic check` + `tenure 0-6` | 354 | 5,14% | 71,47% | 2,69 | **77,04%** |
| 8 | `PaperlessBilling=Yes` + `TechSupport=No` + `tenure 0-6` | 472 | 6,79% | 70,76% | 2,66 | 73,48% |
| 9 | `Electronic check` + `TechSupport=No` + `tenure 0-6` | 431 | 6,16% | 70,30% | 2,65 | 72,12% |
| 10 | `OnlineSecurity=No` + `TechSupport=No` + `tenure 0-6` | 604 | 8,61% | 70,20% | 2,64 | 65,64% |

**Phân tích kết quả:**
- Cả 10 luật đầu bảng đều xoay quanh một lõi rủi ro thống nhất: **khách hàng mới (`tenure 0-6` tháng)** kết hợp với `Fiber optic`, `Electronic check`, hóa đơn điện tử hoặc thiếu dịch vụ bảo mật/hỗ trợ kỹ thuật. Trong Top 30 luật giữ vững, có tới **`27 / 30`** luật chứa `tenure_bin=0-6`.
- Luật #3 bổ sung `gender=Female` vào luật #4 với mức tăng `confidence` `2,46` điểm phần trăm — vừa vượt ngưỡng `δ = 0,02`. Tuy nhiên, kiểm định Chi-square ở phân tích EDA (`02_eda_demographics_churn.ipynb`) cho thấy giới tính không có mối liên hệ có ý nghĩa thống kê với rời bỏ (`p = 0,4866`, Cramér's `V = 0,0083`), và chỉ `3 / 331` luật giữ vững chứa `gender`; do đó điều kiện này được nhận định nhiều khả năng là biến thiên ngẫu nhiên cục bộ.
- Xét về độ phủ hợp nhất trên tập Train: Top 10 luật bao phủ **`15,14%`** khách hàng và bắt được **`37,23%`** tổng số khách rời bỏ; Top 30 luật bao phủ **`22,84%`** khách hàng và bắt được **`50,15%`** tổng số khách rời bỏ.

### 6.3 Luật giữ chân (`Churn=No`)

Mười luật giữ chân giữ vững trên tập Holdout đều thuộc hai hình mẫu ổn định: **khách hàng lâu năm (`tenure 25–72` tháng) có cước thấp hoặc gói tối giản**, và **khách hàng hợp đồng 1 năm không dùng dịch vụ Internet**. Tiêu biểu là luật `MultipleLines=No & mc_bin=low & tenure_bin=25-48` đạt tỷ lệ giữ chân **`99,49%`** trên Train và **`97,67%`** trên Test.

Đáng chú ý, luật đơn biến `Contract=Two year → Churn=No` không xuất hiện trong bảng luật giữ chân do `confidence` trên Train đạt **`96,93%`** — thấp hơn `0,07` điểm phần trăm so với ngưỡng cứng `0,97` (trên Test đạt `97,71%`). Trường hợp này minh họa giới hạn của ngưỡng cắt cứng và khẳng định vai trò bổ trợ của Contrast Patterns: trong `contrast_patterns.csv`, `Contract=Two year` nổi bật với **`growth_rate = 11,43x`** (`32,32%` ở nhóm ở lại so với chỉ `2,83%` ở nhóm rời bỏ).

### 6.4 Contrast Patterns, Subgroup Discovery và kiểm tra độ nhạy

| Phân tích bổ trợ | Kết quả thực nghiệm chính thức |
|---|---|
| **Contrast Patterns tối giản** (`growth_rate ≥ 3,0`, `contrast_patterns.csv`) | `531` mẫu tương phản: **`269` mẫu** đặc trưng cho `Churn=Yes` và **`262` mẫu** đặc trưng cho `Churn=No` |
| **Subgroup Discovery** (`WRAcc`, beam search, `depth = 3`, `top 20`, `subgroups.csv`) | **`19 / 20`** nhóm con chứa `Contract=Month-to-month`; độ phủ `25,0%–54,9%`, tỷ lệ rời bỏ `42,9%–58,9%`. Nhóm dẫn đầu là `Contract=Month-to-month & OnlineSecurity=No` (`WRAcc = 0,0930`, phủ `37,2%` khách Train, churn `51,6%` Train / `49,8%` Test) |
| **Kiểm tra độ nhạy** (chia `tenure` theo tứ phân vị Train `9 / 29 / 56` tháng, `mining_sensitivity.csv`) | **`27 / 30` luật Top** duy trì ổn định (`Jaccard ≥ 0,70`). Ba luật không ổn định đều chứa `PaperlessBilling=Yes` |

Subgroup Discovery có xu hướng nhận diện các **nhóm rộng với mức rủi ro vừa phải** (do `WRAcc` ưu tiên độ phủ), trong khi luật kết hợp FP-Growth định vị các **nhóm hẹp với mức rủi ro rất cao**. Hai hướng bổ trợ trực tiếp cho nhau trong hoạch định chính sách: nhóm rộng phù hợp cho chiến dịch truyền thông đại trà, nhóm hẹp phù hợp cho kịch bản chăm sóc cá nhân hóa ưu tiên.

### 6.5 Sáu phân khúc hành vi rủi ro cao (`S1–S6`) và liên kết với mô hình dự đoán

Từ tập luật rời bỏ giữ vững trên Holdout, thuật toán tuyển chọn tham lam theo `lift` chọn ra `6` phân khúc hành vi đại diện đảm bảo độ chồng lấn giữa hai phân khúc bất kỳ không vượt quá `50%` quy mô nhóm nhỏ hơn (`reports/tables/mining_segments.csv`, hình `reports/figures/mining_segments.png`):

| Mã | Điều kiện phân khúc | SL Train | Churn (Train) | Churn (Test) | Tenure TB (tháng) | Cước TB (USD) | Số add-on TB |
|---|---|---:|---:|---:|---:|---:|---:|
| **S1** | `Fiber optic` + `OnlineSecurity=No` + `tenure 0-6` | 396 | **77,3%** | **74,3%** | 2,5 | 80,6 | 1,1 |
| **S2** | `Electronic check` + `addon 1-2` + `mc_bin=high` | 264 | 63,3% | 59,0% | 19,2 | 89,0 | 1,8 |
| **S3** | `Month-to-month` + `OnlineBackup=No` + `SeniorCitizen=Yes` | 367 | 62,1% | 55,5% | 18,5 | 77,7 | 1,4 |
| **S4** | `Partner=No` + `StreamingTV=Yes` + `addon 1-2` | 259 | 60,2% | 58,3% | 15,3 | 79,4 | 1,7 |
| **S5** | `StreamingTV=No` + `addon 0` + `auto_pay=No` | 355 | 58,0% | 53,5% | 6,9 | 57,9 | 0,0 |
| **S6** | `Fiber optic` + `Electronic check` + `StreamingMovies=No` | 498 | 56,4% | 60,7% | 17,8 | 80,3 | 1,2 |

**Tổng hợp liên kết đa tầng:**
- **Độ phủ tổng hợp của `S1–S6`:** Hợp sáu phân khúc bao phủ **`25,5%`** tập Train (tỷ lệ rời bỏ **`58,0%`**, nắm giữ **`55,6%`** tổng số khách rời bỏ) và **`25,4%`** tập Test (tỷ lệ rời bỏ **`55,3%`**, nắm giữ **`52,8%`** tổng số khách rời bỏ). Tỷ lệ sử dụng hợp đồng `Month-to-month` trong từng phân khúc dao động từ **`90,3%` đến `100%`**.
- **Đối chiếu với phân cụm T-M-S (`notebooks/04_tms_cluster.ipynb`):** Cụm `C1` (ngắn hạn, cước cao, ít dịch vụ cộng thêm; `33,87%` tập phân tích, tỷ lệ rời bỏ `47,36%`) khoanh vùng rủi ro ở mức vĩ mô, trong khi `S1–S6` chi tiết hóa thành các điều kiện hành vi cụ thể với mức rủi ro cao hơn hẳn (`56–77%`).
- **Liên kết với danh sách Top 20% rủi ro cao từ mô hình dự đoán (`notebooks/07_shap.ipynb`):** Trên tập Test, **`324 / 422`** khách hàng thuộc Top 20% rủi ro cao nhất (**`76,8%`**) khớp ít nhất một phân khúc `S1–S6`. Đáng chú ý, riêng phân khúc **`S1`** có **`174 / 179`** khách hàng (**`97,2%`**) nằm trọn trong nhóm Top 20% này.
- **Kết quả thí nghiệm RQ4 (`reports/tables/rq4_rules_features_cv.csv`, `rq4_test_comparison.csv`):** Đưa luật kết hợp làm đặc trưng nhị phân (khai phá thuần trong từng fold huấn luyện) **không cải thiện** mô hình dự đoán. Trên 5-Fold CV, thêm 10, 20, 30 luật đều làm PR-AUC giảm nhẹ với cả **Logistic Regression** (**`0,6700 → 0,6667 → 0,6619 → 0,6605`**) và **XGBoost** (**`0,6748 → 0,6700 → 0,6678 → 0,6652`**); mức giảm nhỏ hơn độ lệch chuẩn giữa các fold (`~0,03–0,05`), tức là không khác biệt. Nguyên nhân: luật được dựng từ chính các đặc trưng gốc nên không bổ sung thông tin mới; riêng 20 luật đứng một mình chỉ đạt PR-AUC **`~0,45–0,46`**. Trên tập Test (một lần chia), Logistic Regression + 10 luật tăng **`0,6166 → 0,6321`** còn XGBoost gần như không đổi (**`0,6424`** so với **`0,6400`**); mức tăng của LR ngược chiều CV và nằm trong dao động giữa các fold nên không được dùng làm bằng chứng. Giá trị của luật nằm ở **khả năng giải thích**: `76,8%` khách Top 20% rủi ro cao khớp ít nhất một phân khúc `S1–S6` (mục trên).

---

## 7. Kiểm soát rủi ro phương pháp luận và giới hạn diễn giải

| Rủi ro phương pháp luận | Biểu hiện tiềm ẩn | Biện pháp kiểm soát đã áp dụng |
|---|---|---|
| Bùng nổ số lượng luật | Sinh hàng nghìn luật tương tự, dư thừa thông tin | Giới hạn `max_len = 4`, lọc *minimum improvement* (`δ = 0,02`) và gom tuyển chọn thành `6` phân khúc ít chồng lấn |
| Luật hiển nhiên về cấu trúc | `InternetService=No → TechSupport=No internet service` | Loại bỏ toàn bộ giá trị cấu trúc tại bước tạo ma trận giao dịch (Mục 3.2) |
| Phụ thuộc ngưỡng rời rạc hóa | Luật chỉ xuất hiện khi chọn một cách chia cụ thể | Thực hiện kiểm tra độ nhạy bằng cách chia tứ phân vị thay thế và chỉ nhấn mạnh các mẫu đạt `Jaccard ≥ 0,70` |
| Quá khớp trên tập huấn luyện | Luật mạnh trên Train nhưng sụt giảm mạnh ngoài mẫu | Bắt buộc kiểm chứng độc lập trên tập Holdout (`2.110` KH) tại bước B5 |
| Diễn giải sai thành quan hệ nhân quả | Coi thuộc tính đi kèm là nguyên nhân trực tiếp gây rời bỏ | Diễn đạt nhất quán theo nghĩa *tương quan / gắn với*; nhấn mạnh yêu cầu thử nghiệm A/B trước khi kết luận tác động can thiệp |
| Thiên lệch do đặc trưng `tenure` | Luật `tenure` ngắn phản ánh thời điểm rời bỏ tại $T_0$ | Ghi nhận rõ giới hạn chồng lấn $W_{\text{obs}}$ – $W_{\text{churn}}$ tại [Định nghĩa Bài toán](./problem_definition.md) Mục 3.3 |

---

## 8. Tài liệu tham khảo

1. Agrawal, R., & Srikant, R. (1994). Fast algorithms for mining association rules in large databases. *Proceedings of the 20th International Conference on Very Large Data Bases (VLDB)*, 487–499.
2. Han, J., Pei, J., & Yin, Y. (2000). Mining frequent patterns without candidate generation. *Proceedings of the 2000 ACM SIGMOD International Conference on Management of Data*, 1–12.
3. Liu, B., Hsu, W., & Ma, Y. (1998). Integrating classification and association rule mining. *Proceedings of the Fourth International Conference on Knowledge Discovery and Data Mining (KDD)*, 80–86.
4. Li, W., Han, J., & Pei, J. (2001). CMAR: Accurate and efficient classification based on multiple class-association rules. *Proceedings of the 2001 IEEE International Conference on Data Mining (ICDM)*, 369–376.
5. Dong, G., & Li, J. (1999). Efficient mining of emerging patterns: Discovering trends and differences. *Proceedings of the Fifth ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD)*, 43–52.
6. Bay, S. D., & Pazzani, M. J. (2001). Detecting group differences: Mining contrast sets. *Data Mining and Knowledge Discovery*, 5(3), 213–246.
7. Wrobel, S. (1997). An algorithm for multi-relational discovery of subgroups. *Proceedings of the First European Symposium on Principles of Data Mining and Knowledge Discovery (PKDD)*, 78–87.
8. Lavrač, N., Kavšek, B., Flach, P., & Todorovski, L. (2004). Subgroup discovery with CN2-SD. *Journal of Machine Learning Research*, 5, 153–188.
9. Bayardo, R. J., Agrawal, R., & Gunopulos, D. (2000). Constraint-based rule mining in large, dense databases. *Data Mining and Knowledge Discovery*, 4(2–3), 217–240.
10. Webb, G. I. (2007). Discovering significant patterns. *Machine Learning*, 68(1), 1–33.
11. Verbeke, W., Dejaeger, K., Martens, D., Hur, J., & Baesens, B. (2012). New insights into churn prediction in the telecommunication sector: A profit driven data mining approach. *European Journal of Operational Research*, 218(1), 211–229.
12. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems (NeurIPS)*, 4765–4774.
13. Chapman, P., Clinton, J., Kerber, R., Khabaza, T., Reinartz, T., Shearer, C., & Wirth, R. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS Inc.
