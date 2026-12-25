# Cách tiếp cận Pattern Mining cho bài toán Churn

> **Trạng thái:** v1.0
> **Phụ thuộc:** [`problem_definition.md`](./problem_definition.md) - định nghĩa nhãn, tập phân tích 7.032 khách, tỷ lệ nền 26,58%
> **Notebook chính:** `notebooks/05_pattern_mining.ipynb` - **Module:** `src/mining.py` (kết hợp `src/features.py`)

Tài liệu này trả lời ba câu hỏi: nhóm sẽ dùng những kỹ thuật khai phá mẫu nào, chạy theo các bước ra sao với tham số nào, và kết quả bàn giao cho ai. Mục 6 có kết quả chính thức trên bộ Telco.

---

## 1. Vai trò của khai phá mẫu trong dự án

Mô hình dự đoán (XGBoost, LightGBM...) trả lời **"khách này có rời đi không"**, nhưng khó trả lời **"nhóm khách nào rời đi, vì tổ hợp lý do gì"**. Khai phá mẫu lấp khoảng trống đó bằng các mẫu dạng:

```
NẾU  InternetService = Fiber optic  VÀ  PaymentMethod = Electronic check  VÀ  tenure 0-6 tháng
THÌ  Churn = Yes   (confidence 76,6%, gấp 2,9 lần mức nền)
```

Mẫu dạng này có ba công dụng:

| Đầu ra | Người nhận | Dùng để |
|---|---|---|
| Luật và nhóm con rủi ro cao | TV1 | Viết chân dung phân khúc, đề xuất hành động giữ chân |
| Luật dưới dạng đặc trưng nhị phân | TV4 | Thêm vào mô hình, kiểm tra RQ4 |
| Biểu đồ, bảng luật | TV3, TV1 | Báo cáo và slide |

---

## 2. Tổng quan tài liệu

### 2.1 Các họ phương pháp liên quan

| Họ phương pháp | Ý tưởng | Công trình nền tảng | Áp dụng cho Telco |
|---|---|---|---|
| **Frequent itemset & association rules** | Tìm tổ hợp thuộc tính xuất hiện cùng nhau thường xuyên, sinh luật X → Y | Agrawal & Srikant (1994) - Apriori; Han, Pei & Yin (2000) - FP-Growth | Bước nền tảng. Dùng FP-Growth vì nhanh hơn Apriori trên dữ liệu dày |
| **Class association rules (CAR)** | Chỉ giữ luật có vế phải là nhãn lớp (`Churn = Yes`), có thể dùng luật để phân loại | Liu, Hsu & Ma (1998) - CBA; Li, Han & Pei (2001) - CMAR | **Phương pháp chính** cho RQ1 |
| **Contrast sets / emerging patterns** | Tìm mẫu có tần suất khác biệt lớn giữa hai nhóm | Bay & Pazzani (2001) - STUCCO; Dong & Li (1999) - emerging patterns | RQ2: mẫu phân biệt nhóm churn với nhóm ở lại, và mẫu giữ chân |
| **Subgroup discovery** | Tìm nhóm con có phân bố nhãn khác thường, cân bằng giữa kích thước và độ lệch | Wrobel (1997); Lavrač và cộng sự (2004) - CN2-SD | RQ3: nhóm con đủ lớn để làm chiến dịch |
| **Significant pattern mining** | Kiểm định thống kê để loại mẫu xuất hiện do ngẫu nhiên khi thử hàng nghìn tổ hợp | Webb (2007); Bayardo, Agrawal & Gunopulos (2000) - minimum improvement | Bước lọc bắt buộc trước khi báo cáo |
| **Churn trong viễn thông** | Đánh giá mô hình churn theo lợi nhuận, không chỉ theo độ chính xác | Verbeke và cộng sự (2012) | Khung đánh giá kinh doanh cho TV1 |

### 2.2 Những điểm rút ra từ tài liệu

1. **Luật nhiều không có nghĩa là tốt.** Với 51 item, khai phá ở support 3% đã sinh hơn 69.000 tập phổ biến. Phần lớn luật sinh ra là biến thể của nhau. Cần lọc trùng (minimum improvement) và kiểm định thống kê.
2. **Confidence một mình gây hiểu lầm.** Một luật confidence 30% nghe thấp nhưng vẫn cao hơn mức nền 26,6%. Luôn so với mức nền bằng **lift** hoặc **leverage**.
3. **Kiểm định trên dữ liệu độc lập.** Webb (2007) đề xuất khai phá trên một phần dữ liệu và kiểm tra trên phần còn lại (holdout), thay vì chỉ hiệu chỉnh p-value.
4. **Mẫu là tương quan, không phải nhân quả.** "Electronic check → churn" không có nghĩa là đổi phương thức thanh toán sẽ giữ được khách.

---

## 3. Chuẩn bị dữ liệu giao dịch

Thuật toán khai phá luật làm việc trên **tập item**, nên mỗi khách hàng được chuyển thành một "giao dịch" gồm các item dạng `thuộc_tính=giá_trị`.

```
Khách 7590-VHVEG  →  { gender=Female, Partner=Yes, InternetService=DSL, OnlineBackup=Yes,
                       Contract=Month-to-month, PaymentMethod=Electronic check,
                       tenure_bin=0-6, mc_bin=low, addon_bin=1-2, Churn=No, ... }
```

### 3.1 Rời rạc hóa biến số

| Biến | Cách chia | Các nhóm | Lý do |
|---|---|---|---|
| `tenure` | Mốc nghiệp vụ | 0-6, 7-12, 13-24, 25-48, 49-72 tháng | Khớp với chu kỳ hợp đồng; tách giai đoạn onboarding |
| `MonthlyCharges` | Tam phân vị (fit trên train) | low ≤ 50,4; mid ≤ 83,9; high > 83,9 | Mỗi nhóm khoảng 1/3 khách, tránh nhóm quá nhỏ |
| `TotalCharges` | **Bỏ** | - | Gần trùng với `tenure × MonthlyCharges` |
| Số dịch vụ cộng thêm (mới) | Theo ý nghĩa | 0, 1-2, 3+ | Trục S của T-M-S |

**Kiểm tra độ nhạy:** chạy lại với một cách chia khác (ví dụ tenure chia theo tứ phân vị) và báo cáo các luật vẫn giữ nguyên. Luật chỉ xuất hiện với một cách chia là luật yếu.

### 3.2 Làm sạch item

| Việc | Chi tiết |
|---|---|
| Bỏ item cấu trúc | Bỏ `*=No internet service` và `MultipleLines=No phone service`. Chúng luôn đi cùng `InternetService=No` / `PhoneService=No` nên sinh luật hiển nhiên |
| Chuẩn hóa nhãn | `SeniorCitizen` 0/1 → No/Yes |
| Item suy diễn | `AutoPay = Yes/No` (gộp 2 phương thức thanh toán tự động) |
| Bỏ cột | `customerID`, `TotalCharges` |

Kết quả: **51 item**, ma trận one-hot dạng boolean.

---

## 4. Quy trình khai phá

```
 Bảng khách hàng ──► [B1] Giao dịch ──► [B2] FP-Growth ──► [B3] Luật → Churn
                                                                  │
          [B6] Bàn giao ◄── [B5] Kiểm định holdout ◄── [B4] Lọc trùng + Fisher
                                                                  │
                         [B7] Contrast & subgroup discovery (song song với B3-B5)
```

| Bước | Việc | Công cụ | Tham số khởi đầu |
|---|---|---|---|
| **B1** | Chia train/holdout stratified 70/30, tạo giao dịch như mục 3 | `pandas` | `random_state=42` |
| **B2** | Khai phá tập phổ biến **trên train** | `mlxtend.frequent_patterns.fpgrowth` | `min_support=0.03` (khoảng 150 khách), `max_len=4` |
| **B3** | Sinh luật có vế phải `Churn=Yes` | `mlxtend.frequent_patterns.association_rules` | `min_confidence=0.5`, `lift ≥ 1.5` |
| **B4a** | Lọc trùng bằng **minimum improvement**: chỉ giữ luật có confidence cao hơn mọi luật tổng quát hơn (bỏ bớt điều kiện) ít nhất δ | Code tự viết | `δ = 0.02` |
| **B4b** | Kiểm định Fisher exact một phía cho từng luật, hiệu chỉnh Bonferroni | `scipy.stats.fisher_exact` | `α = 0.05 / số luật` |
| **B5** | Kiểm tra trên holdout: luật còn giữ confidence ≥ 0,5 với ít nhất 30 khách khớp | Code tự viết | - |
| **B6** | Xếp hạng theo lift, gom nhóm luật cùng "lõi", chọn top 10-20 để diễn giải | - | ≤ 4 điều kiện mỗi luật |
| **B7a** | **Luật giữ chân**: vế phải `Churn=No`, confidence ≥ 0,97 | như B3 | Cũng phải lọc trùng như B4a |
| **B7b** | **Subgroup discovery**: tìm nhóm con tối đa WRAcc với đích `Churn=Yes` | `pysubgroup` | beam search, `depth=3`, top 20 |
| **B7c** | **Tách theo nhãn phụ**: chạy B2-B5 riêng cho `early_churn` và `late_churn` | như trên | Tùy kết quả họp nhóm |

### 4.1 Các độ đo dùng trong báo cáo

| Độ đo | Công thức | Đọc như thế nào |
|---|---|---|
| Support | P(X ∧ Churn) | Luật bao phủ bao nhiêu % khách |
| Confidence | P(Churn \| X) | Trong nhóm X, bao nhiêu % rời bỏ |
| Lift | Confidence / P(Churn) | Gấp bao nhiêu lần mức nền 26,6% |
| Leverage | P(X ∧ Churn) - P(X)·P(Churn) | Số khách churn "dôi ra" so với kỳ vọng |
| WRAcc | P(X) · (P(Churn \| X) - P(Churn)) | Cân bằng kích thước nhóm và độ lệch - dùng cho subgroup discovery |
| Growth rate | Supp(X \| churn) / Supp(X \| ở lại) | Dùng cho contrast / emerging patterns, ngưỡng đề xuất ≥ 3 |

### 4.2 Biến mẫu thành đặc trưng cho mô hình (RQ4)

1. Lấy top K luật (K = 10, 20, 30) sau bước B5.
2. Mỗi luật thành một cột nhị phân: `rule_k = 1` nếu khách khớp mọi điều kiện của luật.
3. TV4 so sánh 3 cấu hình trên cùng các fold CV: (a) đặc trưng gốc, (b) đặc trưng gốc + đặc trưng luật, (c) chỉ đặc trưng luật.
4. **Luật phải được khai phá chỉ trên fold train** của từng fold để tránh rò rỉ.

---

## 5. Cấu trúc code

```
src/
├── features.py                # build_transactions / chia train-test 70-30, rules_to_features
└── mining.py                  # mine_rules, min_improvement_filter, fisher_filter, holdout_check, sensitivity_check
notebooks/
└── 05_pattern_mining.ipynb    # chạy B1-B7, xuất bảng luật và biểu đồ
reports/
└── tables/
    ├── rules_churn.csv
    ├── rules_retention.csv
    └── subgroups.csv
```

Khung code cho bước B2-B3:

```python
from mlxtend.frequent_patterns import fpgrowth, association_rules

itemsets = fpgrowth(T_train, min_support=0.03, use_colnames=True, max_len=4)
rules = association_rules(itemsets, metric="confidence", min_threshold=0.5)
churn_rules = rules[
    (rules["consequents"] == frozenset({"Churn=Yes"})) & (rules["lift"] >= 1.5)
].sort_values("lift", ascending=False)
```

---

## 6. Kết quả chính thức

Chạy quy trình B1-B5 với tham số ở mục 4 trên phép chia chính thức của `src/features.py`: **4.922 khách train / 2.110 khách test**, stratified 70/30, `random_state=42`. Tỷ lệ churn: 26,57% (train) / 26,59% (test). Nguồn: `notebooks/05_pattern_mining.ipynb`, bảng `reports/tables/mining_funnel.csv`, `rules_churn.csv`, `rules_retention.csv`.

> Bản chạy thử trước đây (phép chia ngẫu nhiên 4.962 / 2.070) cho 425 luật và 88% giữ vững trên holdout. Kết quả chính thức dưới đây thay thế bản đó.

### 6.1 Số lượng luật qua từng bước lọc

| Bước | `Churn=Yes` | `Churn=No` |
|---|---:|---:|
| Item mô tả khách hàng (không tính 2 item nhãn) | 49 | 49 |
| Tập phổ biến (support ≥ 3%, ≤ 4 item) | 68.761 | 68.761 |
| Luật đạt ngưỡng (`Churn=Yes`: conf ≥ 0,5, lift ≥ 1,5 · `Churn=No`: conf ≥ 0,97) | 907 | 265 |
| Sau lọc trùng minimum improvement (δ = 0,02) | **444** | **19** |
| Sau kiểm định Fisher + Bonferroni | 444 | 19 |
| Giữ vững trên test (conf ≥ ngưỡng, ≥ 30 khách khớp) | **331 / 444 (74,5%)** | **10 / 19** |

Nhận xét:
- Lọc trùng loại 51% luật rời bỏ và 93% luật giữ chân. Đây là bước lọc có tác dụng lớn nhất.
- Kiểm định Fisher không loại thêm luật nào: với support ≥ 3% (mỗi luật có ít nhất khoảng 148 khách rời bỏ), mọi luật có lift ≥ 1,5 đều có ý nghĩa thống kê.
- **74,5% luật giữ vững, thấp hơn mục tiêu ≥ 80%** (`problem_definition.md` mục 7). Cả 113 luật không giữ vững đều có đủ khách khớp trên test; chúng rơi vì confidence trên test giảm xuống 0,40-0,50, sát ngưỡng 0,5. Các luật này vốn có confidence trên train thấp (trung vị 0,524 so với 0,565 của nhóm giữ vững). Các luật mạnh ở đầu bảng đều giữ vững.

### 6.2 Top 10 luật rời bỏ giữ vững trên test (xếp theo lift trên train)

| # | Điều kiện | Số khách trong nhóm (train) | Support | Confidence | Lift | Confidence (test) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Fiber optic + OnlineSecurity=No + tenure 0-6 | 396 | 6,2% | 77,3% | 2,91 | 74,3% |
| 2 | Fiber optic + PaperlessBilling=Yes + tenure 0-6 | 333 | 5,2% | 77,2% | 2,90 | 76,2% |
| 3 | Fiber optic + gender=Female + tenure 0-6 | 226 | 3,5% | 77,0% | 2,90 | 73,6% |
| 4 | Fiber optic + tenure 0-6 | 428 | 6,5% | 74,5% | 2,80 | 73,4% |
| 5 | OnlineSecurity=No + Electronic check + tenure 0-6 | 424 | 6,2% | 72,2% | 2,72 | 70,8% |
| 6 | OnlineSecurity=No + PaperlessBilling=Yes + tenure 0-6 | 479 | 7,0% | 71,6% | 2,69 | 70,5% |
| 7 | PaperlessBilling=Yes + Electronic check + tenure 0-6 | 354 | 5,1% | 71,5% | 2,69 | 77,0% |
| 8 | PaperlessBilling=Yes + TechSupport=No + tenure 0-6 | 472 | 6,8% | 70,8% | 2,66 | 73,5% |
| 9 | Electronic check + TechSupport=No + tenure 0-6 | 431 | 6,2% | 70,3% | 2,65 | 72,1% |
| 10 | OnlineSecurity=No + TechSupport=No + tenure 0-6 | 604 | 8,6% | 70,2% | 2,64 | 65,6% |

**Cách đọc:**
- Cả 10 luật xoay quanh **một lõi**: khách mới (0-6 tháng) kèm Fiber optic, Electronic check, hóa đơn điện tử hoặc thiếu dịch vụ hỗ trợ. Trong top 30 luật giữ vững, 27 luật chứa `tenure_bin=0-6`.
- Luật số 3 có `gender=Female` chỉ tốt hơn luật số 4 đúng 2,5 điểm phần trăm, vừa qua ngưỡng δ = 0,02. Đây nhiều khả năng là nhiễu: EDA cho thấy giới tính không liên quan đến churn (Chi-square p = 0,49 ở `02_eda_demographics_churn`), và chỉ 3 / 331 luật giữ vững chứa `gender`.
- 10 luật top bao phủ 15,1% khách train và 37,2% số khách rời bỏ. 30 luật top bao phủ 22,8% khách và 50,2% số khách rời bỏ.

### 6.3 Luật giữ chân

10 luật giữ vững đều thuộc hai nhóm: **khách lâu năm (25-72 tháng) có cước thấp hoặc dùng ít dịch vụ**, và **hợp đồng 1 năm không dùng Internet**. Ví dụ `MultipleLines=No + cước thấp + tenure 25-48` có confidence 99,5%.

Luật `Contract=Two year → Churn=No` không có trong danh sách vì confidence trên train là 96,9%, ngay dưới ngưỡng 0,97 (trên test là 97,7%). Đây là ví dụ cho thấy ngưỡng cứng có thể loại một mẫu quan trọng. Contrast patterns (B7a) vẫn bắt được mẫu này: `Contract=Two year` xuất hiện trong nhóm ở lại nhiều gấp 11,4 lần nhóm rời bỏ.

### 6.4 Contrast patterns, subgroup discovery và độ nhạy

| Phân tích | Kết quả |
|---|---|
| Contrast patterns tối giản (growth rate ≥ 3) | 269 mẫu cho nhóm rời bỏ, 262 mẫu cho nhóm ở lại (`contrast_patterns.csv`) |
| Subgroup discovery (WRAcc, beam search, độ sâu 3, top 20) | 19 / 20 nhóm chứa `Contract=Month-to-month`; độ phủ 25-55% khách, tỷ lệ churn 43-59% (`subgroups.csv`) |
| Độ nhạy: tenure chia theo tứ phân vị train (mốc 9 / 29 / 56 tháng) | 27 / 30 luật top ổn định (Jaccard ≥ 0,7). Ba luật không ổn định đều chứa `PaperlessBilling=Yes` (`mining_sensitivity.csv`) |

Subgroup discovery tìm **nhóm rộng, rủi ro vừa** vì WRAcc thưởng cho độ phủ. Luật kết hợp tìm **nhóm hẹp, rủi ro cao**. Hai cách bổ sung cho nhau: nhóm rộng cho chiến dịch đại trà, nhóm hẹp cho chăm sóc ưu tiên.

### 6.5 Phân khúc ứng viên S1-S6

Chọn tối đa 6 luật giữ vững theo lift, hai luật bất kỳ trùng nhau không quá 50% khách của nhóm nhỏ hơn (`mining_segments.csv`, hình `mining_segments.png`).

| Phân khúc | Điều kiện | Số khách (train) | Churn train | Churn test | Tenure TB | Cước TB | Số add-on TB |
|---|---|---:|---:|---:|---:|---:|---:|
| S1 | Fiber optic + OnlineSecurity=No + tenure 0-6 | 396 | 77% | 74% | 2,5 | 80,6 | 1,1 |
| S2 | Electronic check + 1-2 add-on + cước cao | 264 | 63% | 59% | 19,2 | 89,0 | 1,8 |
| S3 | Month-to-month + OnlineBackup=No + SeniorCitizen | 367 | 62% | 55% | 18,5 | 77,7 | 1,4 |
| S4 | Partner=No + StreamingTV=Yes + 1-2 add-on | 259 | 60% | 58% | 15,3 | 79,4 | 1,7 |
| S5 | StreamingTV=No + 0 add-on + không thanh toán tự động | 355 | 58% | 54% | 6,9 | 57,9 | 0,0 |
| S6 | Fiber optic + Electronic check + StreamingMovies=No | 498 | 56% | 61% | 17,8 | 80,3 | 1,2 |

- Hợp lại, S1-S6 gồm 25,5% khách train, tỷ lệ churn 58,0%, và chứa 55,6% số khách rời bỏ. Trên test: 25,4% khách, churn 55,3%.
- 90-100% khách mỗi phân khúc dùng hợp đồng Month-to-month.
- Kết nối với mô hình (`07_shap.ipynb`): 76,8% khách thuộc top 20% rủi ro cao trên test khớp ít nhất một phân khúc S1-S6; riêng S1 có 174 / 179 khách nằm trong top 20%.
- Đối chiếu với cụm T-M-S: xem `04_tms_cluster.ipynb` và `tms_clusters_profile.csv`.

---

## 7. Phân công

| Thành viên | Việc trong mảng khai phá mẫu | Hạn |
|---|---|---|
| TV1 | Duyệt định nghĩa item, gom luật thành phân khúc, viết chân dung và đề xuất hành động | Tuần 4 |
| TV2 | `src/features.py` (phần rời rạc hóa fit trên train): chuẩn bị dữ liệu đầu vào, test không rò rỉ | Tuần 1 |
| TV3 | `src/mining.py`, notebook `05_pattern_mining`: chạy B1-B7, kiểm tra độ nhạy, xuất bảng và biểu đồ | Tuần 2-3 |
| TV4 | `rules_to_features` + `src/models.py`, thí nghiệm RQ4 với khai phá luật trong từng fold | Tuần 3 |

### Tiêu chí hoàn thành

- [ ] Notebook `05_pattern_mining` chạy lại từ đầu ra cùng kết quả (seed 42).
- [ ] Mỗi luật báo cáo có đủ: điều kiện, số khách, support, confidence, lift, kết quả holdout.
- [ ] Có bảng kiểm tra độ nhạy với cách rời rạc hóa thứ hai.
- [ ] Top luật đã gom thành 3-6 phân khúc có tên và chân dung.
- [ ] Đã ghi rõ trong báo cáo: mẫu là tương quan, không phải nhân quả.

---

## 8. Rủi ro và cách xử lý

| Rủi ro | Dấu hiệu | Cách xử lý |
|---|---|---|
| Bùng nổ số luật | Hàng nghìn luật, nhiều biến thể | Minimum improvement, giới hạn `max_len=4`, gom theo lõi |
| Luật hiển nhiên | `InternetService=No → TechSupport=No internet service` | Đã bỏ item cấu trúc (mục 3.2) |
| Phụ thuộc cách chia nhóm | Luật biến mất khi đổi mốc tenure | Kiểm tra độ nhạy, chỉ báo cáo luật ổn định |
| Quá khớp với train | Luật mạnh trên train nhưng yếu trên holdout | Bắt buộc bước B5 |
| Diễn giải sai thành nhân quả | "Bỏ Electronic check sẽ giảm churn" | Diễn đạt "gắn với", đề xuất thử nghiệm A/B nếu muốn khẳng định |
| Thiên lệch do tenure | Luật tenure ngắn phản ánh thời điểm rời đi | Đọc mục 3.3 của `problem_definition.md` |

---

## 9. Tài liệu tham khảo

> Thông tin dưới đây đủ để tìm bài gốc. Khi đưa vào báo cáo, cần kiểm tra lại tập, số trang và định dạng trích dẫn theo yêu cầu của môn học.

1. Agrawal, R., & Srikant, R. (1994). Fast algorithms for mining association rules. *Proceedings of the 20th VLDB Conference*.
2. Han, J., Pei, J., & Yin, Y. (2000). Mining frequent patterns without candidate generation. *Proceedings of ACM SIGMOD*.
3. Liu, B., Hsu, W., & Ma, Y. (1998). Integrating classification and association rule mining. *Proceedings of KDD-98*.
4. Li, W., Han, J., & Pei, J. (2001). CMAR: Accurate and efficient classification based on multiple class-association rules. *Proceedings of IEEE ICDM*.
5. Dong, G., & Li, J. (1999). Efficient mining of emerging patterns: Discovering trends and differences. *Proceedings of KDD-99*.
6. Bay, S. D., & Pazzani, M. J. (2001). Detecting group differences: Mining contrast sets. *Data Mining and Knowledge Discovery*.
7. Wrobel, S. (1997). An algorithm for multi-relational discovery of subgroups. *Proceedings of PKDD*.
8. Lavrač, N., Kavšek, B., Flach, P., & Todorovski, L. (2004). Subgroup discovery with CN2-SD. *Journal of Machine Learning Research*.
9. Bayardo, R. J., Agrawal, R., & Gunopulos, D. (2000). Constraint-based rule mining in large, dense databases. *Data Mining and Knowledge Discovery*.
10. Webb, G. I. (2007). Discovering significant patterns. *Machine Learning*.
11. Verbeke, W., Dejaeger, K., Martens, D., Hur, J., & Baesens, B. (2012). New insights into churn prediction in the telecommunication sector: A profit driven data mining approach. *European Journal of Operational Research*.
12. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*.
13. Chapman, P., và cộng sự (2000). *CRISP-DM 1.0: Step-by-step data mining guide*.
