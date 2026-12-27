# Định nghĩa Bài toán — Dự đoán Khách hàng Rời bỏ và Khai phá Mẫu Hành vi

> **Phiên bản:** Bản chính thức (Final)  
> **Môn học:** Phân tích và Khai phá dữ liệu — Trường Đại học Công nghệ, ĐHQGHN (UET)  
> **Bộ dữ liệu:** Telco Customer Churn (IBM Sample Dataset)  
> **Tài liệu liên quan:** [Phương pháp Khai phá Mẫu Hành vi (`pattern_mining_approach.md`)](./pattern_mining_approach.md)

Mọi số liệu thống kê trong tài liệu này được tính toán trực tiếp trên tệp dữ liệu gốc `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` (`7.043` bản ghi) và tập phân tích chính thức (`7.032` khách hàng có `tenure > 0`).

---

## 1. Bối cảnh và mục tiêu

Trong ngành viễn thông, chi phí giữ chân một khách hàng hiện hữu thấp hơn đáng kể so với chi phí thu hút một khách hàng mới. Trên bộ dữ liệu khảo sát gồm `7.043` khách hàng sử dụng dịch vụ điện thoại và Internet, khoảng một phần tư số khách hàng đã chấm dứt dịch vụ trong tháng gần nhất trước thời điểm trích xuất. Do đó, doanh nghiệp cần giải quyết đồng thời hai câu hỏi cốt lõi: **những khách hàng nào có nguy cơ rời bỏ cao** và **những tổ hợp yếu tố hành vi nào gắn liền với nguy cơ đó**.

Nghiên cứu đặt ra hai mục tiêu song song:

| Mã | Mục tiêu | Loại bài toán | Câu hỏi trọng tâm |
|---|---|---|---|
| **M1** | **Khai phá hành vi** | Không giám sát / Mô tả (Unsupervised / Descriptive) | Nhóm khách hàng nào, với tổ hợp đặc điểm nào, có rủi ro rời bỏ cao bất thường so với mặt bằng chung? |
| **M2** | **Dự đoán khách hàng rời bỏ** | Phân loại có giám sát (Supervised Classification) | Với một khách hàng cụ thể, xác suất rời bỏ dịch vụ là bao nhiêu? |

Mục tiêu **M1** cung cấp tri thức hành vi dễ diễn giải và đặc trưng đầu vào bổ trợ cho **M2**; mục tiêu **M2** tạo ra danh sách xếp hạng khách hàng rủi ro cao để ưu tiên nguồn lực. Sự kết hợp của hai mục tiêu cho phép xây dựng chiến lược giữ chân trúng đích theo từng phân khúc khách hàng.

---

## 2. Dữ liệu

### 2.1 Nguồn dữ liệu

| Thuộc tính | Thông tin chi tiết |
|---|---|
| Tên bộ dữ liệu | Telco Customer Churn |
| Nguồn gốc | IBM Sample Dataset (phát hành công khai trên Kaggle: `blastchar/telco-customer-churn`) |
| Đường dẫn trong dự án | `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` |
| Kích thước | `7.043` dòng × `21` cột |
| Đơn vị phân tích | 1 dòng = 1 khách hàng (định danh duy nhất qua `customerID`) |
| Dạng dữ liệu | **Cắt ngang (cross-sectional):** ảnh chụp tại một thời điểm duy nhất, không có lịch sử giao dịch theo ngày |

### 2.2 Cấu trúc các nhóm thuộc tính

| Nhóm thuộc tính | Các cột | Ghi chú |
|---|---|---|
| Định danh | `customerID` | Chỉ dùng để tra cứu, loại bỏ khỏi quá trình mô hình hóa và khai phá mẫu |
| Nhân khẩu học | `gender`, `SeniorCitizen`, `Partner`, `Dependents` | `SeniorCitizen` mã hóa `0`/`1`; các cột còn lại dạng `Yes`/`No` hoặc `Male`/`Female` |
| Gắn bó | `tenure` | Số tháng đã sử dụng dịch vụ, nhận giá trị từ `0` đến `72` |
| Dịch vụ lõi | `PhoneService`, `MultipleLines`, `InternetService` | `InternetService` gồm `DSL`, `Fiber optic`, `No` |
| Dịch vụ cộng thêm | `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` | Có giá trị cấu trúc `No internet service` khi `InternetService = No` |
| Hợp đồng và thanh toán | `Contract`, `PaperlessBilling`, `PaymentMethod` | `Contract` gồm `Month-to-month`, `One year`, `Two year` |
| Chi phí | `MonthlyCharges`, `TotalCharges` | `TotalCharges` ở tệp gốc lưu dạng chuỗi ký tự |
| **Nhãn mục tiêu** | `Churn` | `Yes` (rời bỏ) / `No` (ở lại) |

### 2.3 Kiểm tra chất lượng và quy tắc tiền xử lý

| Vấn đề dữ liệu | Hiện trạng | Quy tắc xử lý chính thức |
|---|---|---|
| `TotalCharges` rỗng | `11` dòng, **tất cả đều có `tenure = 0` và `Churn = No`** (khách hàng mới gia nhập, chưa phát sinh kỳ hóa đơn) | Ở tầng dữ liệu sạch (`data/processed/clean_data.csv`, giữ đủ `7.043` dòng phục vụ kiểm tra chất lượng và EDA tổng quan), `TotalCharges` được ép sang kiểu số thực và điền bằng `MonthlyCharges`. Ở tầng tập phân tích (`tenure > 0`, `7.032` dòng), `11` bản ghi này được loại bỏ (xem Mục 4.3). |
| `TotalCharges` sai kiểu | Lưu dưới dạng chuỗi ký tự | Ép kiểu sang số thực (`float64`). |
| Giá trị cấu trúc | `No internet service` và `No phone service` là hệ quả trực tiếp của `InternetService = No` và `PhoneService = No` | Giữ nguyên khi huấn luyện mô hình dữ liệu bảng; loại bỏ khỏi ma trận giao dịch khai phá mẫu nhằm tránh sinh các luật hiển nhiên. |
| Quan hệ gần cộng tuyến | `TotalCharges ≈ tenure × MonthlyCharges` (chênh lệch trung vị xấp xỉ `0%`) | Giữ lại trong mô hình dự đoán dạng bảng (nhất là các mô hình cây); loại `TotalCharges` khỏi dữ liệu giao dịch khai phá mẫu để tránh sinh luật dư thừa. |
| Trùng lặp và thiếu khác | Không có bản ghi trùng lặp và không còn giá trị thiếu ngoài `11` ô `TotalCharges` nêu trên | Không phát sinh xử lý bổ sung. |

### 2.4 Bức tranh phân phối nền (tập phân tích `7.032` khách hàng, `tenure > 0`)

- **Quy mô tập phân tích:** `7.032` khách hàng, trong đó `1.869` khách hàng rời bỏ → tỷ lệ nền **26,58%** (mất cân bằng lớp ở mức vừa phải, xấp xỉ `1 : 2,76`).
- **Tập trung ở giai đoạn đầu:** `1.037 / 1.869` (**55,48%**) tổng số khách hàng rời bỏ có thâm niên `tenure ≤ 12` tháng.

Bảng dưới đây trình bày tỷ lệ rời bỏ đơn biến trên đúng `N = 7.032` khách hàng của tập phân tích — đây là mốc đối chiếu cơ sở mà các tổ hợp hành vi đa biến cần vượt qua để mang lại giá trị gia tăng:

| Thuộc tính | Giá trị | Số khách hàng | Tỷ lệ rời bỏ |
|---|---|---:|---:|
| `Contract` | `Month-to-month` | 3.875 | **42,71%** |
| | `One year` | 1.472 | 11,28% |
| | `Two year` | 1.685 | 2,85% |
| `InternetService` | `Fiber optic` | 3.096 | **41,89%** |
| | `DSL` | 2.416 | 19,00% |
| | `No` | 1.520 | 7,43% |
| `PaymentMethod` | `Electronic check` | 2.365 | **45,29%** |
| | `Mailed check` | 1.604 | 19,20% |
| | `Bank transfer (automatic)` | 1.542 | 16,73% |
| | `Credit card (automatic)` | 1.521 | 15,25% |
| `tenure` (nhóm tháng) | `0–6` | 1.470 | **53,33%** |
| | `7–12` | 705 | 35,89% |
| | `13–24` | 1.024 | 28,71% |
| | `25–48` | 1.594 | 20,39% |
| | `49–72` | 2.239 | 9,51% |
| `SeniorCitizen` | `Yes` (`1`) | 1.142 | 41,68% |
| `TechSupport` | `No` | 3.472 | 41,65% |
| `OnlineSecurity` | `No` | 3.497 | 41,78% |

---

## 3. Định nghĩa mốc thời gian

### 3.1 Đặc thù dữ liệu cắt ngang

Bộ dữ liệu Telco Customer Churn là **ảnh chụp trạng thái tại một thời điểm**, không kèm dấu thời gian của từng giao dịch hay hóa đơn. Do đó, nghiên cứu không thể dựng cửa sổ quan sát cố định theo ngày lịch như đối với dữ liệu nhật ký giao dịch. Thay vào đó, các mốc thời gian được định nghĩa ở mức khái niệm bám sát cấu trúc sinh dữ liệu gốc.

### 3.2 Các mốc và cửa sổ khái niệm

| Ký hiệu | Tên gọi | Định nghĩa |
|---|---|---|
| **$T_0$** | Thời điểm trích xuất (snapshot date) | Thời điểm dữ liệu được ghi nhận. Mọi thuộc tính phản ánh trạng thái tại $T_0$ (hoặc tại tháng rời đi đối với khách hàng có `Churn = Yes`). |
| **$W_{\text{churn}}$** | Cửa sổ rời bỏ (label window) | Khoảng $(T_0 - 1\text{ tháng},\, T_0]$. Theo mô tả gốc của bộ dữ liệu, `Churn = Yes` nghĩa là khách hàng đã chấm dứt dịch vụ trong tháng cuối cùng. |
| **$W_{\text{obs}}$** | Cửa sổ quan sát (observation window) | Khoảng $[T_0 - \text{tenure}_i,\, T_0]$ của từng khách hàng $i$, tính từ ngày gia nhập đến $T_0$, có độ dài thay đổi theo từng khách hàng (tối đa `72` tháng). |

```text
   Ngày gia nhập                                                       Thời điểm trích xuất
   (T0 - tenure_i)                                    T0 - 1 tháng            T0
        |------------------------------------------------------|---------------|
        |<------------- Cửa sổ quan sát W_obs (độ dài = tenure_i) ------------>|
                                                               |<- W_churn --->|
                                                                 Churn = Yes nếu
                                                                 rời bỏ ở đây
```

### 3.3 Hệ quả phương pháp luận cần lưu ý

1. **Chồng lấn giữa cửa sổ quan sát và cửa sổ rời bỏ:** Các đặc trưng như `tenure`, `TotalCharges` và trạng thái sử dụng dịch vụ đều được đo đến $T_0$, tức bao trùm cả tháng khách hàng rời bỏ. Đây là giới hạn cố hữu của dữ liệu cắt ngang; cách thiết kế cửa sổ tách bạch kèm khoảng trễ (*gap*) trên dữ liệu giao dịch thực tế được trình bày tại Mục 10.
2. **Cách diễn giải biến `tenure`:** Đối với khách hàng rời bỏ, `tenure` là tổng thời gian gắn bó trước khi chấm dứt dịch vụ. Vì vậy, mẫu dạng `tenure 0–6 tháng → Churn = Yes` cần được hiểu là *rủi ro rời bỏ tập trung cao ở giai đoạn đầu*, không diễn giải theo quan hệ nhân quả rằng cứ sử dụng dưới 6 tháng thì sẽ rời bỏ.
3. **Chiến lược chia dữ liệu và kiểm định chéo:** Do không có trục thời gian thực, nghiên cứu không tách tập huấn luyện/kiểm thử theo thời gian mà áp dụng phép chia **ngẫu nhiên có phân tầng (Stratified) 70/30** (`4.922` khách hàng Train / `2.110` khách hàng Test) kết hợp **Stratified 5-Fold Cross-Validation** trên tập Train với `random_state = 42`.

---

## 4. Định nghĩa ranh giới Churn

### 4.1 Nhãn chính

Với mỗi khách hàng $i$ thuộc tập phân tích (`tenure_i ≥ 1`):

```text
y_i = 1  (rời bỏ)   nếu khách hàng i chấm dứt dịch vụ trong W_churn = (T0 - 1 tháng, T0]
y_i = 0  (ở lại)    nếu khách hàng i vẫn đang sử dụng dịch vụ tại T0
```

Nhãn được lấy trực tiếp từ cột `Churn`, bao gồm cả trường hợp rời bỏ chủ động lẫn bị động do bộ dữ liệu gốc không tách biệt hai nguyên nhân này.

### 4.2 Phân tầng mô tả theo thời điểm rời bỏ (`early_churn` và `late_churn`)

Hai chỉ báo mô tả dưới đây được dùng để phân tích sự khác biệt về độ gắn bó giữa các cụm khách hàng T-M-S, **không được sử dụng làm biến đầu vào** cho mô hình dự đoán:

| Chỉ báo mô tả | Điều kiện xác định | Số khách hàng | Tỷ trọng trong nhóm Churn | Ý nghĩa phân tích |
|---|---|---:|---:|---|
| `early_churn` | `Churn = Yes` và `tenure ≤ 12` | 1.037 | 55,48% | Phản ánh rời bỏ sớm (thường gắn với trải nghiệm hòa mạng ban đầu và kỳ vọng giá cước) |
| `late_churn` | `Churn = Yes` và `tenure > 12` | 832 | 44,52% | Phản ánh rời bỏ muộn sau giai đoạn gắn bó (thường gắn với nhạy cảm giá, cạnh tranh hoặc chất lượng dịch vụ) |

### 4.3 Quy tắc loại trừ

| Quy tắc | Số bản ghi loại bỏ | Lý do phương pháp luận |
|---|---:|---|
| Loại khách hàng có `tenure = 0` | 11 | Gia nhập ngay trong tháng trích xuất, chưa có cửa sổ quan sát, `TotalCharges` rỗng và không hình thành nhãn rời bỏ có ý nghĩa thống kê |

**Tập phân tích chính thức:** **`7.032` khách hàng**, gồm **`1.869` khách hàng rời bỏ (`26,58%`)** và **`5.163` khách hàng ở lại (`73,42%`)**.

### 4.4 Tính kiểm duyệt phải (Right-Censored Data)

Nhãn `Churn = No` chỉ cho biết khách hàng *chưa rời bỏ tại thời điểm $T_0$*, không khẳng định khách hàng sẽ tiếp tục ở lại trong các tháng kế tiếp. Chẳng hạn, một khách hàng mới gắn bó 2 tháng có `Churn = No` vẫn có khả năng rời bỏ ở tháng tiếp theo. Do đó, các mô hình trong nghiên cứu ước lượng rủi ro rời bỏ tại mặt cắt $T_0$, còn phân tích sống còn (Kaplan-Meier theo loại hợp đồng) được xác định là hướng mở rộng cho các nghiên cứu kế tiếp (Mục 10).

---

## 5. Câu hỏi nghiên cứu và khung đặc trưng hành vi T-M-S

| Mã | Câu hỏi nghiên cứu | Phương pháp tiếp cận |
|---|---|---|
| **RQ1** | Tổ hợp đặc điểm nào gắn với tỷ lệ rời bỏ **cao bất thường** so với mức nền `26,58%`? | Khai phá luật kết hợp lớp đích (Class Association Rules — FP-Growth) kèm lọc trùng và kiểm định thống kê |
| **RQ2** | Những mẫu hành vi nào **phân biệt rõ** nhóm rời bỏ với nhóm ở lại, và mẫu nào đặc trưng cho **sự giữ chân**? | Contrast Patterns / Emerging Patterns và luật giữ chân (`Churn = No`) |
| **RQ3** | Dữ liệu hình thành những **phân khúc hành vi** nào và mức độ rủi ro của từng phân khúc ra sao? | Phân cụm K-Means trên không gian T-M-S và Subgroup Discovery (WRAcc) |
| **RQ4** | Việc đưa các luật hành vi khai phá được làm đặc trưng nhị phân có **cải thiện mô hình** dự đoán hay không? | Thí nghiệm đối chứng trên cùng Stratified 5-Fold CV và tập Test (khai phá luật thuần trong từng fold huấn luyện) |
| **RQ5** | Mô hình học máy nào đạt hiệu năng tốt nhất và những yếu tố nào chi phối mạnh nhất đến quyết định rời bỏ? | So sánh 5 họ mô hình (`Logistic Regression`, `Decision Tree`, `Random Forest`, `XGBoost`, `LightGBM`) kết hợp giải thích **TreeSHAP** |

### Khung đặc trưng hành vi T-M-S (thay thế RFM)

Do dữ liệu cắt ngang không có lịch sử giao dịch theo ngày nên không thể tính hai chỉ số *Recency* và *Frequency* của mô hình RFM truyền thống. Nghiên cứu chuyển đổi sang bộ đặc trưng ba chiều **T-M-S**:

| Trục | Biến nguồn | Ý nghĩa hành vi |
|---|---|---|
| **T**enure | `tenure` | Mức độ gắn bó tích lũy theo số tháng sử dụng |
| **M**onetary | `MonthlyCharges` | Giá trị doanh thu định kỳ hằng tháng |
| **S**ervices | `n_addon` (`0–6`) | Tổng số dịch vụ cộng thêm đang đăng ký — đo độ gắn kết với hệ sinh thái dịch vụ |

Phân tích thực nghiệm trên `7.032` khách hàng cho thấy trục **S** có quan hệ **phi tuyến, không đơn điệu** với tỷ lệ rời bỏ: nhóm dùng `0` dịch vụ cộng thêm (`2.213` khách hàng) có tỷ lệ rời bỏ `21,46%` (do phần lớn là khách không đăng ký Internet), nhóm dùng `1` dịch vụ cộng thêm (`966` khách hàng) tăng vọt lên **`45,76%`**, sau đó giảm dần theo mức độ tích hợp hệ sinh thái (`2` add-on: `35,82%`; `3` add-on: `27,39%`; `4` add-on: `22,35%`; `5` add-on: `12,48%`) và chỉ còn **`5,28%`** ở nhóm dùng đủ `6` dịch vụ cộng thêm (`284` khách hàng). Hiện tượng này khẳng định sự cần thiết của việc khai phá tổ hợp đa biến thay vì chỉ đánh giá từng thuộc tính riêng lẻ.

---

## 6. Phạm vi nghiên cứu

**Trong phạm vi**
- Kiểm tra chất lượng, làm sạch dữ liệu, phân tích khám phá đa biến (EDA) kèm kiểm định thống kê và thiết kế bộ đặc trưng T-M-S.
- Khai phá mẫu hành vi toàn diện: phân cụm K-Means, luật kết hợp FP-Growth (`Churn=Yes` và `Churn=No`), Contrast Patterns, Subgroup Discovery và kiểm tra độ nhạy.
- Huấn luyện, xử lý mất cân bằng lớp, tối ưu siêu tham số, hiệu chỉnh ngưỡng quyết định và đánh giá 5 họ mô hình phân loại cùng giải thích TreeSHAP.
- Liên kết phân khúc hành vi với danh sách khách hàng rủi ro cao (Top 20%) và xây dựng khuyến nghị giữ chân theo phân khúc.

**Ngoài phạm vi**
- Khai phá chuỗi tuần tự (*sequential pattern mining*) do dữ liệu không ghi nhận trình tự sự kiện theo thời gian.
- Mô hình hóa thời điểm rời bỏ chính xác theo thời gian thực (phân tích sống còn được đặt ở hướng phát triển tại Mục 10).
- Triển khai hạ tầng vận hành thực tế (*production deployment*) và thử nghiệm A/B trực tiếp trên người dùng.

---

## 7. Tiêu chí đánh giá thành công và kết quả đạt được

| Tầng đánh giá | Chỉ số đo lường | Mục tiêu chính thức | Kết quả thực nghiệm đạt được | Trạng thái |
|---|---|---|---|---|
| **Khai phá mẫu** | Số luật có ý nghĩa thống kê, đã lọc trùng, `≤ 4` điều kiện, giữ vững trên tập Holdout | `≥ 10` luật | **`331` luật rời bỏ** và **`10` luật giữ chân**, cô đọng thành **`6` phân khúc `S1–S6`** | Đạt |
| **Khai phá mẫu** | Độ ổn định trên tập Holdout (`confidence ≥ 0,50`, `≥ 30` khách khớp) | `≥ 80%` | **`74,5%`** (`331 / 444` luật rời bỏ giữ vững) — cả `113` luật rơi đều đủ `≥ 30` khách khớp nhưng vốn có confidence trên Train sát ngưỡng `0,50` (trung vị `0,524` so với `0,565`); nhóm luật mạnh đầu bảng đều giữ vững | Chưa đạt ngưỡng 80% |
| **Mô hình dự đoán** | **PR-AUC** trên tập Test (chỉ số chính cho lớp mất cân bằng) | Cao hơn Baseline Logistic Regression (`0,6166`) | **XGBoost (`class_weight`) đạt `0,6424`** (chọn theo CV PR-AUC `0,6748`; LightGBM đạt `0,6444`) | Đạt |
| **Mô hình dự đoán** | **Recall** lớp Churn tại ngưỡng cắt tối ưu OOF (`t* = 0,47`) | `≥ 0,75` | **`0,8164`** (`81,64%`) | Đạt |
| **Hiệu quả kinh doanh** | **Lift@20%** trên nhóm 20% khách hàng rủi ro cao nhất (`422` KH ở tập Test) | `≥ 2,0x` (bắt được `≥ 40%` tổng số rời bỏ) | **`2,49x`** — bắt được **`49,73%`** tổng số khách hàng rời bỏ | Đạt |

---

## 8. Quy tắc chống rò rỉ dữ liệu và đảm bảo tái lập

1. **Tách biệt nhãn mục tiêu:** Không xây dựng bất kỳ đặc trưng đầu vào nào từ cột `Churn`, kể cả hai chỉ báo mô tả `early_churn` và `late_churn` tại Mục 4.2.
2. **Học tham số thuần trên tập huấn luyện:** Toàn bộ phép biến đổi có học từ dữ liệu — bao gồm ngưỡng tam phân vị `MonthlyCharges`, `StandardScaler`, `OneHotEncoder`, kỹ thuật lấy mẫu `SMOTE` (đóng gói trong `ImbPipeline`), phân cụm K-Means, bước khai phá luật phục vụ thí nghiệm RQ4 trong từng fold CV và bước dò ngưỡng cắt xác suất tối ưu (*Out-of-Fold*) — đều chỉ được `fit` trên tập Train / fold Train rồi áp dụng lên tập kiểm định hoặc Test.
3. **Kiểm chứng độc lập ngoài mẫu:** Mọi luật kết hợp và nhóm con khai phá trên tập Train đều phải được kiểm chứng độc lập trên tập Holdout (`2.110` khách hàng) trước khi tổng hợp báo cáo.
4. **Tính tái lập xác định:** Cố định `random_state = 42` trên mọi phép chia dữ liệu, thuật toán phân cụm, quy trình khai phá và mô hình học máy.

---

## 9. Các quyết định phương pháp luận (`D1–D10`)

| Mã | Quyết định chính thức | Cơ sở phương pháp luận |
|---|---|---|
| **D1** | Sử dụng duy nhất bộ dữ liệu Telco Customer Churn (IBM Sample Dataset) | Đảm bảo tính nhất quán trên toàn bộ quy trình EDA, khai phá mẫu và dự đoán |
| **D2** | Nhãn mục tiêu là cột `Churn` (rời bỏ trong tháng cuối trước $T_0$) | Bám sát định nghĩa gốc của bộ dữ liệu |
| **D3** | Duy trì hai tầng dữ liệu: `clean_data.csv` giữ `7.043` dòng; mọi phân tích chuyên sâu, khai phá mẫu và mô hình lọc `tenure > 0` → `7.032` dòng | `11` khách hàng `tenure = 0` chưa có cửa sổ quan sát và không mang nhãn rời bỏ có ý nghĩa |
| **D4** | Chia Stratified 70/30 (`4.922` Train / `2.110` Test) và Stratified 5-Fold CV trên Train | Dữ liệu cắt ngang, không có trục thời gian để chia theo thời gian |
| **D5** | Sử dụng khung T-M-S (`tenure`, `MonthlyCharges`, `n_addon`) thay thế RFM | Không có dữ liệu giao dịch theo ngày để tính Recency và Frequency |
| **D6** | Cố định `random_state = 42` trong toàn bộ mã nguồn | Đảm bảo khả năng tái lập chính xác mọi kết quả thực nghiệm |
| **D7** | Ưu tiên **PR-AUC** làm chỉ số chính; kết hợp Recall (`≥ 0,75`), Precision, F1, ROC-AUC và Lift@20% (`≥ 2,0x`) | Phản ánh trung thực hiệu năng trên dữ liệu mất cân bằng lớp (`26,58%`) và mục tiêu vận hành |
| **D8** | Rời rạc hóa `tenure` theo mốc nghiệp vụ (`0–6, 7–12, 13–24, 25–48, 49–72`), `MonthlyCharges` theo tam phân vị học trên Train, `n_addon` theo nhóm `0, 1–2, 3+` | Chi tiết triển khai trình bày trong [Phương pháp Khai phá Mẫu Hành vi (`pattern_mining_approach.md`)](./pattern_mining_approach.md) Mục 3.1 |
| **D9** | Khai phá luật bằng FP-Growth (`min_support = 0,03`, `max_len = 4`, `min_confidence = 0,50`, `lift ≥ 1,50`), lọc trùng `minimum improvement` (`δ = 0,02`), kiểm định Fisher + Bonferroni và kiểm chứng Holdout (`≥ 30` khách khớp) | Cân bằng giữa độ tin cậy thống kê, độ phủ khách hàng và khả năng diễn giải |
| **D10** | Loại `customerID` khỏi toàn bộ phân tích; loại `TotalCharges` khỏi giao dịch khai phá mẫu | Tránh biến định danh và tránh sinh luật dư thừa do gần cộng tuyến với `tenure × MonthlyCharges` |

---

## 10. Ánh xạ sang dữ liệu giao dịch thực tế và hướng phát triển

Khi mở rộng khung phương pháp này sang dữ liệu có lịch sử giao dịch theo thời gian (ví dụ dịch vụ lưu trú, tài chính hoặc viễn thông có nhật ký sử dụng theo ngày), các cửa sổ thời gian sẽ được thiết kế tách bạch hoàn toàn:

```text
|<---- Cửa sổ quan sát (12 tháng) ---->|<-- Gap (1 tháng) -->|<---- Cửa sổ churn (6 tháng) ---->|
                                       T0
  Tính đặc trưng: R, F, M, xu hướng      Thời gian triển khai    Churn = không phát sinh giao dịch
  & chuỗi hành vi gần đây                chiến dịch giữ chân     trong toàn bộ cửa sổ
```

- **Bổ sung khoảng trễ (*Gap*):** Đảm bảo không có rò rỉ thông tin từ tương lai đồng thời tạo khoảng thời gian thực tế cho đội ngũ kinh doanh triển khai can thiệp trước khi khách hàng rời bỏ.
- **Điều chỉnh độ dài cửa sổ rời bỏ theo đặc thù ngành:** Với các ngành có tần suất mua thấp (như du lịch nghỉ dưỡng hoặc bảo hiểm), cửa sổ rời bỏ cần kéo dài `6–12` tháng thay vì `1` tháng như viễn thông.
- **Đánh giá trượt theo thời gian (*Rolling Snapshot*):** Xây dựng nhiều mốc $T_0$ liên tiếp theo tháng giúp tăng quy mô mẫu và cho phép chia Train/Test chặt chẽ theo trình tự thời gian.
- **Mở rộng sang phân tích sống còn (*Survival Analysis*):** Áp dụng đường cong Kaplan-Meier và mô hình Cox Proportional Hazards để xử lý trực tiếp tính kiểm duyệt phải (*right-censoring*) và ước lượng thời điểm có rủi ro rời bỏ cao nhất theo từng loại hợp đồng.
