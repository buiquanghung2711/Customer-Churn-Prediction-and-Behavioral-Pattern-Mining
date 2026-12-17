# Customer Churn Prediction and Behavioral Pattern Mining

Phân tích hành vi của khách hàng, dự đoán nguy cơ rời bỏ dịch vụ và sử dụng kết quả để đề xuất chiến lược giữ chân khách hàng trên bộ dữ liệu Telco Customer Churn.

---

## 1. Phân tích dữ liệu khám phá (EDA)

### Mục tiêu
- Thống kê và tìm hiểu tổng quan dữ liệu.
- Kiểm tra tỷ lệ khách hàng rời bỏ dịch vụ (Churn).
- Phân tích mối liên hệ giữa các đặc điểm nhân khẩu học và Churn.

### Nội dung thực hiện
- Thống kê mô tả dữ liệu trên tập làm sạch (`7.043` khách hàng, `21` cột).
- Phân tích tỷ lệ khách hàng Churn và không Churn.
- Phân tích Churn theo 4 đặc điểm nhân khẩu học (`gender`, `SeniorCitizen`, `Partner`, `Dependents`) và tổ hợp đa chiều.
- Đánh giá ý nghĩa thống kê bằng kiểm định Chi-square, Cramér's V, hiệu chỉnh đa kiểm định (Benjamini–Hochberg, Holm–Bonferroni) và các chỉ số rủi ro (Risk Difference, Relative Risk, Odds Ratio).

### Kết quả
- Các biểu đồ được lưu trong thư mục `reports/figures/`:
  - `numerical_distributions.png`
  - `churn_distribution.png`
  - `churn_by_gender.png`
  - `churn_by_seniorcitizen.png`
  - `churn_by_partner.png`
  - `churn_by_dependents.png`
  - `churn_contribution_demographics.png`
  - `churn_by_demographic_groups.png`
  - `churn_heatmap_senior_partner.png`
- Các bảng tổng hợp được lưu trong thư mục `reports/tables/`:
  - `eda_demographics_summary.csv`
  - `eda_demographics_stats.csv`
  - `eda_demographics_risk.csv`
  - `eda_demographics_groups.csv`

### Notebook
- `notebooks/02_eda_demographics_churn.ipynb` (kèm phần tổng kết và nhận xét ở cuối notebook).

## 2. EDA – Services, Contract, Billing & Numerical Analysis

### Scope
- Core services: `PhoneService`, `MultipleLines`, `InternetService`.
- Add-on services: `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`.
- Contract and billing: `Contract`, `PaperlessBilling`, `PaymentMethod`.
- Numerical variables: `tenure`, `MonthlyCharges`, `TotalCharges`, including tenure-group churn analysis.

### Key findings
- Month-to-month customers have a churn rate of 42.71%, compared with 11.28% for one-year contracts and 2.85% for two-year contracts.
- Fiber-optic customers have a churn rate of 41.89%, compared with 19.00% for DSL and 7.43% for customers without internet service.
- Customers without OnlineSecurity and TechSupport show churn rates of 41.78% and 41.65%, respectively.
- Electronic-check users have a churn rate of 45.29%.
- Churn rate decreases from 53.33% for customers with 0–6 months of tenure to 9.51% for customers with 49–72 months.

These are descriptive associations, not causal effects. They should be interpreted alongside customer tenure, contract type, and monthly charges.

### Outputs
- Notebook: `notebooks/03_eda_services_contract.ipynb`
- Reusable plotting functions: `src/viz.py`
- Tables: `reports/tables/eda_core_services_stats.csv`, `eda_addon_services_stats.csv`, `eda_addon_services_comparison.csv`, `eda_contract_stats.csv`, `eda_billing_payment_stats.csv`, `eda_numerical_summary.csv`, `eda_tenure_group_stats.csv`
- Figures: `reports/figures/`
