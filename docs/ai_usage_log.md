# Nhật ký sử dụng AI (`ai_usage_log.md`)

> Tuân thủ quy tắc **R8** trong [plan.md](./plan.md): ghi lại mọi lần sử dụng công cụ AI cho các phần việc quan trọng để đảm bảo minh bạch và liêm chính học thuật.

| Ngày | Người | Công cụ | Việc nhờ AI | Đã kiểm tra / chỉnh sửa gì |
|---|---|---|---|---|
| 2026-11-26 | bqhwng | Antigravity | Kiểm tra cấu trúc nhánh, chuẩn hóa tài liệu gốc (`PROJECT_STRUCTURE.md`, `ai_usage_log.md`, `requirements.txt`) và đổi tên `report/` → `reports/` | Kiểm tra lại cây thư mục, diff và log commit trên `develop` |
| 2026-11-26 | Hưng | Antigravity | Chốt quy ước, phân công 4 thành viên và đồng bộ đường dẫn thư mục `docs/` trong `plan.md`, `PROJECT_STRUCTURE.md`, `pattern_mining_approach.md` | Kiểm tra diff các file trong `docs/` và đối chiếu cấu trúc thư mục thực tế trên `develop` |
| 2026-12-19 | Hiếu | Antigravity | Hoàn thiện HE1 (`01_data_cleaning.ipynb`: ghi chú D3, chạy lưu output 16/16 cell) và HE2 (`04_tms_cluster.ipynb`: phân cụm K-Means T-M-S fit trên Train 4.922, kiểm định Chi-square Train/Test, đối chiếu `S1–S6`, xuất `tms_clusters_profile.csv` và 4 biểu đồ `tms_*.png`) | Chạy lại toàn bộ notebook bằng `nbconvert --execute` không lỗi/cảnh báo, kiểm tra chéo số liệu với `tms_clusters_profile.csv`, rà soát chống rò rỉ dữ liệu và duyệt trực quan cả 4 biểu đồ |
| 2026-12-16 | Kiên | Claude | Viết src/mining.py, notebook 05_pattern_mining; cập nhật mục 6 pattern_mining_approach.md | Chạy lại notebook bằng Restart & Run All, đối chiếu phễu 907 → 444 → 331 luật, tự viết phần nhận xét |