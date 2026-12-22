# T02 – Học một cổng nhỏ để chọn giữa vector sản phẩm và prototype

- **Mức:** Trung bình · **Số sinh viên:** 1 · **Sinh viên:** Đỗ Đức Thịnh (10123307, SV1)
- **Nhóm câu hỏi D:** Khi nào nên tin vào thông tin riêng hoặc thông tin của nhóm?
- **Câu hỏi nghiên cứu:** Cổng sigmoid chỉ dùng hai đặc trưng hỗ trợ có tốt hơn quy tắc số đếm và trọng số cố định không?
- **Phiếu đề tài trong bộ đề:** trang 35–36. Bản rút gọn kèm kế hoạch tuần: [docs/PHIEU_T02.md](docs/PHIEU_T02.md)
- **Hướng dẫn chung về codebase:** [docs/HUONG_DAN_CHUNG.md](docs/HUONG_DAN_CHUNG.md)

## Chạy theo thứ tự

```bash
python -m pip install -r requirements.txt     # Python >= 3.10
python -m tools.data.prepare
python -m pytest -q                              # test lõi phải ĐẠT; test hợp đồng hiện CHƯA LÀM
python main.py --model BPRMF --seeds 42 0 1 --tag base
python -m tools.experiments.run_T02
python -m tools.progress.check                   # tự kiểm tra tiến độ (chạy hằng tuần)
```

Thiết bị tự chọn (`--device auto`, mặc định): có GPU thì dùng GPU, không có thì CPU; ép CPU bằng `--device cpu`. Colab/Kaggle chỉ cần khi máy quá chậm (xem docs/HUONG_DAN_CHUNG.md).

**Chạy trên MovieLens : đặt biến môi trường `P3_DATASET=ml-1m` rồi chạy đúng các lệnh trên (PowerShell: `$env:P3_DATASET = "ml-1m"`; bash: `export P3_DATASET=ml-1m`). Dữ liệu vào `dataset/ml-1m/`, split vào `dataset_verify/m1M** (lõi 1.2)l-1m*/`, run nền vào `log/<mô hình>/ml-1m*/`, bảng kết quả vào `results/ml-1m/` (không ghi đè kết quả ML-100K trong `results/`). Bỏ biến này để quay lại ML-100K.

## Việc sinh viên phải cài

Các hàm/lớp dưới đây đang `raise NotImplementedError`. Cài xong, chạy `python -m tools.progress.check`: test hợp đồng tương ứng chuyển từ CHƯA LÀM sang ĐẠT (hoặc SAI nếu chưa đúng).

| Tệp | Hàm / lớp | Phụ trách |
|---|---|---|
| `models/T02_gate.py` | `gate_features` | SV1 |
| `models/T02_gate.py` | `standardize` | SV1 |
| `models/T02_gate.py` | `SigmoidGate` | SV1 |
| `models/T02_gate.py` | `count_rule` | SV1 |
| `models/T02_gate.py` | `train_gate` | SV1 |

Ngoài phần mã: chạy đủ seed, khóa cấu hình trước khi mở test, phân tích kết quả, vẽ hình, viết báo cáo và slide (để trong `report/`).

## Tiêu chí hoàn thành (mục 8 của phiếu) ↔ test hợp đồng

- [ ] Chỉ tham số cổng thay đổi sau bước tối ưu giai đoạn hai.
- [ ] Cổng hằng số tái hiện bộ trộn tương ứng.
- [ ] Có bảng kết quả và phân bố cổng trên cả 3 seed (bản 1 SV; phiếu 2 SV yêu cầu 3 seed).

Kiểm tra tự động trong `tests/test_contract_T02.py`:

- `test_tc1_only_gate_parameters_change` – TC1: cổng có đúng 3 tham số; sau khi học, vector user/phim/prototype không đổi
- `test_tc2_constant_gate_reproduces_fixed_mix` – TC2: cổng khởi tạo a = b = 0, c = logit(0,3) cho g = 0,3 với mọi phim
- `test_tc2b_features_and_count_rule` – TC2b: đặc trưng log(1 + n), log(1 + hỗ trợ trung bình); chuẩn hóa theo phim train; quy tắc n/(n+τ)
- `test_tc3_results_and_gate_distribution_two_seeds` – TC3: bảng test và phân bố cổng theo nhóm có đủ 2 seed

## Kết quả cần có trong `results/`

- `T02_validation.csv`
- `T02_test.csv`
- `T02_gate_distribution.csv`
- `T02_params.csv`


## Quy tắc

1. **Không sửa các tệp lõi** (danh sách trong `core_manifest.json`). Test `test_core_files_unchanged` báo SAI nếu lõi bị sửa. Gặp lỗi hoặc thiếu chức năng ở lõi: báo GV, GV sửa bản gốc và phát hành bản mới.
2. Chỉ cài vào tệp của đề tài (`models/T02_*.py`, `tools/experiments/run_T02.py`, `configure/T02.txt`, `report/`). Được thêm tệp mới (script vẽ hình, notebook phân tích).
3. Chọn cấu hình bằng validation; mở test **một lần** sau khi khóa cấu hình. Ghi nhật ký mọi thay đổi cấu hình (nếu sửa `configure/T02.txt`, ghi lý do).
4. Không phân phối lại dữ liệu MovieLens (thư mục `dataset*/`, `preprocessed/`, `metadata/ml-*/` đã được bỏ qua trong `.gitignore`).
5. Mọi bảng trong báo cáo sinh từ CSV trong `results/`, không nhập tay.
