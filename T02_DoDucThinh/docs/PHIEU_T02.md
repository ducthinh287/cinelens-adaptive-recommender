# Phiếu đề tài T02 – Học một cổng nhỏ để chọn giữa vector sản phẩm và prototype

Bản rút gọn từ bộ đề (trang 35–36), kèm cách thực hiện trên codebase này. Khi có khác biệt, bộ đề và hướng dẫn của GV là căn cứ.

| Mục | Nội dung |
|---|---|
| Mức | Trung bình |
| Sinh viên | Đỗ Đức Thịnh (SV1) |
| Trọng tâm | Cổng học được nhỏ |
| Seed | 3 seed nền BPR-MF (42, 0, 1) |
| Độ dài báo cáo | 8–10 trang (không tính phụ lục) |

## 1. Động cơ

Số tương tác và mức hỗ trợ của thể loại có thể cùng quyết định việc nên tin vector sản phẩm đến đâu. Cổng ít tham số giúp kiểm tra ý tưởng này mà không phải học lại cả mô hình.

## 2. Câu hỏi nghiên cứu

Cổng sigmoid chỉ dùng hai đặc trưng hỗ trợ có tốt hơn quy tắc số đếm và trọng số cố định không?

## 3. Dữ liệu và kiến thức cần bổ sung

ML100K. Cần học thêm: sigmoid, chuẩn hóa đặc trưng và requires_grad trong PyTorch.

## 4. Cách làm tối thiểu

(1) Bản 1 SV: huấn luyện BPR-MF nền rồi đóng băng; cổng = sigmoid của tổ hợp tuyến tính log(1 + số tương tác phim) và log(1 + số phim hỗ trợ nhãn) cộng hệ số chệch. (2) Chuẩn hóa đặc trưng theo thống kê train; học đúng 3 tham số cổng bằng BPR trên train, tối đa 30 epoch; vector CF và bộ nhớ prototype không nhận gradient. (3) So với trộn cố định và quy tắc theo số đếm (T01); cùng checkpoint, cặp âm và ngân sách validation; không thêm mạng ẩn.

## 5. Thí nghiệm và đối chứng

G1–G2; bản 1 SV: 3 seed, 1 cấu hình cổng; trộn cố định và quy tắc làm đối chứng. Báo cáo chất lượng, phân bố cổng và số tham số.

## 6. Phân công

1 SV đảm nhận toàn bộ (phiếu 2 SV: SV1 cài cổng, chuẩn hóa, kiểm tra gradient; SV2 chạy đối chứng, phân tích cổng theo nhóm).

**Phạm vi theo số sinh viên:** Đề tài 1 SV → theo phương án của bộ đề: dùng BPR-MF nền, 3 seed (bộ đề ghi 2 seed; lõi 1.4 dùng 42, 0, 1) và 1 cấu hình cổng; giữ trộn cố định và quy tắc làm đối chứng.

## 7. Ba mốc kiểm tra

| Mốc | Cần trình bày |
|---|---|
| Cuối tuần 3 | Split G1; BPR-MF nền 3 seed; prototype G2; ví dụ tay cổng sigmoid. |
| Cuối tuần 6 | Bảng validation cổng / trộn cố định / quy tắc; kiểm thử gradient và cổng hằng số. |
| Cuối tuần 10 | Bảng test và phân bố cổng cho 3 seed; báo cáo 8–10 trang. |

## 8. Tiêu chí hoàn thành

- [ ] Chỉ tham số cổng thay đổi sau bước tối ưu giai đoạn hai.
- [ ] Cổng hằng số tái hiện bộ trộn tương ứng.
- [ ] Có bảng kết quả và phân bố cổng trên cả 3 seed (bản 1 SV; phiếu 2 SV yêu cầu 3 seed).

## 9. Nguồn lực và rủi ro

GPU tùy chọn khoảng 4–9 giờ (ước lượng cho bản đầy đủ). Công cụ: PyTorch, numpy, pandas, matplotlib.

Cổng bão hòa gần 0 hoặc 1: kiểm tra chuẩn hóa và gradient; nếu vẫn xảy ra thì báo cáo như kết quả, không chỉnh bằng test.

## 10. Liên hệ với hướng nghiên cứu chung và điểm dừng

Tiếp cận một cơ chế của cổng kết hợp ở quy mô nhỏ; không đồng nhất với mô hình đầy đủ của hướng nghiên cứu.

Dừng khi trả lời đủ câu hỏi và đạt tiêu chí trên. Không bắt buộc xây ứng dụng web, thêm bộ dữ liệu hoặc thêm loss. Mở rộng chỉ sau khi nghiệm thu phần bắt buộc.

## 11. Mở rộng (chỉ làm khi xong phần bắt buộc)

- **Dùng LightGCN một lớp làm nền và 3 seed (phạm vi phiếu 2 SV)** – Chỉ làm sau khi nghiệm thu phần bắt buộc.
- **Thử tối đa 3 mức phạt L2 cho cổng** – Chọn trên validation; không chọn theo test.

## 12. Kế hoạch 10 tuần

Split G1, bộ đánh giá theo nhóm và mô hình nền đã có trong **lõi chung**. Ở tuần 1–2, việc "cài split/bộ đánh giá" được thay bằng: đọc hiểu mã lõi, chạy `python -m pytest -q`, tự tính tay ví dụ trang 9 và ví dụ riêng của đề tài rồi đối chiếu với mã. Phần riêng của đề tài vẫn do sinh viên cài.

| Tuần | Công việc | Sản phẩm |
|---|---|---|
| 1 | Đọc phiếu T02, mạng cổng, requires_grad; cài môi trường | Ghi chép đọc; repo khung |
| 2 | Split G1, bộ đánh giá, ví dụ tay cổng, đo thời gian | Split; kiểm thử; bảng đo |
| 3 | BPR-MF nền 3 seed; prototype G2 → Mốc 1 | Checkpoint; bộ nhớ prototype |
| 4 | Cài cổng; kiểm tra gradient | Mô-đun cổng; kiểm thử gradient |
| 5 | Học cổng bằng BPR; kiểm thử cổng hằng số | Cổng đã học |
| 6 | Đối chứng; bảng validation → Mốc 2 | Bảng validation |
| 7 | Khóa cấu hình; 3 seed cuối | Nhật ký cấu hình |
| 8 | Mở test; phân bố cổng | Bảng kết quả + biểu đồ |
| 9 | Kiểm tra tái lập; bản nháp 8–10 trang | Bản nháp báo cáo |
| 10 | Hoàn thiện báo cáo, slide; nộp → Mốc 3 | Gói nộp |

## 13. Tài liệu tham khảo (đã kiểm chứng đường dẫn ngày 09/10/2026)

- [BB12] R. A. Jacobs, M. I. Jordan, S. J. Nowlan, G. E. Hinton. Adaptive Mixtures of Local Experts. Neural Computation 3(1):79–87, 1991. doi:10.1162/neco.1991.3.1.79. – Ý tưởng mạng cổng (gating) học cách trộn các nguồn theo đầu vào. <https://doi.org/10.1162/neco.1991.3.1.79>
- [CC02] PyTorch Documentation: Autograd mechanics (requires_grad, loại tham số khỏi lan truyền ngược). – Đóng băng vector, chỉ học tham số cổng; kiểm tra gradient. <https://docs.pytorch.org/docs/stable/notes/autograd.html>
- [BB01] S. Rendle, C. Freudenthaler, Z. Gantner, L. Schmidt-Thieme. BPR: Bayesian Personalized Ranking from Implicit Feedback. UAI 2009 (arXiv:1205.2618). – Hàm mất mát BPR, lấy mẫu âm, mô hình BPR-MF. <https://arxiv.org/abs/1205.2618>
- [DL01] GroupLens Research. MovieLens 100K Dataset (trang mô tả và tải dữ liệu). – Dữ liệu mặc định của bộ đề: tương tác người dùng–phim và nhãn thể loại. <https://grouplens.org/datasets/movielens/100k/>
- [DL02] GroupLens Research. README của MovieLens 100K (mô tả u.data, u.item, u.genre và điều khoản sử dụng). – Định dạng tệp, trường thể loại, điều khoản; số liệu kiểm tra: 100.000 đánh giá, 943 người dùng, 1.682 phim. <https://files.grouplens.org/datasets/movielens/ml-100k-README.txt>
- [CC01] PyTorch Documentation: Reproducibility (cố định seed, thuật toán tất định). – Cố định seed cho random, numpy, torch; ghi điều kiện tái lập. <https://docs.pytorch.org/docs/stable/notes/randomness.html>
- [CC14] pip Documentation: pip freeze. – Khóa phiên bản thư viện (requirements/lock) khi nộp. <https://pip.pypa.io/en/stable/cli/pip_freeze/>
- [BB07] Z. Meng, R. McCreadie, C. Macdonald, I. Ounis. Exploring Data Splitting Strategies for the Evaluation of Recommendation Models. RecSys 2020, pp. 681–686. doi:10.1145/3383313.3418479. – Ảnh hưởng của cách chia dữ liệu tới kết luận đánh giá. <https://doi.org/10.1145/3383313.3418479>
- [CC13] Python Documentation: hashlib. – Mã băm cho tệp split và giao thức (kiểm tra tái lập). <https://docs.python.org/3/library/hashlib.html>
- [BB04] K. Järvelin, J. Kekäläinen. Cumulated Gain-Based Evaluation of IR Techniques. ACM TOIS 20(4):422–446, 2002. doi:10.1145/582415.582418. – Định nghĩa DCG/NDCG dùng trong giao thức đánh giá. <https://doi.org/10.1145/582415.582418>
- [BB05] W. Krichene, S. Rendle. On Sampled Metrics for Item Recommendation. KDD 2020, pp. 1748–1757. doi:10.1145/3394486.3403226. – Lý do xếp hạng toàn bộ danh mục thay vì lấy mẫu 99 phim âm. <https://doi.org/10.1145/3394486.3403226>
- [CC12] pytest Documentation. – Viết kiểm thử tự động (ví dụ tay, bất biến, chống rò rỉ). <https://docs.pytest.org/en/stable/>
- [CC15] Google Colab. – Môi trường GPU miễn phí khi máy cá nhân không đủ. <https://colab.research.google.com/>
- [CC16] Kaggle Notebooks Documentation. – Môi trường GPU thay thế Colab. <https://www.kaggle.com/docs/notebooks>
- [BB13] J. Snell, K. Swersky, R. Zemel. Prototypical Networks for Few-shot Learning. NeurIPS 2017. – Prototype là trung bình vector các thành viên của nhóm. <https://papers.nips.cc/paper_files/paper/2017/hash/cb8da6767461f2812ae4290eac7cbc42-Abstract.html>
- [BB10] R. Burke. Hybrid Recommender Systems: Survey and Experiments. User Modeling and User-Adapted Interaction 12(4):331–370, 2002. doi:10.1023/A:1021240730564. – Các kiểu kết hợp nhiều nguồn (weighted, switching) làm nền cho bộ trộn cố định. <https://doi.org/10.1023/A:1021240730564>
- [BB11] Y. Koren. Factorization Meets the Neighborhood: A Multifaceted Collaborative Filtering Model. KDD 2008, pp. 426–434. doi:10.1145/1401890.1401944. – Ý tưởng co (shrinkage) theo số hỗ trợ, gần với trọng số n/(n + τ). <https://doi.org/10.1145/1401890.1401944>
- [CC11] Matplotlib Documentation. – Vẽ biểu đồ kết quả bằng mã (không vẽ tay). <https://matplotlib.org/stable/index.html>
