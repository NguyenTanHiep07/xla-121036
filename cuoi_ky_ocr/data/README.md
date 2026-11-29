# Nguồn gốc dữ liệu (Mục 4 của hướng dẫn 121036)

## 1. Nguồn

- **Bộ dữ liệu công khai OSR** (Optical Shadow Removal), phần *Control*: ảnh chụp thật bằng máy ảnh cố định, mỗi cảnh có một ảnh có bóng (vật cản thật: tay, đồ vật) và một ảnh **không bóng** cùng góc máy, kèm mặt nạ vùng bóng vẽ tay.
  - Trích dẫn: B. Wang and C. L. P. Chen, "Local Water-Filling Algorithm for Shadow Detection and Removal of Document Images," *Sensors*, vol. 20, no. 23, Art. no. 6929, 2020, doi: 10.3390/s20236929.
  - Nơi tải: https://github.com/BingshuCV/DocumentShadowRemoval (giấy phép của repo: AGPL-3.0). Repo này **không** chép lại ảnh; `scripts/download_osr.py` tải từ nguồn gốc và kiểm tra đường dẫn trong tệp zip.
- Phần *Natural* của OSR (không có ảnh không bóng) không được dùng.

## 2. Quy mô và tách tập

| | Mã cảnh | Ảnh | Dòng | Dòng bị biên bóng cắt |
|---|---|---|---|---|
| dev (chọn tham số E2, hiệu chuẩn nhiễu) | 5 | 59 | 345 | 206 |
| eval (E1, E3, E4) | 9 | 110 | 656 | 366 |

- 237 cặp ảnh thuộc 23 mã cảnh được xử lý. Có 14 mã cảnh cho ra dòng đạt tiêu chuẩn nhãn ở Mục 5 (9 mã còn lại không cho dòng vượt đủ các bộ lọc kích thước, độ tin cậy, đồng thuận và phân tầng).
- **Tách theo mã cảnh OSR (doc_id)**. Mỗi mã chỉ xuất hiện trong một tập. Để chia tập, xếp mã cảnh theo số dòng bị biên cắt, mỗi nhóm 3 tài liệu liền nhau bốc ngẫu nhiên 1 vào dev (seed 121036). Dev: 006, 008, 015, 019, 024.
- Tệp mô tả: `data/osr_lines_manifest.csv` (mỗi hàng một dòng chữ: hộp, nhãn, tầng, C, độ rộng viền chuyển, góc biên...). Hướng xoay từng tài liệu: `data/osr_orientation.json`.

Mã doc_id là tiền tố tên ảnh OSR. Các mã có thể chụp lại cùng một trang in. Trong 656 dòng eval, 16 dòng của mã 013 có nội dung nhãn trùng nguyên văn với mã 008 bên dev, trong đó có 7 dòng biên. Hai mã eval 011 và 014 cũng có 12 chuỗi nhãn chung. E3 bổ sung phép đo bỏ toàn bộ mã eval có nhãn trùng với dev. Khoảng tin cậy theo mã cảnh có thể hẹp nếu nhiều cảnh dùng chung trang.

## 3. Cách thách thức C xuất hiện và cách đo

**C = biên bóng đổ cắt ngang dòng chữ**: một phần dòng nằm trong vùng sáng, phần còn lại trong bóng, với vùng chuyển (penumbra) mềm do vật cản ở gần giấy.

Vì máy ảnh cố định, tại mỗi điểm giấy: `S(x) = G(x) · a(x)` (S: ảnh có bóng, G: ảnh không bóng, a: hệ số suy giảm chiếu sáng). Nhóm đo trực tiếp `a(x) = S/G` trên các điểm giấy (nội suy qua nét mực bằng tích chập chuẩn hóa), chuẩn hóa theo vùng sáng, rồi tính cho từng dòng:

| Đại lượng | Định nghĩa | Ý nghĩa |
|---|---|---|
| `C` | `1 − P5(a) / P95(a)` trên điểm giấy trong hộp dòng | độ đậm của bóng trong dòng |
| `shadow_frac` | tỉ lệ điểm giấy có `a < 0.8` | biên có cắt ngang dòng không |
| `penumbra_px` | `(P95 − P5) / P99,5(‖∇a‖)` | độ rộng viền chuyển nếu coi là dốc tuyến tính |
| `angle_deg` | góc giữa pháp tuyến biên và trục ảnh gần nhất (0–45°) | hình học biên, dùng cho dự đoán θ* |

Ngoài ra còn có **nền tham chiếu ước lượng** `B_true = a_hat · B_G` (a_hat là tỉ số trước chuẩn hóa vùng sáng, B_G là nền giấy của ảnh không bóng). Đại lượng này cho phép đo trực tiếp sai số ước lượng nền `B_hat` của mỗi phương pháp, tức đại lượng cơ chế mà thách thức C phá hỏng.

Trên các dòng bị biên cắt (eval): C trung vị 0,48 (0,16–0,70); viền chuyển trung vị 14 px (5–39 px); góc biên nằm trong khoảng 0–45° (trung vị 20°).

## 4. Phân tầng (ngưỡng cố định trước khi chạy thí nghiệm)

| Tầng | Điều kiện | dev | eval |
|---|---|---|---|
| `lit` | không có bóng trong dòng (`shadow_frac < 0.02`, `P5(a) > 0.85`) | 109 | 232 |
| `inside` | dòng nằm trọn trong bóng, **không có biên** (`shadow_frac > 0.97`, `P95(a) < 0.85`) | 30 | 58 |
| `T1_nhe` | biên cắt ngang, 0,15 ≤ C < 0,35 | 33 | 85 |
| `T2_vua` | biên cắt ngang, 0,35 ≤ C < 0,50 | 43 | 119 |
| `T3_nang` | biên cắt ngang, C ≥ 0,50 | 130 | 162 |

Điều kiện chung để vào T1–T3 là 0,03 ≤ shadow_frac ≤ 0,97. Các tỉ lệ nằm giữa nhóm đối chứng và nhóm biên được bỏ qua.

Tầng `inside` là đối chứng quan trọng. Nếu baseline đọc tốt dòng nằm trọn trong bóng mà đọc kém dòng bị biên cắt, thì kết quả ủng hộ giả thuyết biên góp phần gây lỗi. Nội dung, độ dài dòng và hình học trang vẫn có thể gây nhiễu. Mỗi ảnh giữ tối đa 3 dòng `lit` và 3 dòng `inside` (chọn ngẫu nhiên), còn dòng bị biên cắt thì giữ hết.

Bộ OSR không có bóng đậm hơn C ≈ 0,75. Vì vậy E4 làm đậm bóng **có kiểm soát** trên chính ảnh thật (`a → a^γ`, giữ nguyên hình dạng bóng thật, có bù nhiễu cảm biến hiệu chuẩn trên dev).

## 5. Nhãn tham chiếu

- **Cách gán**: nhãn của một dòng là cách Tesseract 5 đọc dòng đó trên **ảnh không bóng**. Một dòng chỉ được giữ khi:
  - có ít nhất 10 ký tự;
  - độ tin trung bình ≥ 85 và từ thấp nhất ≥ 60;
  - **hai chế độ của cùng bộ OCR cho kết quả khớp nhau**: đọc cả trang (`--psm 3`) và đọc riêng dòng (`--psm 7`, cùng tiền xử lý với mọi phương pháp).
- **Ý nghĩa thước đo**: vì nhãn được đọc từ chính các điểm ảnh đó khi không có bóng, CER đo mức khác biệt so với nhãn OCR trên ảnh tham chiếu. Sai nhãn và biến động giữa hai lần chụp vẫn có thể ảnh hưởng. E1 bổ sung đối chứng theo nội dung và theo tầng.
- **Kiểm tra bằng mắt**: 40 dòng chọn ngẫu nhiên được đối chiếu với ảnh, cả 40 đều đúng (cận trên 95% của tỉ lệ nhãn sai ≈ 7%). Lượt kiểm tra này do trợ lý AI thực hiện. **Nhóm cần tự kiểm lại** một mẫu (ví dụ 100 dòng) và ghi người kiểm vào báo cáo.
- **Giới hạn**: tập dòng nghiêng về chữ in rõ, cỡ vừa (dòng cao ~25–40 px), tiếng Anh. Cùng một tài liệu được chụp nhiều lần nên các dòng không độc lập, vì vậy mọi khoảng tin cậy đều bootstrap **theo mã cảnh OSR**.

## 6. Mở rộng: tự chụp phiếu giao nhận tiếng Việt

Có thể tự thu thập dữ liệu cùng giao thức với OSR: cố định điện thoại trên giá, chụp **một ảnh không có vật cản rồi một ảnh có vật cản** (tay, hộp, thước) mà không chạm vào máy. Cặp ảnh này cho phép đo `a(x)`, C và nền thật bằng đúng code hiện có. Nên đặt các ảnh này trong `data/private/` cho tới khi được phép công bố.

## 7. Hiệu chuẩn dùng cho E4

Trên dev, mã lấy MAD của phần dư giữa ảnh và ảnh làm trơn Gaussian (σ = 1 px), nhân 1,4826 rồi chia cho chuẩn L2 của nhân phần dư δ − G. Với nhiễu trắng độc lập, phương sai sau lọc bằng phương sai đầu vào nhân tổng bình phương của nhân lọc. Hệ số bù độ lệch chuẩn là 1,1461. Đây là ước lượng thực nghiệm trên JPEG, có thể lẫn kết cấu giấy, tương quan do nén và sai số lượng tử.

Mô hình Var = A·L + B dùng bình phương tối thiểu với A, B ≥ 0 trên 115 vùng của 59 ảnh dev. E4 dùng hệ số trong `outputs/calibration_dev.yaml`. Khi nhân sáng bằng f, mã chỉ bù phần phương sai còn thiếu bằng max(A·fL + B − f²(A·L + B), 0). Ở nơi f > 1, nhiễu có sẵn bị khuếch đại và không thể loại bằng phép cộng nhiễu này.

Dự đoán trước eval ở `configs/du_doan_diem_gay.md` dùng hiệu chuẩn cũ A = 0,0182, B = 0. Khi a_sáng ≈ 1, đổi hai nghiệm CNR sang C ≈ 1 − a cho khoảng hẹp xấp xỉ [0,9880; 0,9934]. Khoảng ghi trước để kiểm định vẫn là [0,985; 0,995]. Hiệu chuẩn đã sửa cho A = 0,0107, B = 0. Mốc C trong E4 là trung bình trên các dòng, còn CNR là đại lượng tại một vị trí.
