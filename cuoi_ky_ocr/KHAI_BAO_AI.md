# Khai báo sử dụng AI

Nhóm cần rà lại, sửa cho đúng thực tế và giữ tệp này trong bài nộp.

## Phần do trợ lý AI (Claude, Anthropic) thực hiện

| Hạng mục | Nội dung |
|---|---|
| Rà soát đề tài | Chỉ ra: phiên bản cũ đánh giá trên ảnh tự sinh, phương pháp MORPH đơn giản hòa với P, dự đoán điểm gãy không kiểm cơ chế riêng của P. |
| Dữ liệu | Tìm bộ OSR, viết `scripts/download_osr.py`, `scripts/build_line_manifest.py` (tách dòng, lọc nhãn, đo C / viền chuyển / góc biên, chia dev–eval). Kiểm tra bằng mắt 40 nhãn. |
| Code | Viết lại `src/shadow_ocr/` (gộp bản "member" và "reference" cũ của P thành một bản duy nhất), `experiments/` (E1–E4) và `tests/`. |
| Lý thuyết | Suy dẫn góc tới hạn θ* = arctan(4(1 − q)) của nửa cửa sổ, mô hình sai lệch nền theo độ rộng viền chuyển, dự đoán điểm gãy theo CNR. |

## Lượt rà soát với Codex (OpenAI) và Antigravity (Gemini), 29–30/11/2026

Codex đối chiếu đề cuối kỳ, bài giảng và nguồn gốc OSR, sửa mã thí nghiệm (khớp nhiễu cảm biến bằng bình phương tối thiểu không âm `nnls`, bổ sung chữ ký dữ liệu/môi trường cho cache eval), kiểm tra nhãn trùng giữa các mã cảnh, chạy lại các phép đo và bổ sung mục giải thích công thức `Cách tính` trên demo web. Antigravity tiếp nối rà soát sâu toàn bộ công thức toán học, các toán tử ảnh, hàm đo vật lý, bộ giải mã ảnh đầu vào và các kịch bản CLI, gia cố các ca biên số học/hình học mà giữ nguyên kết quả thực nghiệm trên OSR, hoàn tất chạy lại E4/eval/E1/E3 khi không tranh chấp CPU, bổ sung tự xoay hướng và khử nghiêng trang (`auto_upright`, `deskew_page`), nhận dạng tiếng Việt chuẩn `tessdata_best` kèm phân tích bố cục đa cột và lọc nhiễu ngoài vùng chữ (`auto_ocr.py`), đồng thời mở rộng bộ kiểm thử tự động trong `tests/` (`test_operators.py`, `test_physics_io.py`, `test_demo.py` — 166 ca kiểm thử). Dự đoán và cấu hình đã lưu trước lượt rà soát được giữ nguyên để đối chiếu. Phân tích loại cảnh có nội dung trùng là kiểm tra bổ sung sau khi quan sát dữ liệu. Danh tính người kiểm nhãn và phân công thực tế cần do nhóm xác nhận.

## Phần nhóm phải tự làm và tự chịu trách nhiệm

- Hiểu và giải thích được **từng bước** của `src/shadow_ocr/proposed.py` và `physics.py` khi vấn đáp.
- Tự kiểm lại một mẫu nhãn ([Mục 5 của giao thức dữ liệu](data/README.md)).
- (Nếu có) tự chụp cặp ảnh phiếu giao nhận theo Mục 6 của giao thức dữ liệu.

## Ý tưởng kế thừa từ tài liệu (phải trích dẫn trong báo cáo)

- Hình học cửa sổ đặt pixel ở cạnh: H. Yin, Y. Gong, G. Qiu, "Side Window Filtering," CVPR 2019. P đổi quy tắc chọn cửa sổ: dùng min của phân vị cao thay vì cửa sổ gần pixel tâm nhất theo l2.
- Ngưỡng Otsu (1979), Sauvola (2000), Retinex đa tỉ lệ (Jobson et al. 1997), CLAHE (Zuiderveld 1994), Tesseract (Smith 2007).
