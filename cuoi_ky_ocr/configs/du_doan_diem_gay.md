# Dự đoán điểm gãy (viết ngày 2026-11-29 12:36, TRƯỚC khi chạy bất kỳ phương pháp nào trên tập eval)

Các dự đoán chỉ dựa trên lý thuyết, tham số đã khóa từ dev (`outputs/e2_params/locked_config.yaml`: q = 90%, w_large = 39, w_small = 25) và hiệu chuẩn nhiễu trên dev (`outputs/calibration_dev.yaml`). Bản đọc được bằng máy: `configs/predictions.yaml`.

## D1. Góc biên bóng

Nửa cửa sổ cao 2r+1, rộng r+1 quay vào phía tối. Nếu pháp tuyến biên lệch góc θ so với trục, phần giấy sáng lọt vào nửa cửa sổ là một tam giác diện tích r²·tanθ/2 trên tổng 2r², tức tỉ lệ **tanθ / 4**. Phân vị q bị kéo lên mức sáng khi tỉ lệ này vượt 1 − q/100, nên:

**θ\* = arctan(4(1 − q/100)) = 21,8°** (q = 90%).

Dự đoán: sai lệch nền phía tối của P gần 0 khi θ < 21,8° và tăng rõ ở nhóm góc lớn hơn; lợi thế của P so với P_CENTERED thu hẹp ở góc lớn. (Đã kiểm trên biên lý tưởng trong `tests/test_operators.py`: giữ được ở 5° và 15°, mất ở 30° và 40°.)

## D2. Độ rộng viền chuyển W

Trên một dốc chiếu sáng tuyến tính rộng W, cửa sổ đối xứng bán kính R gom các giá trị trong [L − sR, L + sR] với s = ΔL/W. Phân vị 90% vì vậy lệch khoảng +0,8·R·ΔL/W, giảm theo 1/W. Còn nửa cửa sổ quay về phía tối chỉ gom các giá trị ≤ L, nên lệch ≈ −0,1·R·ΔL/W, gần 0.

Dự đoán: khi làm rộng viền chuyển, sai lệch nền phía tối của B3 giảm dần; của P giữ trong khoảng ±3%; chênh CER giữa B3 và P co lại.

## D3. Độ đậm C (áp dụng cho MỌI phương pháp chia nền)

Phép chia không đổi tỉ số tương phản trên nhiễu (CNR). Trong bóng có hệ số suy giảm a: tương phản mực/giấy = 149a; phương sai nhiễu = 0,0182·205a (mô hình photon khớp trên dev) + 1/12 (lượng tử 8-bit).

CNR(a) = 149a / √(3,73a + 0,083). Đặt CNR bằng ngưỡng phát hiện Rose (3–5) được a ∈ [0,0066; 0,012], tức:

**C\* ∈ [0,985; 0,995]**, tiêu chí gãy: CER gộp > 10%.

Giới hạn: mô phỏng không nén lại JPEG, nên trên ảnh thật nén JPEG điểm gãy có thể đến sớm hơn.
