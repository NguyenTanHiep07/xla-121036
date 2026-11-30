# Đọc dòng chữ in khi biên bóng đổ cắt ngang dòng

Bài cuối kỳ Xử lý ảnh và Thị giác máy tính (121036). Pipeline nhận một trang xám có bóng, ước lượng nền giấy, chuẩn hóa cường độ rồi dùng Tesseract để đọc chữ tiếng Anh. Ảnh sạch, mặt nạ và hộp dòng dùng cho đánh giá trên OSR.

[Giao thức dữ liệu](data/README.md) · [Dự đoán ghi trước](configs/du_doan_diem_gay.md) · [Khai báo AI](KHAI_BAO_AI.md)

## Chạy trên máy hiện tại

Trong terminal ở thư mục gốc xla-121036, chạy:

```bash
cd cuoi_ky_ocr
.venv/bin/python scripts/demo.py 011_011
.venv/bin/python -m streamlit run demo/app.py
```

Demo terminal in nhãn, chuỗi OCR và số lỗi từng phương pháp rồi lưu ảnh so sánh vào `outputs/demo/`. Trên giao diện web, chọn ảnh mẫu OSR hoặc chọn **Tải ảnh lên** (hỗ trợ JPEG/PNG/WebP; trên điện thoại, hộp chọn tệp của trình duyệt cho phép chụp ảnh bằng camera). Demo tự khử bóng bằng P, tự xoay thẳng dòng chữ bị nghiêng, hiển thị ảnh gốc cạnh ảnh đã xử lý và văn bản có thể sao chép. Ảnh OSR hiển thị các dòng bị biên bóng cắt cùng tỉ lệ lỗi ký tự (CER) và mục **Cách tính** bên dưới. Với ảnh tải lên, demo dùng mô hình tiếng Việt chuẩn `tessdata_best` (đọc đầy đủ dấu tiếng Việt lẫn từ tiếng Anh xen kẽ như tiêu đề, tên riêng) và tự chuyển sang mô hình tiếng Anh khi cả trang thuần tiếng Anh, đồng thời lọc bỏ nhiễu ngoài vùng chữ.

## Cài trên máy mới

Cần Python 3.11 trở lên và Tesseract 5 có dữ liệu ngôn ngữ `eng` (cài thêm `vie` để đọc tiếng Việt trên demo web). Trên macOS cài bằng `brew install tesseract tesseract-lang`. Trên Ubuntu dùng `sudo apt install tesseract-ocr tesseract-ocr-eng tesseract-ocr-vie`. Nếu Tesseract nằm ngoài PATH, đặt `TESSERACT_CMD` thành đường dẫn tệp thực thi. Chạy các lệnh sau từ thư mục chứa README này.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,demo]"
python scripts/download_osr.py
python scripts/demo.py 011_011
python -m pytest
```

Manifest và hướng xoay đã đi kèm. Để dựng lại nhãn từ ảnh gốc, chạy `python scripts/build_line_manifest.py`. Phiên bản Tesseract và tệp eng.traineddata có thể ảnh hưởng nhãn. Các số liệu trong outputs dùng manifest đi kèm và Tesseract 5.5.4.

## Tái tạo thí nghiệm

```bash
python experiments/run_all.py             # E2, hiệu chuẩn, eval, E1, E3, E4
python experiments/run_all.py --skip-e2   # dùng cấu hình dev đã khóa
```

Hai lệnh là hai lựa chọn. Mỗi phương pháp dùng một cấu hình chung cho mọi tầng eval. Mặc định tối đa bốn tiến trình cho bước chạy các phương pháp. Có thể đặt `OCR_WORKERS=2` trước lệnh trên máy ít RAM. Để tạo lại riêng bảng/hình, chạy script E1, E3 hoặc E4 trong `experiments/`. E1 và E3 dùng chung bản ghi eval. E4 dùng lại ảnh gốc ở mức đối chứng rồi chạy lại OCR trên ảnh biến đổi. Bảng thời gian chỉ tính tiền xử lý, đơn vị ms/trang, phụ thuộc máy và tải đồng thời.

| Phép đo | Tập và kết quả |
|---|---|
| [E1 · Chứng cứ thách thức](outputs/e1_challenge/README.md) | 656 dòng eval. Các bảng theo tầng, so sánh cùng nội dung và [bốn ảnh lỗi](outputs/e1_challenge/e1_ca_that_bai.png). |
| [E2 · Khảo sát tham số](outputs/e2_params/README.md) | 25 cấu hình đơn tham số trên dev. Có [ảnh từng bước](outputs/e2_params/e2_anh_trung_gian_P.png), [ảnh theo tham số P](outputs/e2_params/e2_anh_theo_gia_tri.png) và [ảnh của đối chứng](outputs/e2_params/e2_anh_tham_so_doi_chung.png). |
| [E3 · Loại bỏ thành phần](outputs/e3_ablation/README.md) | So cặp trên 366 dòng biên, bootstrap theo mã cảnh và phân tích bổ sung khi bỏ cảnh có nhãn trùng với dev. |
| [E4 · Kiểm tra điểm gãy](outputs/e4_breakdown/README.md) | Phân tầng theo góc của biên thật, 5 mức độ rộng và 8 mức làm đậm có kiểm soát. |

Trên 366 dòng biên eval, CER là 30,81% với ảnh gốc, 2,22% với P dùng cửa sổ nhỏ đối xứng và 0,36% với P đầy đủ. Sauvola đạt 0,33%, MORPH đạt 0,31%. Khoảng tin cậy của hai chênh lệch sau so với P đều chứa 0. Nhãn là bản đọc tự động trên ảnh sạch, có thể sai cả khi hai lượt đọc khớp. Ảnh đầu vào và trang in lặp giữa các mã cảnh là hai đơn vị khác nhau.

## Nguồn

- B. Wang và C. L. P. Chen, bài báo và bộ OSR Control. [Sensors, 2020](https://doi.org/10.3390/s20236929) · [kho dữ liệu](https://github.com/BingshuCV/DocumentShadowRemoval).
- H. Yin, Y. Gong và G. Qiu, hình học cửa sổ đặt lệch tại biên. [CVPR, 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Yin_Side_Window_Filtering_CVPR_2019_paper.html).
- Chế độ đọc dòng và chất lượng đầu vào. [Tesseract User Manual](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html).
