# Nhận diện biển số xe

Phần này độc lập với các bài tập và đồ án OCR trong repo. Có ba bước: tìm xe, tìm biển số gắn trên xe đó, rồi đọc chữ trên biển.

## Dữ liệu

[Vietnamese license plates](https://www.kaggle.com/datasets/tanhphp/vietnamese-license-plates) trên Kaggle, khoảng 1,1 GB, giấy phép Apache 2.0. Ảnh xe máy, ô tô, xe tải lấy từ Google Images, gán nhãn hộp bao một lớp theo định dạng YOLO.

Bộ này xuất từ Roboflow: 2255 tệp ảnh nhưng chỉ có 728 ảnh gốc, vì mỗi ảnh train có sẵn 4 bản tăng cường (`106_jpg.rf.<mã>.jpg`, đã xoay, đổi màu, làm mờ). Cách chia có sẵn để 73 ảnh test và có 3 cặp ảnh trùng nằm ở hai tập, nên `du_lieu.py` chia lại:

- Các bản cùng ảnh gốc, hoặc gần giống nhau theo dHash, nằm chung một tập.
- Ảnh có bản tăng cường đưa hết vào train. Val và test chỉ gồm ảnh chưa bị biến đổi.
- Biển dài một dòng và biển vuông hai dòng có đủ ở cả ba tập. Loại biển đoán theo tỉ lệ rộng/cao của hộp (mốc 3,0), nên biển dài chụp xiên có thể bị tính là biển vuông.

| Tập | Tệp ảnh | Ảnh gốc | Biển số |
|---|---|---|---|
| train | 2040 | 513 | 2724 |
| val | 108 | 108 | 123 |
| test | 107 | 107 | 151 |

Cách này chỉ bắt được ảnh trùng hoặc gần trùng. Hai ảnh chụp cùng một xe ở góc khác nhau vẫn có thể lọt sang hai tập. Bộ ảnh cũng không có ảnh nào không có biển, nên chưa đo được mô hình hay báo nhầm tới mức nào trên cảnh không có xe.

Ảnh không mở được, thiếu tệp nhãn hoặc nhãn hỏng hết thì bị loại. Tệp nhãn rỗng được hiểu là ảnh không có biển. Danh sách lỗi ghi ở `ket_qua/du_lieu/loi_nhan.csv`.

## Chạy trên Kaggle

1. Kaggle → **Create** → **New Notebook** → **File** → **Import Notebook**, chọn `notebooks/tim_bien_so.ipynb`.
2. Ở **Settings**, chọn **GPU T4 x2** và bật **Internet**.
3. Chạy đến hết phần 2 (chạy thử), xem lưới ảnh `soat_nhan.png` để soát nhãn.
4. Nếu ổn, bấm **Save Version** → **Save & Run All** để Kaggle tự chạy hết, tắt máy cũng được.

Kết quả nằm trong `ket_qua/` ở tab **Output**: `tim_bien/weights/best.pt` là mô hình tìm biển, `doc_bien/doc_bien.pt` là mô hình đọc chữ, `danh_gia/` và `danh_gia_xe/` là số đo trên tập test.

Phiên GPU dài tối đa 12 giờ. Nếu bị ngắt giữa chừng, thêm output của lần trước vào notebook mới, chép thư mục `ket_qua/` của nó vào `/kaggle/working/`, chạy lại phần 1 rồi:

```bash
python /tmp/repo/bien_so_xe/train.py --tiep ket_qua/tim_bien/weights/last.pt
```

## Chạy trên máy

```bash
cd bien_so_xe
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest
python -m pytest tests

python du_lieu.py                 # tải bộ ảnh rồi chia vào du_lieu/chia
python train.py --thu             # chạy thử
python train.py                   # train đủ, nên có GPU
python danh_gia.py --model ket_qua/tim_bien/weights/best.pt

python train_doc.py               # train mô hình đọc chữ, dữ liệu 37 MB

python tao_anh_ngoai_xe.py        # tải khoảng 250 MB nhãn COCO
python danh_gia_xe.py --model ket_qua/tim_bien/weights/best.pt
```

Trên Windows thêm `--chep` cho `du_lieu.py`, vì tạo liên kết cần quyền quản trị. Thêm `--help` để xem các tham số khác.

## Chỉ nhận biển gắn trên xe

```bash
python nhan_bien.py anh.jpg --model ket_qua/tim_bien/weights/best.pt --model-doc ket_qua/doc_bien/doc_bien.pt
```

Có thể đưa vào một ảnh hoặc cả thư mục. Ảnh vẽ khung và `bien.csv` nằm trong `ket_qua/nhan_bien/`. Bỏ `--model-doc` thì chỉ tìm biển, không đọc chữ.

1. YOLO26m có sẵn (train trên COCO) tìm ô tô, xe máy, xe buýt, xe tải. Không có xe thì dừng, không quét biển.
2. Mô hình đã train tìm biển số trong ảnh.
3. Biển phải nằm trong khung một chiếc xe. Nếu nó nằm trên bàn, ghế đứng trước xe thì bị loại.

Để đo, `tao_anh_ngoai_xe.py` ghép biển cắt từ ảnh thật lên bàn ghế trong ảnh COCO, rồi `danh_gia_xe.py` đếm số biển được nhận. Kết quả trên tập test, với mô hình tìm biển mới train thử 3 epoch ở cỡ 416:

| Trường hợp | Số biển | Chỉ tìm biển | Có tìm xe |
|---|---|---|---|
| Biển thật trên xe (nên nhận) | 151 | 139 | 133 |
| Trên bàn ghế, ảnh không có xe (nên loại) | 200 | 175 | 0 |
| Trên bàn ghế, có xe ở chỗ khác (nên loại) | 24 | 19 | 2 |
| Trên ghế chắn ngay trước xe (nên loại) | 67 | 51 | 26 |

Hạn chế:

- Ghế mang biển đứng chắn ngay trước xe vẫn lọt 26/67, vì trên ảnh 2D biển đó nằm gọn trong khung xe. Chỉ loại được khi mô hình nhận ra cái ghế.
- Ảnh chụp sát chỉ thấy biển, không thấy xe thì biển thật cũng có thể bị loại.
- Ba loại ảnh "nên loại" là ảnh ghép, chưa phải ảnh chụp biển đặt trên bàn ghế ngoài đời.

## Đọc chữ trên biển

Train bằng [Vietnamese license plate OCR](https://www.kaggle.com/datasets/topkek69/vietnamese-license-plate-ocr) (Apache 2.0): 1198 biển ô tô, xe máy chụp thật, còn lại là biển dựng bằng máy. Val và test chỉ lấy biển thật. Cùng một số xe thì chỉ nằm ở một tập.

`doc_bien.py` là một CNN nhỏ kèm attention, khoảng 0,8 triệu tham số. Ảnh biển đưa về xám 96x160, mô hình đoán thẳng từng ký tự theo thứ tự nên biển một dòng và hai dòng dùng chung, không phải tách dòng. Khi train có hai việc làm thêm:

- Xoay, làm xiên ảnh nhiều hơn với biển vuông, vì biển xe máy thường chụp nghiêng.
- Tráo ký tự trên biển dựng sẵn, vì bộ ảnh có rất ít sê-ri hai chữ cái kiểu 29-AC.

Kết quả sau 30 epoch, train bằng CPU:

| Bộ đo | Số biển | Đúng cả biển | Tỉ lệ ký tự sai (CER) |
|---|---|---|---|
| Test, ô tô | 142 | 129 | 1,52% |
| Test, xe máy | 152 | 133 | 1,44% |
| Biển cắt từ bộ ảnh tìm biển, tự đọc bằng mắt để đối chiếu | 78 | 71 | 1,21% |

Chạy cả ba bước trên 85 biển trong ảnh test (rộng từ 45 điểm ảnh trở lên): tìm được 81, đọc đúng 71. Biển nào có ký tự kém chắc hoặc sai dạng biển Việt Nam thì có dấu `?` và cột `chac` là False. Trong 69 biển được coi là chắc có 67 biển đúng. Một phần các biển này đã dùng để chỉnh cách train, nên số đo chạy cả ba bước hơi lạc quan.

Mô hình hay nhầm M với N, 8 với B hoặc 0, và đọc kém khi biển xe máy bị chụp xiên mạnh. Chuỗi in ra đúng như mô hình đọc, không tự sửa cho hợp dạng biển.

## Trang thử

```bash
pip install streamlit
streamlit run app.py
```

Chọn một ảnh, trang vẽ khung xe, khung biển và ghi chữ đọc được. Cần có sẵn hai tệp mô hình trong `ket_qua/`, hoặc sửa đường dẫn ở cột bên trái.

## Đọc kết quả

| Tệp | Nội dung |
|---|---|
| `danh_gia/tong.csv` | mAP50, mAP50-95, precision, recall trên tập test |
| `danh_gia/theo_loai.csv` | recall riêng cho biển dài và biển vuông, ở conf 0,25 và IoU 0,5 |
| `danh_gia/bien_bi_sot.png` | tối đa 12 ảnh có biển bị sót |
| `doc_bien/test.csv` | chuỗi đọc được của từng biển thật trong tập test, cột `sai` là số ký tự sai |
| `danh_gia_xe/tong.csv` | số biển được nhận khi có và không có bước tìm xe |
| `danh_gia_xe/nhan_nham/` | ảnh có biển ngoài xe mà vẫn bị nhận |

Ultralytics (YOLO26) dùng giấy phép AGPL-3.0, mô hình train ra cũng theo giấy phép này.
