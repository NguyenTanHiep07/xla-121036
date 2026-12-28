# Nhận diện biển số xe

Phần này độc lập với các bài tập và đồ án OCR trong repo. Có ba bước: tìm xe, tìm biển số gắn trên xe đó, rồi đọc chữ trên biển. Chạy được trên ảnh, video và camera. Nơi dùng chính là bãi giữ xe, nên có thêm sổ ghi xe vào ra.

## Dữ liệu

### Bộ ảnh gốc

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

### Ảnh bãi xe

Bộ gốc gần như không có ảnh camera cổng, nên `du_lieu.py --them` lấy thêm hai bộ trên Kaggle:

- [Vietnam License Plate Segment Datasets](https://www.kaggle.com/datasets/duydieunguyen/licenseplates): 4578 ảnh, trong đó 2736 ảnh từ camera cổng (1747 xe máy, 989 ô tô), còn lại chụp trên phố.
- [VNLicensePlate_yolov7](https://www.kaggle.com/datasets/bomaich/vnlicenseplate): 498 ảnh cắt từ video quay trong hầm xe và bãi đậu.

Cả hai để giấy phép "Unknown". Dùng để học và thử thì được, còn muốn đưa vào hệ thống bán ra ngoài thì nên hỏi tác giả trước.

Ở cổng, một xe vào ra nhiều lần nên có nhiều ảnh khác nhau của cùng một xe. Mình đọc biển số trong ảnh rồi chia theo biển số (và theo đoạn video), để một xe chỉ nằm ở một tập. Kết quả chia ghi sẵn trong `chia_bai_xe.csv`: 441 ảnh cho val, 637 ảnh cho tập đo riêng `bai_xe`, còn 3998 ảnh để train.

### Ảnh train thêm

Mô hình tìm biển train 12 epoch ở cỡ 640 trên CPU với khoảng 4200 ảnh lấy từ các bộ trên (bớt ảnh gần giống nhau) và 127 ảnh biển đỏ, biển ngoại giao trong bộ [này](https://www.kaggle.com/datasets/miahuynh04/vietnamese-license-plate-detection). Sau đó train tiếp 8 epoch, thêm khoảng 7000 ảnh:

- 3000 ảnh xe ở trạm đăng kiểm và bãi xe trong bộ VNLP ([iot-parking-plates](https://www.kaggle.com/datasets/saimonv/iot-parking-plates), người đăng ghi chỉ dùng cho học tập).
- 2500 ảnh xe nước ngoài có biển trong Open Images (ảnh CC BY).
- Gần 1500 ảnh xe máy, xe đạp ([bike-motorbike](https://www.kaggle.com/datasets/nqa112/vietnamese-bike-and-motorbike), CC0) và xe điện ([YoloV3EbikeDetect](https://www.kaggle.com/datasets/jackcobra/yolov3ebikedetect), không ghi rõ giấy phép). Khoảng ba phần tư không có biển, để mô hình khỏi khoanh nhầm logo, chữ quảng cáo và chắn bùn. Nhãn do mô hình cũ khoanh rồi soát lại bằng mắt.

Phần gom ảnh thêm này làm riêng, không có trong `du_lieu.py`.

| Tập | Biển số | Tìm được | mAP50 | mAP50-95 |
|---|---|---|---|---|
| test | 151 | 142 | 0,984 | 0,719 |
| bai_xe | 797 | 777 | 0,977 | 0,833 |
| 400 ảnh test của VNLP | 400 | 400 | | |

Các biển bị sót gần hết là xe ở xa ngoài đường.

Ảnh không mở được, thiếu tệp nhãn hoặc nhãn hỏng hết thì bị loại. Tệp nhãn rỗng được hiểu là ảnh không có biển. Danh sách lỗi ghi ở `ket_qua/du_lieu/loi_nhan.csv`.

## Chạy trên Kaggle

1. Kaggle → **Create** → **New Notebook** → **File** → **Import Notebook**, chọn `notebooks/tim_bien_so.ipynb`.
2. Ở **Settings**, chọn **GPU T4 x2** và bật **Internet**.
3. Chạy đến hết phần 2 (chạy thử), xem lưới ảnh `soat_nhan.png` để soát nhãn.
4. Nếu ổn, bấm **Save Version** → **Save & Run All** để Kaggle tự chạy hết, tắt máy cũng được.

Kết quả nằm trong `ket_qua/` ở tab **Output**: `tim_bien/weights/best.pt` là mô hình tìm biển, `nen/weights/best.pt` là mô hình nhìn nền, `doc_bien/doc_bien.pt` là mô hình đọc chữ, `danh_gia/` và `danh_gia_xe/` là số đo trên tập test.

Phiên GPU dài tối đa 12 giờ. Nếu bị ngắt giữa chừng, thêm output của lần trước vào notebook mới, chép thư mục `ket_qua/` của nó vào `/kaggle/working/`, chạy lại phần 1 rồi:

```bash
python /tmp/repo/bien_so_xe/train.py --tiep ket_qua/tim_bien/weights/last.pt
```

### Train tiếp từ mô hình đang có

`notebooks/train_tiep.ipynb` nạp mô hình cũ, train thêm trên toàn bộ ảnh đã gom, đo mới với cũ rồi chỉ giữ bản mới khi điểm val không kém. Notebook cần một bộ dữ liệu Kaggle **riêng tư** chứa `mo_hinh_bai_xe.zip` và các tệp `bien_so_train_them_*.zip`. Các tệp này có biển số thật nên không để trong repo. Ngoài ra phải gắn sẵn năm bộ ảnh công khai ghi ở đầu notebook, vì bản chạy nền trên Kaggle không tự tải thêm được.

Chạy xong, tải `ba_mo_hinh.zip` ở tab **Output** và giải nén vào `bien_so_xe/`.

## Chạy trên máy

```bash
cd bien_so_xe
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest
python -m pytest tests

python du_lieu.py --them          # tải ba bộ ảnh rồi chia vào du_lieu/chia
python train.py --thu             # chạy thử
python train.py                   # train đủ, nên có GPU
python danh_gia.py --model ket_qua/tim_bien/weights/best.pt
python danh_gia.py --model ket_qua/tim_bien/weights/best.pt --tap bai_xe

python train_doc.py               # train mô hình đọc chữ, dữ liệu 37 MB

python train_nen.py               # tải khoảng 1 GB ảnh và nhãn COCO
python tao_anh_ngoai_xe.py
python danh_gia_xe.py --model ket_qua/tim_bien/weights/best.pt --model-nen ket_qua/nen/weights/best.pt
```

Thêm `--help` để xem các tham số khác.

## Chỉ nhận biển gắn trên xe

```bash
python nhan_bien.py anh.jpg --model ket_qua/tim_bien/weights/best.pt --model-doc ket_qua/doc_bien/doc_bien.pt --model-nen ket_qua/nen/weights/best.pt
```

Có thể đưa vào một ảnh hoặc cả thư mục. Ảnh vẽ khung và `bien.csv` nằm trong `ket_qua/nhan_bien/`. Bỏ `--model-doc` thì không đọc chữ, bỏ `--model-nen` thì không có bước 4 bên dưới.

1. YOLO26m có sẵn (train trên COCO) tìm ô tô, xe máy, xe đạp, xe buýt, xe tải, nhìn ở ba cỡ 640, 320 và 192 vì camera cổng chụp gần, xe tràn khung hình thì cỡ 640 hay bỏ sót. Vẫn không thấy thì nhìn thêm cỡ 256 và 128. Không có xe thì dừng, không quét biển.
2. Mô hình đã train tìm biển số trong ảnh.
3. Biển phải nằm trong khung một chiếc xe. Nếu nó nằm trên bàn, ghế đứng trước xe thì bị loại.
4. Mô hình nhìn nền xem một ô vuông quanh biển, rộng gấp 4 lần biển. Chính cái biển được tô xám nên mô hình chỉ dựa vào thứ xung quanh. Nếu xung quanh không giống xe thì loại. Khung xe ở bước 1 mà yếu (0,05 đến 0,15) thì chỉ nhận khi bước này rất chắc (từ 0,9).

Mô hình nhìn nền là YOLO26n phân loại, train bằng `train_nen.py` trên khoảng 31 nghìn ô ảnh: quanh biển thật và thân xe trong COCO train2017, đối lại là bàn ghế, người, đồ vật, và ghế ghép chắn trước xe. Lúc dùng thì nhìn ba lần (để nguyên, lật ngang, cắt sát hơn) rồi lấy trung bình. Bản đầu hay loại nhầm biển xe máy, xe điện chụp từ bên hông và xe chụp sát, nên train tiếp 5 epoch với khoảng 6400 ô cắt từ các ảnh train thêm ở trên.

Để đo, `tao_anh_ngoai_xe.py` ghép biển cắt từ ảnh thật lên bàn ghế trong ảnh COCO, rồi `danh_gia_xe.py` đếm số biển được nhận:

| Trường hợp | Số biển | Chỉ tìm biển | Đủ bốn bước |
|---|---|---|---|
| Biển thật trên xe, tập test (nên nhận) | 151 | 142 | 140 |
| Biển thật trên xe, tập bãi xe (nên nhận) | 797 | 777 | 768 |
| Trên bàn ghế, ảnh không có xe (nên loại) | 200 | 172 | 2 |
| Trên bàn ghế, có xe ở chỗ khác (nên loại) | 24 | 19 | 0 |
| Trên ghế chắn ngay trước xe (nên loại) | 67 | 52 | 1 |
| Trên ghế chắn trước xe, ảnh cổng bãi xe (nên loại) | 60 | 46 | 0 |

Dòng cuối ghép riêng để thử, không có trong `tao_anh_ngoai_xe.py`. Ngoài ra có thử 66 biển chụp thật không gắn trên xe (treo tường, bày trong tiệm) trong Open Images, không biển nào bị nhận nhầm.

Hạn chế:

- Ghế để train và để đo đều là ảnh ghép, dù dùng ghế và xe khác nhau. Chưa có ảnh chụp thật biển đặt trên bàn ghế trước xe nên ngoài đời có thể kém hơn.
- Ảnh chụp sát chỉ thấy biển, không thấy xe thì biển thật cũng có thể bị loại.

## Đọc chữ trên biển

Train bằng [Vietnamese license plate OCR](https://www.kaggle.com/datasets/topkek69/vietnamese-license-plate-ocr) (Apache 2.0): 1198 biển ô tô, xe máy chụp thật, còn lại là biển dựng bằng máy. Val và test chỉ lấy biển thật. Cùng một số xe thì chỉ nằm ở một tập.

`doc_bien.py` là một CNN nhỏ kèm attention, khoảng 0,8 triệu tham số. Ảnh biển đưa về xám 96x160, mô hình đoán thẳng từng ký tự theo thứ tự nên biển một dòng và hai dòng dùng chung, không phải tách dòng. Khi train có làm thêm:

- Xoay, làm xiên ảnh nhiều hơn với biển vuông, vì biển xe máy thường chụp nghiêng. Thêm lóa đèn, mờ do xe chạy, biển nhỏ do ở xa.
- Tráo ký tự trên biển dựng sẵn, vì bộ ảnh có rất ít sê-ri hai chữ cái kiểu 29-AC.
- Chữ cái, mã tỉnh và dạng biển ít gặp được lấy mẫu nhiều hơn. Ví dụ sê-ri chữ N ít hơn chữ M hơn ba lần, trước đó mô hình đọc N thành M.

Bộ ảnh này ít biển thật, nên `gan_nhan_them.py` lấy thêm biển trong tập train của bộ tìm biển, cho mô hình tự gán nhãn, các bản tăng cường của cùng một ảnh bỏ phiếu với nhau. Mình soát bằng mắt các biển đọc chưa chắc, sửa hoặc bỏ biển gán sai, còn khoảng 2800 biển số khác nhau rồi train tiếp hai lượt:

```bash
python gan_nhan_them.py --model-doc ket_qua/doc_bien/doc_bien.pt
python train_doc.py --them ket_qua/nhan_them/nhan.csv --tu ket_qua/doc_bien/doc_bien.pt --epochs 30
```

Lượt sau cùng thêm bộ [iot-parking-plates](https://www.kaggle.com/datasets/saimonv/iot-parking-plates), trong đó phần lớn là bộ VNLP: hơn 37 nghìn biển đã cắt kèm chữ, chụp ở trạm đăng kiểm và bãi xe. Biển số nào có trong val hoặc test thì bỏ khỏi train. Người đăng ghi chỉ dùng cho học tập. Khi train tiếp, biển nào mô hình cũ đọc rất chắc mà khác nhãn thì bị bỏ, vì gần như luôn là nhãn gõ sai (soát 106 biển như vậy thì 103 biển sai nhãn). Danh sách nằm ở `ket_qua/doc_bien/nghi_sai_nhan.csv`.

```bash
python train_doc.py --vnlp --them ket_qua/nhan_them/nhan.csv --tu ket_qua/doc_bien/doc_bien.pt --epochs 20
```

Khi đọc, mỗi biển được đọc năm lần (để nguyên, cắt vào, nới ra, xoay hai phía) rồi lấy trung bình.

Số biển đọc đúng trọn vẹn:

| Bộ đo | Số biển | Bản đầu | Thêm ảnh bãi xe | Thêm bộ VNLP | CER bản cuối |
|---|---|---|---|---|---|
| Test của bộ đọc chữ, ô tô | 142 | 126 | 139 | 141 | 0,36% |
| Test của bộ đọc chữ, xe máy | 152 | 136 | 145 | 148 | 0,30% |
| Biển ở ảnh bãi xe để riêng, tự đọc bằng mắt | 190 | 178 | 184 | 187 | 0,19% |
| Biển trong bộ ảnh gốc, tự đọc bằng mắt | 118 | 112 | 114 | 113 | 0,49% |
| Test của bộ VNLP | 3640 | | | 3581 | 0,24% |

Nhãn của bộ ảnh cũng có chỗ sai: xem 62 biển VNLP bị tính là sai ở lượt trước đó thì 23 biển mô hình đọc đúng, nhãn sai. Hai biển `mb_33`, `mb_471` ở tập test của bộ đọc chữ cũng vậy. Số đo ở trên vẫn tính là sai.

Train tiếp một lượt nữa trên cùng dữ liệu thì gần như không hơn. Muốn tốt hơn nữa thì cần ảnh từ chính camera của bãi.

### Biển nhòe, lóa, mờ

Mô hình ở trên đọc ảnh rõ tốt nhưng gặp ảnh nhòe thì kém. Train thêm một lượt với ảnh làm nhòe, mất nét, chói và nhiễu nặng thì ảnh xấu đọc tốt lên nhiều, nhưng ảnh rõ lại bắt đầu nhầm M với N, D với U. Vì vậy dùng hai mô hình: `doc_bien.pt` đọc trước, biển nào có ký tự dưới 0,4 thì `doc_bien_mo.pt` đọc lại. Mô hình thứ hai nới ra từ mô hình thứ nhất, khoảng 1,5 triệu tham số. Để hai tệp cạnh nhau là chương trình tự dùng cả hai, thiếu tệp thứ hai thì chạy như cũ.

```bash
python train_doc.py --vnlp --them ket_qua/nhan_them/nhan.csv --tu ket_qua/doc_bien/doc_bien.pt --anh-xau --epochs 40
```

Bản đang dùng train trên CPU thành hai lượt (24 rồi 20 epoch), lượt đầu còn dùng mô hình nhỏ. Gộp thành một lệnh như trên thì chưa chạy thử hết.

Để đo, mình lấy 597 biển ở tập test, làm xấu mỗi biển theo 12 kiểu bằng mã khác với mã dùng lúc train:

| | Một mô hình | Hai mô hình |
|---|---|---|
| Ảnh gốc, cả tập test (3934 biển) | 3870 | 3869 |
| Nhòe nặng do xe chạy | 24,8% | 51,3% |
| Mất nét nặng | 22,4% | 41,4% |
| Biển nhỏ, chữ cao 6 đến 7 điểm ảnh | 38,9% | 40,7% |
| Lóa đèn nặng | 37,5% | 37,7% |
| Trung bình 12 kiểu | 54,4% | 59,9% |

Ngưỡng 0,4 chọn sao cho ảnh rõ không kém đi, có nhìn cả tập test, nên dòng đầu hơi lạc quan. Lóa đèn không khá lên vì đa số là vài số bị xóa trắng hẳn, một ảnh thì không cách nào biết. Những biển này bị báo chưa chắc.

Khi có nhiều khung hình của cùng một xe thì cộng điểm từng ký tự qua các khung, khung nào đọc rõ thì tính nhiều hơn, nên khung này mất số đầu, khung kia mất số cuối vẫn ghép lại được. Thử trên 598 chuỗi, mỗi chuỗi 5 ảnh xấu của một biển:

| | Đúng | Báo chắc | Báo chắc mà sai |
|---|---|---|---|
| Bỏ phiếu cả chuỗi, một mô hình | 75,4% | 381 | 7 |
| Ghép từng ký tự, một mô hình | 81,9% | 380 | 6 |
| Ghép từng ký tự, hai mô hình | 86,5% | 396 | 8 |

Ảnh xấu ở đây đều dựng từ ảnh thật bằng phần mềm. Chưa có video thật bị nhòe, lóa để đo.

Chạy cả chương trình trên ảnh chứa 190 biển bãi xe nói trên:

| | Bản đầu | Thêm ảnh bãi xe | Bản cuối |
|---|---|---|---|
| Nhận đúng là biển trên xe | 165 | 183 | 188 |
| Đọc đúng trọn vẹn | 155 | 179 | 187 |
| Báo chắc | 146 | 171 | 183 |
| Báo chắc và đúng | 144 | 171 | 182 |

Biển có ký tự kém chắc hoặc sai dạng biển Việt Nam thì có dấu `?` và cột `chac` là False. Ở cổng nên cho người trực xem lại các biển này. Mình có xem lỗi trên tập này một lần rồi mới chỉnh bước tìm xe (ngưỡng thì chọn trên val), nên con số có thể hơi lạc quan.

Mô hình vẫn đôi khi nhầm N với M, 6 với 5, 8, và sai khi biển bị chụp xiên quá mạnh, lóa đèn hoặc quá mờ. Biển hai chữ cái dễ nhầm với một chữ một số, ví dụ B6 thành BG. Chuỗi in ra đúng như mô hình đọc, không tự sửa cho hợp dạng biển.

## Video và camera

```bash
python nhan_bien_video.py xe.mp4 --model ket_qua/tim_bien/weights/best.pt --model-doc ket_qua/doc_bien/doc_bien.pt --model-nen ket_qua/nen/weights/best.pt
```

Mỗi biển được theo qua các khung hình, các lần đọc bỏ phiếu cho nhau. Biển nào đủ chắc thì in ra ngay. Trong `ket_qua/video/` có video đã vẽ khung và bảng `*_bien.csv`, mỗi lượt xe một dòng kèm giây xuất hiện. Cùng biển số mà cách nhau quá 30 giây thì tính là lượt khác, như xe vào rồi ra. Với tệp video, mặc định xử lý một trong ba khung, chỉnh bằng `--buoc`.

Thay `xe.mp4` bằng `0` để dùng webcam, hoặc địa chỉ `rtsp://...` của camera cổng. Khi đó chương trình luôn lấy khung mới nhất nên không bị trễ dần, mất tín hiệu thì tự nối lại, chỉ ghi bảng chứ không ghi hình, bấm Ctrl+C để dừng. Địa chỉ camera có mật khẩu thì nên đặt vào biến môi trường `CAMERA_URL` rồi gõ `ENV` thay cho địa chỉ, để mật khẩu không nằm lại trong lịch sử lệnh. Phần này đã thử trên video dựng từ ảnh chụp, luồng RTSP giả lập và video camera ở bãi xe nước ngoài (biển nước ngoài thì tìm được nhưng luôn báo chưa chắc, vì mô hình đọc chỉ học biển Việt Nam). Chưa thử với camera thật nối trực tiếp.

Tìm xe là bước nặng nhất. Trên máy 4 nhân không có GPU, mỗi khung mất khoảng 0,4 giây, thêm `--model-xe yolo26s.pt` thì còn khoảng 0,2 giây.

### Sổ xe vào ra

Mỗi cổng chạy một chương trình, dùng chung thư mục sổ:

```bash
python nhan_bien_video.py rtsp://... --huong vao --model ... --model-doc ... --model-nen ...
python nhan_bien_video.py rtsp://... --huong ra --model ... --model-doc ... --model-nen ...
```

- Hai cổng chạy trên cùng một máy không có GPU thì chia số nhân CPU cho mỗi bên, ví dụ máy 4 nhân thì thêm `--luong 2`. Thử trên máy 4 nhân: có `--luong 2` mỗi khung mất 0,48 giây, không có thì hơn 1 giây.
- Xe đọc chắc thì ghi vào `ket_qua/so_xe/so_xe.db` ngay, kèm ảnh toàn cảnh và ảnh biển. Xe đọc chưa chắc thì đợi xe đi khỏi, hoặc dừng ở cổng quá 10 giây, rồi ghi và đánh dấu cần xem lại. Sau đó đọc rõ hơn thì sửa lại chính dòng đó.
- Xe dừng ở cổng bị người hay xe khác che, lúc hiện lại vẫn đúng chỗ cũ trong vòng 10 phút thì vẫn là một lượt. Đang chạy mà mất dấu thì chờ 30 giây.
- Tắt chương trình rồi mở lại thì xe đang đứng sẵn trong khung hình không bị ghi thêm lần nữa, nếu sổ đã có trong vòng một ngày.
- Chương trình này không biết xe đi tới hay lùi ra. Xe vào tới cổng rồi quay ra thì vẫn có một dòng, người trực bấm bỏ. Cần phân biệt chiều thì dùng `cong.py`.
- Lượt vào và lượt ra ghép theo biển số. Nếu một trong hai lần đọc chưa chắc thì cho lệch một ký tự, miễn là chỉ có một xe như vậy trong bãi, và có ghi chú để người trực xem lại.
- Camera nhìn thấy cả xe đang đậu thì thêm `--vung 0.2,0.3,0.9,1` (trái, trên, phải, dưới, tính theo tỉ lệ khung hình) để chỉ ghi xe trong vùng cổng.
- `python so_xe.py` in xe đang trong bãi, `--xuat luot_xe.csv` xuất ra tệp mở được bằng Excel. Biển sê-ri E được tách ra như `30E 00123`, vì Excel hiểu `30E00123` là một con số.
- `--giu-ngay 30` xóa ảnh cũ hơn 30 ngày, các dòng trong sổ vẫn còn.

### Xe đạp, xe điện

| Xe | Biển số | Chương trình làm gì |
|---|---|---|
| Xe đạp, xe đạp điện (có bàn đạp, tối đa 25 km/h) | không phải gắn | ghi một dòng kèm ảnh, người trực gõ số vé |
| Xe máy điện, mô tô điện | phải đăng ký và gắn biển | đọc biển như xe máy, sê-ri MĐ thì ghi là xe máy điện |
| Ô tô điện | như ô tô | đọc biển như ô tô |

Mô hình tìm xe không phân biệt được xe đạp điện với xe đạp hay xe máy chỉ bằng dáng, nên chương trình dựa vào việc xe có biển hay không. Xe nào đi qua cổng mà không thấy biển thì vẫn được ghi lại kèm ảnh chứ không bỏ qua. Nhờ vậy xe bị che biển, hoặc biển bị mô hình bỏ sót, cũng không lọt.

## Trang web chạy tại máy

Trong thư mục `bien_so_xe`, nhấp đúp `Mo-PlateScan.command` trên macOS, hoặc chạy trong môi trường Python của dự án

```bash
python app.py --mo
```

Mở [PlateScan](http://127.0.0.1:8765). Giao diện dùng HTML, CSS và JavaScript thuần, không cần máy chủ bên ngoài hoặc Node. Python chỉ lắng nghe trên máy này. Không mở cổng ra mạng, ứng dụng không có tài khoản đăng nhập. Dừng bằng Ctrl+C ở cửa sổ chạy lệnh.

- **Nhận diện** hỗ trợ chọn, kéo thả hoặc dán ảnh. Có thể tải nhiều ảnh, phóng to, sao chép biển, xuất CSV hoặc chủ động ghi lượt. Ảnh thử không tự ghi vào sổ. Các ảnh mẫu chỉ hiện nếu có bản lưu cục bộ của bộ Raidendg.
- **Sổ xe vào ra** cho phép tra cứu, xem ảnh và sửa hoặc bỏ lượt, nhập số vé, xuất CSV. **Cần duyệt** hiển thị các lượt chưa chắc.
- Sổ mặc định là `ket_qua/so_xe`. Chọn sổ hoặc trọng số khác khi chạy với `--so`, `--model`, `--model-doc`, `--model-nen`, `--model-xe`. Dùng `--port` để đổi cổng. Cần có `yolo26m.pt` và các trọng số trong `ket_qua/` trên máy. Khởi động lại sau khi thêm một cặp trọng số mới.
- Trên web có thể chọn OCR gốc, v3, v4 hoặc v5 nếu có sẵn. Mỗi phiên bản cần cặp tệp `doc_bien.pt` và `doc_bien_mo.pt` trong `ket_qua/thu_nho/v3`, `v4` hoặc `v5` tương ứng. Mục Kaggle đọc cặp tệp tại `ket_qua/kaggle_ocr`. Trọng số được cung cấp riêng, bản mặc định vẫn dùng `ket_qua/doc_bien`.

### Kiểm tra xe và biển cùng lúc

Ở mục Nhận diện, dùng **Ảnh đơn** cho ảnh chụp xe. Chọn **Ảnh ghép 6 × 6** nếu ảnh có đúng 36 ô bằng nhau. Ảnh được cắt theo thứ tự hàng rồi cột trước khi gửi từng ô về máy chủ cục bộ. Ảnh mẫu luôn xử lý như ảnh đơn. Thử **OCR v5** để so với bản gốc, v3 hoặc v4. Việc đổi mô hình áp dụng cho lần tải ảnh tiếp theo.

- Loại xe do mô hình nhìn thân xe dự đoán. Ảnh có xe rõ nhưng không thấy biển vẫn hiện loại xe. Khi chưa tìm được xe thì không dùng biển rời để suy loại xe.
- Giao diện trình bày điểm loại xe, điểm tìm biển và điểm thấp nhất trong các vị trí OCR, kể cả vị trí trống. Các điểm này chưa hiệu chuẩn thành xác suất đúng toàn biển. Không nhân ba điểm với nhau.
- Web chỉ hiện chuỗi đầy đủ khi biển gắn với xe, cả hai điểm xe và biển từ 50%, điểm OCR từ 70% và đúng mẫu. Với vùng biển rộng dưới 100 pixel, web nhắc kiểm tra lại dù có chuỗi. Đây là quy tắc hiển thị thử nghiệm. CSV có cả ảnh chưa xác nhận. Xem lại ảnh trước khi ghi sổ.

Để đo trên bộ ảnh riêng của bạn, dùng CSV có bốn cột `tep,nhom,lop,chu`. Tên ảnh tính từ thư mục CSV. Dùng lớp 0 khi không thấy thân xe, 1 cho xe đạp, 2 cho ô tô, 3 cho xe máy, 5 cho xe buýt, 7 cho xe tải. Để trống chu nếu không có căn cứ đọc đủ biển. Chọn đường dẫn đầu ra mới mỗi lần đo.

```bash
python kiem_tra_xe.py du_lieu/kiem_tra/nhan.csv --ra ket_qua/do_lai
```

Mỗi ảnh chấm một xe chính, chọn bằng diện tích biển nhân điểm tìm biển, hoặc diện tích xe nhân điểm xe khi chưa gắn được biển. Tỉ lệ đúng cả hai tính trên toàn bộ ảnh có nhãn chữ, kể cả các lượt bỏ sót. Kết quả thô khác số biển hiển thị sau lọc. Web có thể trả thêm xe phụ. Thêm `--doc` và danh sách đường dẫn tới các bản OCR nếu muốn so sánh. Mỗi bản cần nằm trong thư mục có tên khác nhau. Xem tổng hợp ở `tong_*.csv` và kết quả từng xe ở `chi_tiet_*.csv` trong thư mục đầu ra. Các tệp chi tiết chứa biển số nên chỉ lưu cục bộ.

## Đọc kết quả

| Tệp | Nội dung |
|---|---|
| `danh_gia/<tập>/tong.csv` | mAP50, mAP50-95, precision, recall trên tập `test` hoặc `bai_xe` |
| `danh_gia/<tập>/theo_loai.csv` | recall riêng cho biển dài và biển vuông, ở conf 0,25 và IoU 0,5 |
| `danh_gia/<tập>/bien_bi_sot.png` | tối đa 12 ảnh có biển bị sót |
| `doc_bien/test.csv` | chuỗi đọc được của từng biển thật trong tập test, cột `sai` là số ký tự sai |
| `danh_gia_xe/tong.csv` | số biển được nhận khi có và không có bước tìm xe |
| `danh_gia_xe/nhan_nham/` | ảnh có biển ngoài xe mà vẫn bị nhận |

Ultralytics (YOLO26) dùng giấy phép AGPL-3.0, mô hình train ra cũng theo giấy phép này.

## Thử cổng một chiều với ByteTrack

Chạy từ thư mục `bien_so_xe` sau khi cài lại `requirements.txt`. Dùng bản ghi trước khi kết nối camera. Cần có các trọng số đã train ở máy, repo không chứa tệp .pt.

```bash
python cong.py cong_vao.mp4 --truc y --vach 0.35 0.68 --huong vao \
  --model ket_qua/tim_bien/weights/best.pt --model-doc ket_qua/doc_bien/doc_bien.pt \
  --model-nen ket_qua/nen/weights/best.pt --chat-luong chat_luong.json --thu-lai
python danh_gia_cong.py nhan.csv ket_qua/cong/cong_vao.csv --sai-so 1
```

- Trục y tính từ trên xuống, trục x từ trái qua. Hai số là vị trí A và B theo tỉ lệ toàn ảnh. Chọn sao cho thấy tâm xe từ trước A đến sau B, kể cả khi đặt `--vung`. Đổi thứ tự hai số để đảo chiều chuyển động. `--huong` là nhãn của làn. Mỗi tiến trình xử lý một làn.
- Tâm xe phải đi từ phía A sang phía B. Lùi về trước A thì bắt đầu lại. Xe đứng ngay vạch B, hộp rung qua rung lại, cũng chỉ tính một lần.
- Xe dừng giữa hai vạch bị che, hoặc camera mất hình rồi có lại, thì dò lại theo biển số và chỗ đứng để nối tiếp. ByteTrack nối theo hộp xe nên hay đứt khi xe chạy nhanh hay máy chậm, cũng dùng cách này.
- Chỗ nào không chắc thì vẫn ghi một dòng chờ duyệt chứ không bỏ qua: xe mất dấu quá 30 giây ở giữa hai vạch, xe hiện ra ở giữa mà không thấy lúc qua A, xe nhảy qua cả hai vạch giữa hai khung, xe không đọc được biển.
- Máy nên xử lý được ít nhất 2 khung mỗi giây. Chậm hơn mà xe chạy nhanh thì vẫn có thể sót.
- ByteTrack dùng hộp xe của mô hình có sẵn. Mỗi ID gom phiếu từ biển gắn với chính hộp đó. Nhiều biển cùng xe hoặc các lần đọc chắc mâu thuẫn sẽ chuyển sang xem lại. Cả hai chế độ video đều cần ít nhất hai lần đọc rõ cùng chuỗi để xác nhận. Chế độ cũ đã sửa lỗi gộp hai vết trùng thời gian.
- Video chỉ ghi CSV. Tạo nhãn `giay,huong,bien` theo thời điểm tâm xe qua B, ví dụ `3.12,vao,30A12345`. Ghép một đối một theo hướng và thời gian, ưu tiên nhiều cặp rồi đến chênh lệch nhỏ nhất. Với xe đồng thời, nên tách riêng từng làn. Tỉ lệ tự động đúng tính trên mọi lượt nhãn, kể cả xe thiếu biển. Lượt thừa được tự xác nhận tính là lỗi. CSV `*_ms.csv` đo từ lúc nhận ảnh đã giải mã đến sau tracking, gồm cả lần đầu, chưa tính giải mã và ghi CSV.
- Chạy lại với `--nhanh` và `--ra ket_qua/nhanh` để so sánh. Bỏ dò xe đa tỉ lệ khi đã thấy xe rõ có thể làm mất xe khác. Chỉ bật sau khi kiểm tra số lượt sót.

### Camera và sổ

Thay tên video bằng `0` hoặc `ENV` để dùng webcam hoặc biến môi trường `CAMERA_URL`. Dùng `--so ket_qua/so_thu` để thử riêng. Hai cổng dùng chung thư mục. Thêm `--giu-ngay 30` nếu muốn xóa ảnh quá 30 ngày, mặc định giữ lại. SQLite vẫn giữ biển, nhật ký và đặc trưng màu. Chỉ cho tài khoản vận hành đọc thư mục này.

Lúc ra, so loại xe và phân bố màu vùng giữa xe với lần vào cùng biển. Khoảng cách Bhattacharyya trên 0,55, thiếu đối chứng hoặc lượt vào lặp lại đều cần kiểm tra. Ngưỡng này chỉ để thử, khác góc máy, quần áo người lái hay ánh sáng đều có thể gây báo nhầm. Xe giống màu vẫn có thể là hai xe khác nhau. Không dùng kết quả để tự mở barie. Lượt chờ duyệt của `cong.py` không đóng phiên gửi xe cho tới khi được xác nhận.

Bảng `doi_chieu` giữ lý do và độ lệch, `nhat_ky` lưu thay đổi biển, trạng thái xác nhận và bỏ lượt theo giờ UTC. Chưa có danh tính người sửa. Sao lưu bằng `python so_xe.py --sao-luu ban_sao.db` với tên tệp mới. Sao chép riêng thư mục ảnh. Chỉ dùng trang sổ trên máy cục bộ.

### Thử các tình huống ở cổng

`tests/test_luong.py` dựng 37 tình huống (dừng lâu, bị che, lùi ra, nối đuôi, mất hình, máy chậm, xe không biển...) rồi đếm số dòng trong sổ. Ngoài ra đã thử 1200 lượt xe ngẫu nhiên, có khung bị mất, biển bị che và đọc nhầm, 0,1 đến 0,8 giây một khung. Đây là đường đi dựng bằng số, chưa phải camera thật.

| | Trước | Sau |
|---|---:|---:|
| `nhan_bien_video.py`: số dòng cho 1200 lượt | 2355 | 1187 |
| `cong.py`: số dòng cho 1200 lượt | 413 | 1163 |
| Dòng báo chắc mà sai biển | 0 | 0 |

Phần còn thiếu gần như chỉ ở mức 0,8 giây một khung.

## Thí nghiệm OCR

```bash
python train_chat_luong.py /duong/dan/vietnamese-license-plate-ocr --ra thu.json
python do_ocr.py /duong/dan/vietnamese-license-plate-ocr --model ket_qua/doc_bien/doc_bien.pt
python -m pip install onnx==1.19.1 onnxruntime
python doc_onnx.py ket_qua/doc_bien/doc_bien.pt
OMP_NUM_THREADS=2 python do_ocr.py /duong/dan/vietnamese-license-plate-ocr --tap test
```

`chat_luong.json` là hồi quy logistic học từ 729 ảnh chụp thật thuộc train của [bộ OCR](https://www.kaggle.com/datasets/topkek69/vietnamese-license-plate-ocr), mỗi ảnh có ba bản suy giảm. Chia theo biển với `train_doc.chia`. Đếm số cặp mà điểm ảnh gốc cao hơn biến thể tạo bằng phần mềm.

| Tập | Nhòe | Lóa | Tối |
|---|---:|---:|---:|
| Val | 173/173 | 173/173 | 172/173 |
| Test | 294/294 | 291/294 | 292/294 |

Phép đo này đánh giá xếp hạng trong từng cặp. Điểm chưa được hiệu chuẩn cho camera thật. `--chat-luong chat_luong.json` đặt trọng số phiếu từ 0,25 tới 1. Khung dưới 0,5 vẫn góp điểm ký tự nhưng không tính vào hai lần đọc rõ. `--thu-lai` chỉ chạy khi OCR chưa chắc, tìm tứ giác để nắn, nâng sáng khi tối và dùng CLAHE. Bảng xác suất trung bình chỉ thay kết quả khi đúng dạng và tăng độ tin cậy. Một ảnh vẫn chỉ có một phiếu.

Khi train tiếp bằng `--tu`, chương trình giữ bản đối chứng nếu ghi cùng đường dẫn, thử pha 25%, 50%, 70% trọng số mới. Chỉ thay khi val thường không giảm và val khó tăng so với bản gốc. Nên dùng `--ra` riêng cho mỗi lần thử. Đo CER và số biển đúng trên val bằng `do_ocr.py --model` trước khi chốt và đo test. Phép đo này chạy riêng OCR, chưa có lọc xe hoặc tổng hợp nhiều khung.

Xuất ONNX kiểm tra xác suất so với PyTorch ở lô 1 và 3 biển trước khi lưu. Truyền tệp .onnx vào `--model-doc` để dùng CPU. Khi bỏ `--model`, `do_ocr.py` chỉ đo tốc độ với trọng số khởi tạo. Chưa có số đo độ chính xác toàn hệ thống trên video cổng thật cho phiên bản này.

Hai lượt đo CPU với PyTorch 2.8, hai luồng, 294 ảnh test và trọng số khởi tạo cho kết quả trung bình 40,8 rồi 54,2 ms/biển với PyTorch, 35,8 rồi 77,8 ms/biển với ONNX Runtime. Máy dùng chung có tải thay đổi. Chưa thể kết luận ONNX nhanh hơn, mặc định vẫn dùng PyTorch.
