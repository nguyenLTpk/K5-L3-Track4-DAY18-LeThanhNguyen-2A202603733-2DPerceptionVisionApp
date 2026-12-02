# SmartSort Vision: kiểm kê rác tái chế và cảnh báo bỏ nhầm thùng

## 1. Ý tưởng

App dành cho người trực điểm thu gom rác tái chế ở trường học hoặc chung cư. Họ chụp khay hoặc miệng thùng, app đếm **chai nhựa, lon nhôm, hộp giấy** và cảnh báo khi thùng chỉ nhận một loại bị lẫn loại khác.

Mục tiêu "dùng được", ghi trong `src/evaluate_test.py` trước khi đo test: **F1 ≥ 0.75** và **sai số đếm trung bình (Count MAE) ≤ 0.5 vật mỗi ảnh** trên ảnh của những người chụp mà model chưa từng thấy. Chọn F1 vì bỏ sót (không cảnh báo) và báo nhầm (người trực phải lục thùng vô ích) đều có giá.

**Kết quả: chưa đạt mục tiêu.** F1 trên test là 0.427 và MAE là 0.793. Model thường khoanh đúng vật nhưng nhầm loại. Mục 4 phân tích lý do.

## 2. Dữ liệu (data card)

| Tập | Ảnh | Ảnh thật | Tác giả ảnh thật | Ảnh không có vật cần tìm | Box (chai / lon / hộp) |
|---|---:|---:|---:|---:|---|
| train | 128 | 56 | 36 | 13 | 306 (121 / 96 / 89) |
| val | 26 | 26 | 26 | 5 | 33 (15 / 9 / 9) |
| test | 29 | 29 | 29 | 4 | 38 (19 / 10 / 9) |

- **Phần tải về:** 111 ảnh thật từ Wikimedia Commons, lọc giấy phép mở bằng `src/collect_wikimedia.py` rồi tuyển chọn lại. Không dùng bộ dữ liệu có nhãn sẵn. Tên tác giả, link gốc và giấy phép (CC0, Public domain, CC BY, CC BY-SA) của từng ảnh nằm trong [`docs/data_manifest.csv`](docs/data_manifest.csv).
- **Phần tự tạo:** 72 cảnh khay nhiều vật, chỉ dùng cho train, sinh bằng `src/generate_synthetic_scenes.py`. Script tách nền vật từ **ảnh train** rồi dán lên nền tổng hợp, box lấy từ mask. Vì ghép từ ảnh CC BY-SA nên các cảnh này cũng theo CC BY-SA 4.0.
- **Gán nhãn:** YOLO-World tạo nhãn nháp cho ảnh thật, sau đó rà và sửa từng ảnh với trợ lý AI. Lượt rà thứ hai vẽ nhãn lên toàn bộ ảnh thật và sửa 19 file (7 test, 5 val, 7 train) bị lệch, thiếu hoặc thừa box. Lượt này làm **trước khi train lại và trước lần đo test đầu tiên**. Nhãn trước và sau khi sửa nằm trong [`docs/label-corrections.csv`](docs/label-corrections.csv).
- **Quy ước nhãn:** chai nhựa gồm cả bình nước nhựa dùng lại và lọ nhựa. Vật bị che gần hết không gán. Chai thủy tinh là vật gây nhiễu, không gán.
- **Chống rò rỉ:** chia theo **tác giả ảnh**, mỗi tác giả chỉ nằm trong một tập. `src/check_dataset.py` xác nhận 0 tác giả trùng và 0 cặp ảnh gần trùng (dHash ≤ 6) giữa các tập. Log: [`docs/dataset-check.txt`](docs/dataset-check.txt).
- **Riêng tư:** bộ lọc từ khóa loại ảnh chân dung và đám đông. Khi rà nhãn không thấy khuôn mặt hay biển số nhận diện được, một số ảnh chỉ có bàn tay cầm vật.

## 3. Model và train

Bài toán là object detection 3 lớp. Model là `yolo26n` (2.4 triệu tham số), fine-tune từ trọng số COCO.

| Lựa chọn | Lý do |
|---|---|
| Bản nano | App phải chạy trên laptop không GPU. Dữ liệu ít nên model lớn dễ học thuộc. |
| Ảnh 320 px | Vật thường chiếm phần lớn khung hình. Thử 192 px thì val mAP50 giảm còn 0.446. |
| Thêm ảnh tổng hợp | Ảnh thật phần lớn chỉ có một vật, còn app cần đếm khay nhiều vật. |
| 30 epoch, batch 8, seed 0, AdamW do Ultralytics tự chọn | Giữ checkpoint tốt nhất trên val (epoch 22). Augmentation mặc định: mosaic, lật ngang, đổi màu. |

Train trên CPU Intel i5-1135G7, cấu hình được chọn mất khoảng 11 phút. Chọn cấu hình theo mAP50 trên **val** (bảng ở mục 6).

- Trọng số: [`models/final.pt`](models/final.pt) (5.4 MB)
- Log từng epoch: [`docs/train-log.csv`](docs/train-log.csv)

**Ngưỡng confidence = 0.35**, lưu ở [`models/conf.txt`](models/conf.txt). Trong các ngưỡng có F1 trên val kém đỉnh không quá 0.02, chọn ngưỡng đếm sai ít nhất. Val chỉ có 33 vật nên chênh 0.02 F1 là nhiễu. Bảng quét: [`docs/val-threshold-sweep.csv`](docs/val-threshold-sweep.csv).

`yolo26` không chạy NMS nên một vật có thể nhận hai nhãn và bị đếm hai lần. App chỉ giữ box có confidence cao nhất khi hai box chồng nhau từ IoU 0.6. Trên val, bước này giảm MAE từ 0.615 xuống 0.500 ở ngưỡng 0.35. Script chọn ngưỡng và script đo test dùng chung hàm này với app.

## 4. Đo trung thực

Kết quả test: F1 = 0.427

| Chỉ số trên 29 ảnh test, 38 vật, ngưỡng 0.35 | Giá trị | Mục tiêu |
|---|---:|---:|
| Precision / Recall | 0.373 / 0.500 | |
| F1 | **0.427** | ≥ 0.75, chưa đạt |
| Count MAE (vật/ảnh) | **0.793** | ≤ 0.5, chưa đạt |
| mAP50 / mAP50-95 | 0.505 / 0.413 | |
| Ảnh không có vật cần tìm bị báo nhầm | 3/4 | |

TP = 19, FP = 32, FN = 19. Log đầy đủ: [`docs/test-metrics.txt`](docs/test-metrics.txt). Model, ngưỡng và nhãn test được chốt trước lần đo đầu. Script được chạy lại một lần chỉ để thêm dòng phân tích lỗi vào log, các chỉ số trùng khớp, riêng tốc độ dao động theo máy. Không chỉnh model hay ngưỡng sau khi thấy kết quả test.

| Lớp | AP50 | Precision | Recall |
|---|---:|---:|---:|
| Chai nhựa | 0.507 | 0.370 | 0.526 |
| Lon nhôm | 0.536 | 0.316 | 0.600 |
| Hộp giấy | 0.472 | 0.600 | 0.333 |

**Model thấy vật nhưng nhầm loại.** Trong 19 vật bị tính là bỏ sót, 12 vật có box đúng vị trí (IoU ≥ 0.5) nhưng sai lớp, chỉ 7 vật không được khoanh đúng. 19/29 ảnh có ít nhất một lỗi. Bốn ảnh tiêu biểu (trái là nhãn thật, phải là dự đoán, đỏ là báo nhầm, vàng là bỏ sót):

**Lỗi 1. Ba bình nhựa màu bị gọi là lon nhôm** (confidence 0.39 đến 0.85). Bình thân trụ, màu đậm, in hình lên thân nên giống lon nhiều màu. Chai nhựa trong train chủ yếu trong suốt hoặc một màu trơn.

![Ba bình nhựa màu bị nhầm thành lon](docs/error_1.jpg)

**Lỗi 2. Hai chai nước ngọt lớn bị gọi là lon, chai rượu thủy tinh bị gọi là chai nhựa.** Hai chai nhựa nhỏ ở hàng trước vẫn đúng. Nhãn giấy to và nước màu che mất độ trong của nhựa.

![Chai nhựa lớn và chai thủy tinh bị nhầm](docs/error_2.jpg)

**Lỗi 3. Bốn chai thủy tinh đều bị đếm là chai nhựa** (0.53 đến 0.85). Hai loại có cùng hình dáng, chỉ khác chất liệu. Train chỉ có 7 ảnh thủy tinh thật nên model học dáng chai thay vì chất liệu. Với app, đây là lỗi nặng nhất vì thủy tinh lẫn vào thùng nhựa mà không bị cảnh báo.

![Chai thủy tinh bị đếm là chai nhựa](docs/error_3.jpg)

**Lỗi 4. Hai lon cao, trơn màu bị gọi là chai nhựa với confidence trên 0.90.** Lon trong train phần lớn thấp và nhiều hoa văn. Vì confidence rất cao, tăng ngưỡng không sửa được lỗi này.

![Lon trơn màu bị nhầm thành chai nhựa](docs/error_4.jpg)

**Giới hạn của phép đo**

- Test chỉ có 38 vật, nên một vật đúng hay sai làm recall đổi khoảng 2.6 điểm phần trăm. Chênh lệch nhỏ giữa các model không đáng tin.
- F1 trên val là 0.571, cao hơn test. Val đã được dùng để chọn checkpoint, cấu hình và ngưỡng nên con số đó lạc quan.
- Ảnh Wikimedia thường chụp rõ một vật, khác ảnh khay rác thật (bẩn, bóp méo, thiếu sáng). Kết quả ngoài đời có thể còn thấp hơn.
- Một số nhãn có thể tranh luận: lọ thuốc nâu trong ảnh lỗi 2 không gán vì không rõ chất liệu. Ảnh `chai_nhua_klaas1978` chỉ gán 4 chai hàng trước.

## 5. App

Web app FastAPI chạy trên máy (`src/app.py`), dùng kết quả model để:

- **Đếm** từng loại, quy đổi điểm xanh và ước lượng khối lượng. Vật bỏ nhầm thùng không được cộng điểm.
- **Quyết định và cảnh báo:** ở chế độ thùng chuyên biệt, app báo đỏ và nêu rõ vật nào lẫn vào. Ở chế độ kiểm kê, app gợi ý cách tách.
- **Video:** cảnh báo chỉ bật sau 3 frame liên tiếp có vật lẫn và tắt sau 5 frame liên tiếp không có, để không chớp theo từng frame. App lấy mẫu tối đa 36 frame rải đều.
- **Kiểm tra đầu vào:** ảnh hoặc video hỏng nhận thông báo lỗi rõ ràng.

Demo: docs/demo/demo.gif

![Demo app](docs/demo/demo.gif)

Demo quay từ app thật với ảnh test và có cả trường hợp sai: bốn chai thủy tinh bị đếm là chai nhựa. Video đầu vào `docs/demo/input-video.mp4` là video mô phỏng dựng từ 3 ảnh test bằng `src/make_demo_video.py`, không phải cảnh quay thật. Trong video đó, cảnh báo thô vốn đã ổn định (đổi trạng thái 2 lần trước và sau bộ lọc), nên demo chỉ cho thấy độ trễ bật và tắt. Khả năng chống nhấp nháy được kiểm bằng unit test.

| Kiểm kê | Cảnh báo lẫn rác | Video |
|---|---|---|
| ![Kiểm kê](docs/demo/01-kiem-ke.png) | ![Cảnh báo](docs/demo/02-canh-bao-lan-rac.png) | ![Video](docs/demo/03-video.png) |

## 6. Thử nghiệm thêm (tuỳ chọn)

**Bốn cấu hình trên cùng val**, cùng 30 epoch và seed 0 ([`docs/ablation_val.csv`](docs/ablation_val.csv)):

| Cấu hình | Thay đổi | mAP50 | mAP50-95 | CPU ms/ảnh |
|---|---|---:|---:|---:|
| `base_real` | chỉ 56 ảnh thật, 320 px | 0.531 | 0.376 | 46 |
| **`plus_synth`** (chọn) | thêm 72 cảnh tổng hợp | **0.683** | **0.513** | 47 |
| `plus_synth_freeze` | như trên, đóng băng 10 lớp đầu | 0.623 | 0.468 | 61 |
| `fast_192` | như `plus_synth`, ảnh 192 px | 0.446 | 0.311 | 33 |

Thêm ảnh tổng hợp tăng mAP50 trên val từ 0.531 lên 0.683. Mỗi cấu hình chỉ chạy một seed và val nhỏ, nên cần thêm seed để chắc chắn.

**So với zero-shot YOLO-World** (`yolov8s-worldv2`, 640 px). Cả hai chốt ngưỡng trên val theo cùng quy tắc, rồi đo trên cùng test:

| Model | Ngưỡng | Precision | Recall | F1 | Count MAE | Báo nhầm ảnh không có vật |
|---|---:|---:|---:|---:|---:|---:|
| Fine-tune `yolo26n` | 0.35 | 0.373 | 0.500 | **0.427** | 0.793 | 3/4 |
| Zero-shot YOLO-World | 0.20 | 0.364 | 0.421 | 0.390 | **0.690** | 4/4 |

Bản fine-tune nhanh hơn khoảng 4 đến 7 lần trên CPU và F1 nhỉnh hơn một chút, nhưng đếm kém hơn. Với 38 vật, chưa đủ cơ sở nói bản fine-tune chính xác hơn.

## 7. Hạn chế và bước tiếp

**App sẽ hỏng ở đâu ngoài đời**

- Chai thủy tinh, bình nhựa màu và lon trơn màu dễ bị nhầm loại, có khi với confidence trên 0.9. Vì vậy app hiện chỉ nên dùng để gợi ý, người trực vẫn phải kiểm lại.
- Vật bẩn, bóp méo hoặc chồng lên nhau gần như không có trong dữ liệu.
- Khối lượng là giá trị trung bình giả định cho mỗi loại, chưa được cân kiểm chứng.

**Nếu có thêm một tuần**

1. Tự chụp 300 đến 500 ảnh khay rác thật ở vài địa điểm và chia theo địa điểm. Đây là việc đáng làm nhất.
2. Thêm lớp `chai_thuy_tinh` để model buộc phải phân biệt chất liệu, đồng thời bổ sung bình màu và lon trơn.
3. Vì lỗi chính là nhầm loại, thử thêm một bộ phân loại nhỏ chạy trên từng vật đã khoanh.
4. Thu tập test mới trước khi đo lại, vì tập test hiện tại đã được xem.

## 8. Cách chạy lại

Cần Python 3.10 trở lên. Kết quả trong báo cáo chạy với Python 3.11.9, torch 2.15.0 (CPU) và ultralytics 8.4.225. Chạy mọi lệnh từ gốc repo. Trên Windows, nên đặt môi trường ảo ở đường dẫn ngắn theo hướng dẫn trong README.

```sh
python -m pip install -r requirements.txt
```

**Chạy app** (đã có sẵn model và ngưỡng trong repo), rồi mở http://127.0.0.1:8000:

```sh
python src/app.py
```

**Kiểm dữ liệu, chạy unit test và đo lại test** (ghi ra `docs/test-metrics.txt` và `docs/error_*.jpg`):

```sh
python src/check_dataset.py
python -m unittest discover -s tests
python src/evaluate_test.py
```

**Train lại.** Trọng số `yolo26n.pt` tự tải về ở lần đầu. Lệnh đầu chạy cả 4 cấu hình, mất khoảng 35 phút trên CPU:

```sh
python src/train.py --mode all
python src/tune_threshold.py
```

Chỉ train cấu hình đã chọn: `python src/train.py --mode final --tag plus_synth`.

**Đo thêm baseline zero-shot** (tải thêm khoảng 380 MB): chạy `python src/tune_threshold.py --zero-shot`, rồi chạy `python src/evaluate_test.py`.

| Đường dẫn | Nội dung |
|---|---|
| `dataset/` | Ảnh và nhãn YOLO, cấu hình ở `dataset/data.yaml` |
| `docs/data_manifest.csv` | Nguồn, tác giả, giấy phép và tập của từng ảnh |
| `models/final.pt`, `models/conf.txt` | Trọng số và ngưỡng đã chốt |
| `src/` | Mã thu thập, sinh ảnh, train, chọn ngưỡng, đo và app |

`src/collect_wikimedia.py` chỉ tải ảnh ứng viên. Bước tuyển chọn, gán nhãn và chia tập làm riêng và kết quả đã lưu trong `dataset/` cùng manifest, nên không cần chạy lại script này.

**Công cụ và nguồn dùng lại:** Ultralytics YOLO26 và YOLO-World (AGPL-3.0), FastAPI, OpenCV. Trợ lý AI hỗ trợ viết code, rà nhãn và soạn báo cáo.
