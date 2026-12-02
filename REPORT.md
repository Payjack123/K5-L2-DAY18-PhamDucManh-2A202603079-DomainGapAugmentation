# Báo cáo Day 18

Họ và tên: Phạm Đức Mạnh

Mã số: 2A202603079

Link fork GitHub: https://github.com/Payjack123/K5-L2L3-Lab-Day18-PhamDucManh-2A202603079-DomainGap-Augmentation

Nơi train: Google Colab. Hai baseline và cả bốn thử nghiệm chính thức đều chạy GPU (`device: 0`).

Thiết lập chung: YOLO26n, seed 0, protocol 2, `iterations: 400`, `imgsz: 480`, `freeze: 10`.

## 1. Dữ liệu và rà nhãn

Dữ liệu gồm 30 ảnh thật để train, 24 ảnh thật để so cấu hình, 448 ảnh synthetic trong nguồn train và 24 ảnh synthetic để đánh giá. Không đưa hai tập đánh giá vào danh sách train. Nhãn synthetic gốc được giữ nguyên. Số liệu dưới đây lấy theo lệnh `labels`, sau quy tắc lọc box có diện tích tối thiểu 144 pixel vuông của công cụ lab.

| Tập ảnh thật | Số ảnh | car | person | Tổng box | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| real_train | 30 | 134 | 11 | 145 | 143 | 1 | 1 | 33 |
| test_real | 24 | 105 | 23 | 128 | 128 | 0 | 0 | 15 |

Một lỗi là box car ôm nắp ca-pô của xe gắn camera ở đáy ảnh, ví dụ `r019.jpg` và `r030.jpg`; các box này đã được xóa khỏi nhãn test. Trong tập train, `r058.jpg` được bổ sung một box person ở phía phải đường và `r075.jpg` có một box car được chỉnh vị trí. `r058.jpg` là trường hợp khó vì người ở xa, chỉ chiếm ít pixel và đứng gần người khác, nên cần đối chiếu ranh giới box với ảnh gốc.

Các XML đã chốt là [train_labels.xml](results/train_labels.xml) và [test_labels.xml](results/test_labels.xml). Sáu lượt trong báo cáo dùng chung mã nhãn `b29dadce33bd`. Thu1 dùng nhãn cũ đã được thay bằng lượt train lại có cùng nhãn với các lượt còn lại. Dự đoán và chỉ số trên cả hai tập đánh giá đã được đối chiếu bằng bộ kiểm tra của repo.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 64.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 42.0 | 62.3 | 21.7 | 55.2 |
| synth_only | 31.4 | 39.4 | 23.5 | 95.5 |

Domain gap được tính từ synth_only: 95.5 - 31.4 = 64.1 điểm AP50. Model chỉ học synthetic đạt kết quả cao trên ảnh synthetic nhưng thấp hơn real_only 10.6 điểm AP50 trên ảnh thật. Kết quả cho thấy sự khác biệt giữa hai miền trong thí nghiệm này; chưa đủ để kết luận rằng ảnh synthetic luôn làm giảm chất lượng.

Trong batch synthetic có cảnh xe buýt, đường hầm và ánh sáng tối; ảnh thật như `r058.jpg` có giao thông ban ngày, bóng cây và vật thể nhỏ ở xa. Ở `r028.jpg`, synth_only bỏ sót nhiều xe và người, bao gồm các box person nhỏ. Xem [ảnh bỏ sót của synth_only](results/synth_only_misses.jpg) để đối chiếu. Bối cảnh, ánh sáng, kích thước vật thể và che khuất có thể góp phần tạo domain gap, nhưng các yếu tố này chưa được tách riêng để đo nguyên nhân.

## 3. Quá trình thử nghiệm

Bốn thử nghiệm đều dùng 30 ảnh thật, `real: 1` và không tạo bản sao augmentation offline (`offline: {}`). Synthetic được chọn từ 448 ảnh trong `data/synth.csv`, không lọc riêng theo đêm, mưa, sương mù, số car, số person hoặc danh sách loại ảnh. Công cụ sắp xếp theo SHA-256 của seed và mã ảnh rồi lấy số lượng yêu cầu. Với seed 0, nhóm 100 ảnh là tập con của nhóm 200 ảnh; danh sách thực tế nằm trong `datasets/<tên>/train.txt`.

| Lượt | Synthetic | Augmentation | Giả thuyết | AP50 thật | Quyết định |
|---|---:|---|---|---:|---|
| thu1 | 200 | Không | Trộn synthetic bổ sung dữ liệu cho 30 ảnh thật | 50.7 | Thử giảm số lượng synthetic |
| thu2 | 100 | Không | Giảm synthetic có thể giảm ảnh hưởng khác miền | 44.7 | Giữ 100 ảnh để thử lật ngang |
| thu3 | 100 | fliplr 0.5 | Lật ngang giúp học thêm vị trí và hướng xuất hiện | 51.6 | Giữ cấu hình tốt nhất hiện tại và thử thêm Mosaic |
| thu4 | 100 | fliplr 0.5, mosaic 0.5 | Ghép ảnh có thể tăng đa dạng bối cảnh và kích thước vật thể | 49.3 | Giữ kết quả thử nghiệm, chọn thu3 theo AP50 thật |

Thu1 đạt 50.7 AP50, cao hơn real_only 8.7 điểm. Thu2 được chạy lại bằng GPU để đồng nhất chế độ chạy với các lượt còn lại, đạt 44.7 AP50, cao hơn real_only 2.7 điểm và thấp hơn thu1 6.0 điểm. Với seed và thiết lập đang dùng, giảm từ 200 xuống 100 ảnh synthetic chưa cải thiện AP50 thật. Đây là kết quả của các lượt đã đo, chưa chứng minh 200 ảnh luôn tốt hơn 100 ảnh trên tập khác hoặc seed khác.

Thu3 giữ 100 ảnh synthetic và thêm lật ngang 0.5, đạt 51.6 AP50, cao hơn thu2 GPU 6.9 điểm. AP50 car tăng từ 65.7 lên 68.4 và person tăng từ 23.6 lên 34.8. Các lượt đều chạy GPU, cùng seed, bộ nhãn và thông số train; thay đổi cấu hình từ thu2 sang thu3 là phép lật ngang. Trong [batch của thu3](results/thu3_batch.jpg), ảnh thật và synthetic có box xe/người ở các vị trí sau biến đổi; ảnh được letterbox có vùng đệm xám.

Thu4 giữ lật ngang, thêm Mosaic 0.5 và đạt 49.3 AP50, thấp hơn thu3 2.3 điểm; AP50 car giảm 1.1 và person giảm 3.5 điểm. Hai lượt này cùng chạy GPU, có cùng seed, nhãn và thông số train, chỉ khác Mosaic. [Batch của thu4](results/thu4_batch.jpg) cho thấy nhiều cảnh ghép trong cùng ảnh, vật thể có thể sát hoặc bị cắt ở biên ghép. Mosaic chưa cải thiện AP50 thật trong lượt này nên không được chọn làm cấu hình cuối.

Precision và recall của thu4 tại confidence 0.25 lần lượt là 78.3% và 56.2%, cao hơn thu3 là 75.0% và 51.6%. Điều này vẫn có thể đi kèm AP50 thấp hơn vì AP50 dùng đường precision-recall qua nhiều ngưỡng confidence, thay vì một ngưỡng để đếm TP/FP.

## 4. Kết quả và kết luận

Bảng dưới lấy từ `python scripts/lab.py compare` sau khi tập hợp đủ sáu lượt chạy GPU và đối chiếu dự đoán trên hai tập đánh giá:

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 42.0 | 62.3 | 21.7 | 50.8 | 75.6 | 55.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.4 | 39.4 | 23.5 | 25.8 | 78.6 | 95.5 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 51.6 | 68.4 | 34.8 | 51.6 | 75.0 | 98.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 50.7 | 67.9 | 33.5 | 53.9 | 77.5 | 99.8 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 49.3 | 67.3 | 31.3 | 56.2 | 78.3 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 44.7 | 65.7 | 23.6 | 55.5 | 78.0 | 98.1 |

Cấu hình được chọn là **thu3**: 30 ảnh thật kết hợp 100 ảnh synthetic, lật ngang 0.5, không augmentation offline, 400 bước mục tiêu, imgsz 480, freeze 10 và seed 0. AP50 trên 24 ảnh thật là **51.6**, tăng **9.6 điểm** so với real_only 42.0; cao hơn thu1 0.9 điểm, thu2 GPU 6.9 điểm và thu4 2.3 điểm. AP50 synth của thu3 là 98.0, nhưng tiêu chí chọn cấu hình là AP50 trên ảnh thật.

Kết quả chưa chứng minh thu3 luôn tốt hơn các cấu hình còn lại. Cùng 24 ảnh thật được dùng nhiều lần để lựa chọn cấu hình, nên có nguy cơ lựa chọn quá sát tập đánh giá. Tập này chỉ có 23 box person, chênh 0.9 điểm với thu1 có thể không ổn định và các lượt chưa được lặp trên nhiều seed. Nhận xét về số lượng synthetic, lật ngang và Mosaic chỉ áp dụng cho thiết lập và seed đã đo; cần thêm đối chứng trên nhiều seed hoặc tập ảnh độc lập nếu muốn khẳng định chắc hơn.
