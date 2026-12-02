# Báo cáo Day 18

MSSV 2A202603150 · [Fork GitHub](https://github.com/BuiVanThang04/K5-L2-DAY18-BuiVanThang-2A202603150-DomainGapAugmentation)

Tôi trực tiếp rà 24 ảnh test và ghi lỗi theo từng mã ảnh. Ở phần còn lại, tôi nhờ Codex rà 30 ảnh train, chạy hai baseline và bốn thử nghiệm trên Colab, đối chiếu số liệu và soạn bản nháp báo cáo. Sáu lượt dùng cùng một GPU Tesla T4, PyTorch 2.14.1+cu130 và Ultralytics 8.4.214. [Notebook Colab](https://colab.research.google.com/drive/1eqwmzYlPkfiHDDPSvQOuUNcynKmsz2Yo)

## 1. Dữ liệu và rà nhãn

| Tập | Ảnh | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|---:|
| test_real | 24 | 108 | 24 | 126 | 2 | 4 | 15 |
| real_train | 30 | 141 | 13 | 146 | 0 | 8 | 31 |

Tôi thấy người đang đi xe đạp bị gán nhầm thành `person` ở năm ảnh `r025`, `r029`, `r031`, `r033` và `r034`. XML đã bỏ các khung này. Ban đầu tôi ghi nhầm `r026` vào danh sách. Tôi giữ nhãn gốc của ảnh đó.

Ở `r030`, tôi thấy một xe máy bị đánh nhầm thành `car`. Ở `r031`, một phần căn nhà cũng bị đánh nhầm thành `car`. Cả hai khung đã được bỏ. Ảnh `r028` có một khung xe quá nhỏ, chỉ 12 × 12 pixel, đã được bỏ khỏi XML. Ở `r025`, tôi ghi nhận thiếu người. XML đã thêm hai khung, nhưng diện tích chỉ có 128 và 102 pixel vuông. Khi xuất YOLO, lab lọc các khung dưới 144 pixel vuông nên hai người này không được tính vào bảng trên.

Trong tập train, ở `r047.jpg` có hai khung sát mép dưới cùng bao vào nắp ca-pô của xe gắn camera. Codex đã bỏ hai khung đó. Ca khó hơn là `r058.jpg`. Hai người bên phải đi sát nhau, phần thân lại bị làm mờ. Có thể dựa vào vị trí chân và phần thân còn thấy để tách khung cho từng người. [Ảnh rà test](results/test_labels.jpg) · [Ảnh rà train](results/train_labels.jpg)

## 2. Baseline và domain gap

Domain gap (điểm AP50): 69.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 42.5 | 62.0 | 23.0 | 85.1 |
| synth_only | 26.4 | 38.4 | 14.4 | 95.5 |

Tôi lấy hai số trên cùng hàng `synth_only` để tính gap. Mô hình học từ 448 ảnh CARLA đạt 95,5 AP50 trên ảnh mô phỏng và 26,4 trên ảnh thật, chênh 69,1 điểm. Khi đặt ngưỡng tin cậy ở 0,25, mô hình chỉ tìm được 24,2% số vật trên ảnh thật.

Một lỗi dễ thấy nằm ở `r028.jpg`. Ngay bên trái chiếc ô tô trắng gần giữa ảnh có một người đứng, khung rộng 19 và cao 46 pixel. `synth_only` bỏ sót người này. Tính cả ảnh, mô hình bỏ sót 16/16 vật ở ngưỡng tin cậy 0,25 và IoU 0,5. Trong batch CARLA, nhiều người đứng riêng trên nền đường thoáng. Còn ở bãi đỗ xe trong ảnh thật, các xe che nhau và bóng cây làm mép xe khó nhìn. Theo tôi, đây là một lý do có thể khiến mô hình gặp khó ở ảnh này. [Ảnh bỏ sót](results/synth_only_misses.jpg) · [Batch CARLA](results/synth_only_batch.jpg)

## 3. Quá trình thử nghiệm

Ảnh train thật đều là cảnh ban ngày nên cả bốn lượt trộn chỉ lấy ảnh CARLA có `night=0`. Sau khi lọc còn 224 ảnh, gồm cả trời mưa và trời khô. Với seed 0, cả 100 ảnh của `mix100` đều có trong `mix200`. Hai nhóm lần lượt có 44 và 96 ảnh mưa. Mỗi lượt trộn dùng đủ 30 ảnh train thật, mỗi ảnh xuất hiện một lần trong danh sách. Các lượt dùng chung bộ XML, YOLO26n, `imgsz=480`, `freeze=10` và mục tiêu 400 bước.

| Lượt | Giả thuyết và thay đổi | AP50 thật | Quyết định sau khi đối chiếu |
|---|---|---:|---|
| mix200 | Thêm 200 cảnh CARLA ban ngày để mô hình thấy thêm ví dụ về xe và người. | 46.6 (+4.1 so với real_only) | Thử giảm số ảnh mô phỏng để tăng tỷ lệ ảnh thật trong mỗi epoch. |
| mix100 | Giảm số ảnh CARLA từ 200 xuống 100, giữ nguyên 30 ảnh thật. | 44.0 (−2.6 so với mix200) | AP50 xe giảm từ 68,1 xuống 62,9, trong khi AP50 người chỉ giảm 0,1 điểm. Giữ nhóm 100 ảnh cố định để đo tác động của augmentation. |
| flip100 | Lật ngang với xác suất 0,5 để vật thể xuất hiện ở cả hai phía của ảnh. | 47.9 (+3.9 so với mix100) | AP50 người tăng từ 25,1 lên 30,3. Giữ phép lật để thử thêm mosaic. |
| mosaic100 | Thêm mosaic với xác suất 0,5 để thay đổi kích thước và bối cảnh quanh vật thể. | 50.1 (+2.2 so với flip100) | AP50 xe tăng 4,0 điểm, AP50 người tăng 0,3 điểm. Recall chung giảm từ 56,8% xuống 55,3%. Chọn cấu hình này theo tiêu chí AP50 của lab. |

Có thể kiểm tra phép lật ngay trên chiếc van tối màu ở `r046.jpg`, ô giữa của hai batch `mix100` và `flip100`. Chiếc van đổi phía và khung đi theo đúng thân xe. Ở ô giữa của `mosaic100`, đường thật có bóng cây được ghép với một đoạn phố mô phỏng bên phải. Một số vật bị cắt ở mép ghép. AP50 chung tăng 2,2 điểm sau khi thêm mosaic. Bảng điểm chưa tách riêng vật nhỏ, nên tôi chưa kết luận được mosaic có giúp riêng nhóm này hay không. [Batch mix100](results/mix100_batch.jpg) · [Batch flip100](results/flip100_batch.jpg) · [Batch mosaic100](results/mosaic100_batch.jpg)

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 42.5 | 62.0 | 23.0 | 53.8 | 68.9 | 85.1 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 26.4 | 38.4 | 14.4 | 24.2 | 76.2 | 95.5 |
| mosaic100 | 30+100+0 | 400 | 480 | 10 | 50.1 | 69.6 | 30.6 | 55.3 | 75.3 | 99.8 |
| flip100 | 30+100+0 | 400 | 480 | 10 | 47.9 | 65.6 | 30.3 | 56.8 | 75.0 | 99.7 |
| mix200 | 30+200+0 | 400 | 480 | 10 | 46.6 | 68.1 | 25.2 | 53.8 | 73.2 | 99.8 |
| mix100 | 30+100+0 | 400 | 480 | 10 | 44.0 | 62.9 | 25.1 | 52.3 | 69.0 | 99.8 |

**Tôi chọn `mosaic100`** vì cấu hình này đạt **50,1 AP50** trên 24 ảnh thật, cao nhất trong sáu lượt và hơn `real_only` **7,6 điểm**. Trên cùng 30 ảnh thật và 100 ảnh CARLA, lật ngang giúp AP50 của lớp người tăng từ 25,1 lên 30,3. Khi thêm mosaic, phần tăng chủ yếu đến từ lớp xe, từ 65,6 lên 69,6 AP50. Lớp người chỉ tăng thêm 0,3 điểm. [Cấu hình mosaic100](experiments/mosaic100.json)

Điểm tôi còn lưu ý là khả năng tìm người ở ngưỡng tin cậy 0,25. Trong 24 khung người có nhãn, `flip100` tìm đúng 9, còn `mosaic100` tìm đúng 5. AP50 tính trên nhiều ngưỡng tin cậy nên hai kết quả này vẫn phù hợp với bảng trên. Ở `r028.jpg`, `mosaic100` tìm được 3/16 vật, gồm chiếc xe lớn sát mép phải, một xe ở phía sau và một người bên trái. Người đứng cạnh ô tô trắng gần giữa ảnh vẫn bị bỏ sót. [Kết quả flip100](results/flip100.json) · [Kết quả mosaic100](results/mosaic100.json) · [Ảnh lỗi r028](results/mosaic100_misses.jpg)

Tôi dùng kết quả trên cùng 24 ảnh thật để so sáu cấu hình. Cả tập chỉ có 24 khung người và mỗi cấu hình mới chạy một seed. Vì vậy, tôi chỉ ghi nhận mức tăng 7,6 điểm trên tập này. Mức cải thiện trên tập chấm riêng còn chờ kết quả của Coach.
