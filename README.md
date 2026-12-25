# Practice 1 · Phân loại ảnh FashionMNIST bằng PyTorch

**CNN phân loại đúng 9.014/10.000 ảnh test (90,14%), còn MLP baseline phân loại đúng 8.770 ảnh (87,70%).** Khi hai mô hình học trên cùng dữ liệu, theo cùng thứ tự batch và trong cùng 10 epoch, CNN nhận diện đúng thêm 244 ảnh với khoảng một phần năm số tham số của MLP. Báo cáo khảo sát sự khác biệt này qua đường loss và các ảnh mà hai mô hình dự đoán khác nhau. [Notebook thực nghiệm](Practice_1.ipynb)

## 1. Bài toán và dữ liệu

Mỗi ảnh xám 28 × 28 pixel có đúng một trong 10 nhãn sản phẩm. Theo thứ tự mã 0–9, các lớp là *T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag* và *Ankle boot*. Mục tiêu là dự đoán nhãn từ ảnh. Accuracy biểu thị tỷ lệ ảnh được phân loại đúng.

[Dữ liệu gốc](data/FashionMNIST/raw/) gồm bốn tệp IDX nén bằng Gzip. Ảnh và nhãn được ghép theo chỉ số trong từng tập. Từ 60.000 ảnh train gốc, thí nghiệm chia phân tầng với seed 42 để mỗi lớp có cùng tỷ lệ đại diện. Tập test giữ nguyên theo bản phát hành.

| Tập | Số ảnh | Ảnh mỗi lớp | Vai trò |
| --- | ---: | ---: | --- |
| Train | 54.000 | 5.400 | Cập nhật trọng số |
| Validation | 6.000 | 600 | Chọn checkpoint theo accuracy |
| Test | 10.000 | 1.000 | So sánh lần cuối sau khi chọn checkpoint |

Trên 54.000 ảnh train, mức xám trung bình là **72,97/255** và **50,2% pixel có giá trị 0**, phù hợp với vùng nền đen thấy trong lưới ảnh của notebook. Khi đưa vào mô hình, mỗi pixel được chia cho 255 để chuyển về khoảng [0, 1]. Hai mô hình nhận cùng kiểu batch gồm ảnh float32 dạng `[B, 1, 28, 28]` và nhãn nguyên dạng `[B]`.

## 2. Mô hình và thiết kế thực nghiệm

| Mô hình | Kiến trúc | Số tham số học được |
| --- | --- | ---: |
| MLP baseline | Trải phẳng ảnh thành 784 giá trị → Linear(784, 128) → ReLU → Linear(128, 10) | 101.770 |
| CNNClassifier | Hai khối Conv 3 × 3 → ReLU → MaxPool 2 × 2, lần lượt 16 và 32 kênh → Flatten → Linear(1.568, 10) | 20.490 |

MLP nối từng neuron ẩn với toàn bộ 784 pixel. CNN dùng chung bộ lọc ở nhiều vị trí trên ảnh. Mỗi phép tích chập giữ nguyên kích thước không gian nhờ padding 1; hai lần pooling giảm kích thước từ 28 × 28 xuống 14 × 14 rồi 7 × 7. Lớp phân loại cuối nhận 32 × 7 × 7 = 1.568 đặc trưng.

Cả hai mạng trả về 10 logits và dùng **CrossEntropyLoss, Adam, learning rate 0,001, batch size 64, seed 42 và 10 epoch**. Trong mỗi batch train, PyTorch tính gradient bằng lan truyền ngược và Adam cập nhật trọng số. Cuối mỗi epoch, mô hình được đánh giá trên toàn bộ validation với trọng số cố định. Loss được tính trung bình theo số ảnh. Checkpoint lưu epoch đầu tiên đạt validation accuracy cao nhất; notebook nạp lại trọng số và đối chiếu accuracy trước khi đánh giá trên test.

### 2.1. Sơ đồ kiến trúc hệ thống

[Practice_1.ipynb](Practice_1.ipynb) điều phối thí nghiệm. Hai mô hình dùng chung phần đọc dữ liệu và vòng lặp huấn luyện. Mỗi mô hình có lịch sử học và checkpoint riêng.

```mermaid
flowchart TD
    raw["Ảnh và nhãn IDX"] --> data["src/data.py · create_dataloaders"]
    data -->|Train| train["src/engine.py · train_one_epoch"]
    models["src/models.py · MLPBaseline hoặc CNNClassifier"] --> train
    train -->|Mô hình sau mỗi epoch| val["src/engine.py · evaluate trên validation"]
    data -->|Validation| val
    train -->|Loss và accuracy| history["Notebook · Lịch sử theo epoch và biểu đồ loss"]
    val -->|Loss và accuracy| history
    val -->|Validation accuracy cao nhất| best["Notebook · Lưu rồi nạp lại best.pt"]
    best --> test["Notebook · Đánh giá và suy luận trên test"]
    data -->|Test| test
    test --> report["Bảng so sánh và ảnh đối chiếu dự đoán"]
```

### 2.2. Bảng giao diện giữa các module

Trong bảng, `B` là số ảnh thực tế trong một batch. Mỗi nhãn ở vị trí `i` đi cùng ảnh ở vị trí `i`.

| Nơi tạo → nơi nhận | Dữ liệu trao đổi | Cách sử dụng |
| --- | --- | --- |
| `data.create_dataloaders()` → notebook | Ba `DataLoader` theo thứ tự train, validation, test | Notebook truyền đúng loader cho từng giai đoạn. Chỉ loader train xáo trộn mẫu. |
| DataLoader → `engine` → mô hình | Ảnh `float32 [B, 1, 28, 28]` trong [0, 1] và nhãn `long [B]` trong 0–9 | Engine chuyển batch sang thiết bị đang dùng, truyền ảnh vào mô hình và giữ nhãn để tính loss, accuracy. |
| `model(images)` → hàm loss và bước dự đoán | Logits `[B, 10]` | `CrossEntropyLoss` nhận logits cùng nhãn thật. `argmax(dim=1)` trả về một mã lớp cho mỗi ảnh. |
| `train_one_epoch()`, `evaluate()` → notebook | Từ điển gồm `loss` trung bình mỗi ảnh và `accuracy` trong [0, 1] | Notebook ghép kết quả train và validation theo epoch để vẽ biểu đồ và chọn checkpoint. |
| Checkpoint → mô hình → phần trực quan hóa | `model_state_dict`, tên kiến trúc, thứ tự nhãn và quy ước tiền xử lý | Sau khi nạp trọng số, notebook ghép dự đoán của MLP và CNN với cùng ảnh test và nhãn thật. |

### 2.3. Pipeline thực nghiệm 7 bước

| Bước | Công việc | Kết quả trong bài thực hành |
| ---: | --- | --- |
| 1 | Xác định nguồn dữ liệu | Bốn tệp IDX của FashionMNIST cung cấp hai cặp ảnh–nhãn cho train và test. |
| 2 | Khảo sát dữ liệu | Bảng phân bố lớp, biểu đồ mức xám và lưới ảnh minh họa 10 lớp. Thống kê pixel và ảnh minh họa lấy từ phần train sau khi chia. |
| 3 | Chuẩn bị đầu vào | Chia phân tầng thành 54.000 ảnh train và 6.000 ảnh validation, giữ 10.000 ảnh test gốc. Chuyển pixel về [0, 1] và tạo batch 64 ảnh. |
| 4 | Xây dựng hai kiến trúc | MLP có một lớp ẩn 128 neuron; CNN có hai khối tích chập 16 và 32 kênh. Cả hai trả về 10 logits cho mỗi ảnh. |
| 5 | Huấn luyện | Mỗi mô hình học 10 epoch bằng Adam; notebook ghi train loss và train accuracy sau mỗi epoch. |
| 6 | Đánh giá trên validation và chọn checkpoint | Sau từng epoch, notebook ghi validation loss và accuracy, lưu trọng số khi accuracy tăng. Cả hai mô hình đạt validation accuracy cao nhất ở epoch 9. |
| 7 | Nạp lại, đánh giá cuối và phân tích lỗi | Hai checkpoint được đánh giá trên cùng 10.000 ảnh test. Dự đoán theo từng ảnh tạo thành bốn nhóm đúng/sai để so sánh ở mục 5. |

## 3. Kết quả phân loại

Các chỉ số trong bảng được đo tại checkpoint đã chọn của từng mô hình. Accuracy càng cao càng tốt; cross-entropy loss càng thấp càng tốt.

| Mô hình | Epoch | Validation loss | Validation accuracy | Test loss | Test accuracy | Số ảnh test sai |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP baseline | 9 | 0,3344 | 88,63% | 0,3461 | 87,70% | 1.230 |
| CNNClassifier | 9 | **0,2752** | **90,85%** | **0,2780** | **90,14%** | **986** |

CNN cao hơn MLP **2,22 điểm phần trăm trên validation** và **2,44 điểm phần trăm trên test**. So với 1.230 lỗi của baseline, CNN giảm khoảng **19,8% số lỗi**. Đây là mức chênh lệch đo được với một seed và một cấu hình huấn luyện cho mỗi kiến trúc.

## 4. Diễn biến loss

![Train loss và validation loss của MLP trong 10 epoch](docs/figures/mlp-loss.png)

**MLP.** Train loss giảm từ 0,5559 xuống 0,2527. Validation loss giảm nhanh ở đầu quá trình, chạm mức thấp nhất 0,3275 tại epoch 8 rồi tăng nhẹ lên 0,3353 tại epoch 10. Hai đường tách dần về cuối: mô hình tiếp tục khớp tập train tốt hơn trong khi mức cải thiện trên validation chững lại. Epoch 9 vẫn là checkpoint được chọn vì accuracy đạt 88,63%, cao hơn 88,50% tại epoch 8. Accuracy xét lớp đứng đầu, còn cross-entropy phản ánh cả xác suất mô hình gán cho nhãn thật.

![Train loss và validation loss của CNN trong 10 epoch](docs/figures/cnn-loss.png)

**CNN.** Train loss giảm từ 0,5383 xuống 0,2107; validation loss giảm từ 0,3984 xuống 0,2723 và thấp hơn MLP ở cả 10 epoch. Từ epoch 9 sang 10, validation loss tiếp tục giảm nhẹ (0,2752 → 0,2723), trong khi validation accuracy giảm từ 90,85% xuống 90,68%. Vạch chấm trên mỗi hình đánh dấu checkpoint được chọn theo accuracy.

## 5. Đối chiếu dự đoán và phân tích lỗi

| Kết quả trên cùng một ảnh test | Số ảnh | Tỷ lệ |
| --- | ---: | ---: |
| Cả hai đúng | 8.517 | 85,17% |
| Chỉ CNN đúng | 497 | 4,97% |
| Chỉ MLP đúng | 253 | 2,53% |
| Cả hai sai | 733 | 7,33% |

Hai mô hình bất đồng về việc phân loại đúng trên 750 ảnh. CNN nhận đúng 497 ảnh mà MLP nhầm, còn MLP nhận đúng 253 ảnh mà CNN nhầm. Hiệu số **497 − 253 = 244 ảnh** giải thích trực tiếp chênh lệch test accuracy. Lưới dưới chọn ngẫu nhiên ba ảnh trong mỗi nhóm với seed 42; tỷ lệ thực tế của từng nhóm nằm ở bảng trên.

![Mười hai ảnh test, mỗi ảnh có nhãn thật và dự đoán của MLP cùng CNN](docs/figures/test-predictions.png)

- **CNN sửa được một số lỗi giữa hai lớp áo.** Ở ảnh #909, nhãn thật là *Shirt*, MLP chọn *Pullover* và CNN chọn đúng. Ở ảnh #6881, chiều nhầm lẫn đảo lại: nhãn thật là *Pullover*, MLP chọn *Shirt* và CNN vẫn đúng. Hai ảnh cho thấy sự nhầm lẫn có thể xảy ra theo cả hai chiều.
- **MLP cũng đúng ở những ảnh CNN nhầm.** Với ảnh #9781 và #7843, cả hai nhãn thật đều là *Shirt*. MLP nhận đúng cả hai, còn CNN đều chọn *T-shirt/top*. Trong hình, cả hai sản phẩm có dáng tay ngắn; đây là một nét tương đồng có thể quan sát, còn nguyên nhân quyết định của mô hình chưa được xác định.
- **Hai mô hình có thể cùng chọn sai một nhãn.** Ảnh #4882 là *Pullover* và #7679 là *Dress*, nhưng cả MLP lẫn CNN đều chọn *Coat* cho cả hai ảnh. Những ví dụ này minh họa các lỗi cụ thể. Để xác định cặp lớp nào bị nhầm nhiều nhất cần thống kê theo cặp nhãn trên toàn bộ tập test.

## 6. Kết luận và tái lập

Trong phạm vi Practice 1, **CNN hai khối tích chập là mô hình cho kết quả tốt hơn**: accuracy cao hơn và loss thấp hơn trên cả validation lẫn test, với 20.490 tham số. Cách xử lý các vùng pixel lân cận là một khác biệt kiến trúc đáng chú ý. Thực nghiệm so sánh hai mạng hoàn chỉnh nên chưa tách được mức đóng góp riêng của tích chập, pooling hay số tham số.

[Notebook](Practice_1.ipynb) chứa phần EDA, kiểm tra một bước cập nhật, lịch sử loss/accuracy từng epoch, biểu đồ và dự đoán từng ảnh. Phần đọc IDX và chia tập nằm trong [src/data.py](src/data.py), hai kiến trúc nằm trong [src/models.py](src/models.py), còn vòng lặp train và đánh giá dùng chung nằm trong [src/engine.py](src/engine.py).

Để chạy lại thí nghiệm, dùng môi trường Python 3.11 và thực hiện hai lệnh sau từ thư mục gốc của repo. Lệnh đầu cài các phiên bản thư viện trong [requirements.txt](requirements.txt). Sau khi notebook mở, chọn **Run All Cells**.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab Practice_1.ipynb
```

MLP và CNN dùng chung mã lần chạy theo mẫu `YYYYMMDD-HHMMSS_run_NN`. Ví dụ, `20261226-001026_run_01` là lần chạy 01, bắt đầu lúc 00:10:26 ngày 26/12/2026. Notebook lấy số lớn nhất trong các thư mục kết quả của cả hai mô hình rồi tăng một. Khi chưa có kết quả trên máy, số thứ tự bắt đầu từ `01`.

Mỗi mô hình lưu checkpoint tốt nhất (`best.pt`), lịch sử từng epoch (`history.csv`) và biểu đồ (`loss.png`) trong `outputs/mlp/<run_id>/` hoặc `outputs/cnn/<run_id>/`. Bảng so sánh hai mô hình (`comparison.csv`) nằm trong thư mục CNN cùng mã. Các tệp trong `outputs/` được tạo cục bộ khi chạy; các hình dùng trong báo cáo được lưu riêng tại [docs/figures](docs/figures/).

## Tài liệu tham khảo

- Xiao, H., Rasul, K. và Vollgraf, R. (2017). [Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms](https://arxiv.org/abs/1708.07747).
- Zalando Research. [Bộ dữ liệu Fashion-MNIST và ánh xạ nhãn](https://github.com/zalandoresearch/fashion-mnist). © 2017 Zalando SE, [giấy phép MIT](https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE).
- PyTorch. [Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) và [Quickstart](https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html).
