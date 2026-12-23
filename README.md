# Practice 1 · Báo cáo phân loại FashionMNIST bằng PyTorch

## 1. Project Overview — Tổng quan

Dự án nghiên cứu bài toán phân loại ảnh sản phẩm thời trang trên bộ dữ liệu FashionMNIST bằng mạng nơ-ron sử dụng PyTorch. Từ ảnh xám kích thước 28 × 28 pixel, mô hình xác định một trong 10 lớp trang phục hoặc phụ kiện. Khả năng phân loại được đánh giá thông qua độ chính xác trên dữ liệu chưa tham gia huấn luyện.

Nội dung báo cáo bao gồm đặc điểm dữ liệu, thiết kế hệ thống, phương pháp huấn luyện và đánh giá, cùng phân tích kết quả thực nghiệm. Các sản phẩm của dự án dự kiến gồm mã nguồn, mô hình đã huấn luyện, biểu đồ loss và hình ảnh đối chiếu nhãn dự đoán với nhãn thực tế.

Hiện tại, dự án mới có cấu trúc thư mục và các tệp mã nguồn khung; notebook chưa có nội dung thực nghiệm. Các phần thiết kế dưới đây mô tả phương án triển khai, chưa phản ánh kết quả của một mô hình đã huấn luyện.

## 2. Problem Definition — Phát biểu bài toán

| Thành phần | Đặc tả |
| --- | --- |
| Lĩnh vực | Thị giác máy tính và học sâu |
| Phương pháp học | Học có giám sát (Supervised Learning) |
| Dạng bài toán | Phân loại đa lớp, đơn nhãn — mỗi ảnh thuộc đúng một trong 10 lớp |
| Đơn vị quan sát | Một ảnh sản phẩm thời trang |
| Đầu vào | Ảnh xám 28 × 28 pixel |
| Đầu ra | Mã lớp từ 0 đến 9 và tên lớp tương ứng |
| Chỉ số đánh giá chính | Accuracy — tỷ lệ ảnh được phân loại đúng |

Tập dữ liệu gồm các cặp $(x_i, y_i)$, trong đó $x_i$ là ảnh đầu vào và $y_i$ là nhãn thực tế. Mô hình ánh xạ ảnh $x_i$ thành dự đoán $\hat{y}_i$. Trong huấn luyện, nhãn thực tế là cơ sở tính hàm mất mát; trong đánh giá, nhãn này được dùng để xác định tính chính xác của dự đoán.

Một dự đoán được ghi nhận là đúng khi $\hat{y}_i = y_i$. Các lớp có đặc điểm thị giác gần nhau, chẳng hạn *Sneaker* và *Ankle boot*, vẫn được xem là hai lớp riêng biệt trong đánh giá.

## 3. Objectives — Mục tiêu và phạm vi

Mục tiêu của dự án là xây dựng quy trình phân loại FashionMNIST bằng PyTorch, khảo sát ảnh hưởng của kiến trúc mạng hoặc siêu tham số, và phân tích hiệu suất dựa trên các chỉ số thực nghiệm.

| Nội dung | Phạm vi nghiên cứu và triển khai |
| --- | --- |
| Biểu diễn dữ liệu | Biểu diễn ảnh, nhãn và batch bằng tensor |
| Tổ chức dữ liệu | Quản lý mẫu bằng Dataset và phân phối batch bằng DataLoader |
| Tiền xử lý | Biến đổi ảnh sang dạng đầu vào phù hợp với mô hình |
| Xây dựng mô hình | Xác định các lớp mạng và luồng tính toán forward |
| Huấn luyện | Tính gradient bằng Autograd và cập nhật tham số bằng optimizer |
| Thực nghiệm và đánh giá | So sánh cấu hình thông qua Accuracy và diễn biến loss |
| Lưu trữ và suy luận | Lưu, nạp trọng số và phân loại ảnh bằng mô hình đã học |

Phần phân tích thực nghiệm tập trung vào mối liên hệ giữa cấu hình mô hình, quá trình hội tụ và khả năng phân loại trên dữ liệu chưa dùng để huấn luyện.

## 4. Dataset Description — Đặc điểm dữ liệu

Fashion-MNIST do Zalando Research công bố, gồm **70.000 ảnh xám** thuộc 10 lớp sản phẩm thời trang. Mỗi ảnh có kích thước 28 × 28, tương ứng 784 giá trị pixel nguyên trong khoảng từ 0 đến 255. Bộ dữ liệu gốc được chia thành hai tập với số lượng mẫu cân bằng giữa các lớp.

| Tập dữ liệu | Số ảnh | Số nhãn | Số ảnh mỗi lớp | Vai trò |
| --- | ---: | ---: | ---: | --- |
| Train | 60.000 | 60.000 | 6.000 | Nguồn dữ liệu phục vụ huấn luyện và lựa chọn cấu hình |
| Test | 10.000 | 10.000 | 1.000 | Đánh giá cuối cùng trên dữ liệu độc lập với quá trình huấn luyện |

### 4.1. Định dạng và tổ chức dữ liệu

Gói `FashionMNIST_raw.zip` chứa dữ liệu gốc ở định dạng IDX nén bằng Gzip. Vị trí lưu trữ trong cấu trúc dự án là `data/FashionMNIST/raw/`, gồm bốn tệp ảnh và nhãn tương ứng với hai tập dữ liệu.

| Tệp gốc | Nội dung |
| --- | --- |
| `train-images-idx3-ubyte.gz` | 60.000 ảnh train |
| `train-labels-idx1-ubyte.gz` | 60.000 nhãn train theo thứ tự ảnh |
| `t10k-images-idx3-ubyte.gz` | 10.000 ảnh test |
| `t10k-labels-idx1-ubyte.gz` | 10.000 nhãn test theo thứ tự ảnh |

Trong mỗi tập, ảnh và nhãn được liên kết theo cùng chỉ số: ảnh ở vị trí $i$ tương ứng với nhãn ở vị trí $i$. Quan hệ này được duy trì trong quá trình xáo trộn và tạo batch. Tệp ảnh lưu các ma trận pixel dưới dạng nhị phân, không lưu từng mẫu thành tệp PNG riêng lẻ.

Dữ liệu thô có dạng `.gz`; bản IDX chưa nén, nếu được sử dụng bởi trình đọc dữ liệu, có cùng tên tệp nhưng không có phần mở rộng `.gz`.

### 4.2. Hệ thống nhãn

| Mã | Tên lớp | Tiếng Việt | Mã | Tên lớp | Tiếng Việt |
| ---: | --- | --- | ---: | --- | --- |
| 0 | T-shirt/top | Áo thun, áo kiểu | 5 | Sandal | Dép xăng đan |
| 1 | Trouser | Quần dài | 6 | Shirt | Áo sơ mi |
| 2 | Pullover | Áo chui đầu | 7 | Sneaker | Giày thể thao |
| 3 | Dress | Váy liền | 8 | Bag | Túi xách |
| 4 | Coat | Áo khoác | 9 | Ankle boot | Bốt cổ thấp |

## 5. Input – Processing – Output — Luồng xử lý

| Giai đoạn | Đầu vào | Xử lý | Đầu ra |
| --- | --- | --- | --- |
| Chuẩn bị dữ liệu | Tệp ảnh và nhãn của cùng một tập | Liên kết mẫu theo chỉ số, áp dụng transforms và tạo batch | Batch ảnh cùng batch nhãn |
| Huấn luyện | Batch ảnh, nhãn thực tế và mô hình hiện tại | Forward, tính loss, tính gradient và cập nhật trọng số | Tham số sau cập nhật và lịch sử loss |
| Đánh giá | Mô hình đã học và dữ liệu có nhãn | So sánh lớp dự đoán với nhãn thực tế | Số dự đoán đúng và Accuracy |
| Suy luận | Mô hình đã nạp và ảnh đầu vào | Biến đổi ảnh theo quy ước của mô hình và xác định lớp | Mã lớp và tên sản phẩm |

Nhãn thực tế tham gia vào huấn luyện và đánh giá. Trong giai đoạn suy luận, dự đoán được tạo trực tiếp từ ảnh đầu vào.

## 6. System Architecture — Thiết kế kiến trúc hệ thống

Kiến trúc đề xuất gồm ba nhóm chức năng: **Data**, **Model** và **Inference**. Nhóm Model bao gồm xây dựng mạng (**Build**), huấn luyện (**Train**) và đánh giá (**Evaluate**). Lịch sử loss và kết quả đánh giá là cơ sở cho phần trực quan hóa và phân tích thực nghiệm.

```mermaid
flowchart TD
    A["Data · Ảnh và nhãn"] -->|Batch huấn luyện| C["Model · Train"]
    B["Model · Build"] -->|Mạng đã khởi tạo| C
    C -->|Mô hình đã học| D["Model · Evaluate"]
    A -->|Batch đánh giá| D
    C -->|Lịch sử loss| E["Biểu đồ loss"]
    D -->|Accuracy| F["Báo cáo"]
    C -->|Lưu và nạp trọng số| G["Inference"]
    H["Ảnh đầu vào"] --> G
    G --> I["Nhãn dự đoán"]
    I -->|Đối chiếu khi có nhãn thực tế| F
```

## 7. Module Design — Thiết kế các module

| Module | Chức năng | Thành phần sử dụng đầu ra |
| --- | --- | --- |
| Data | Đọc ảnh và nhãn, quản lý transforms và tạo batch | Train, Evaluate và bước chuẩn bị ảnh cho Inference |
| Model · Build | Xác định các lớp, khởi tạo tham số và ánh xạ ảnh thành điểm số từng lớp | Train hoặc bước nạp trọng số |
| Model · Train | Xử lý các batch, cập nhật tham số và ghi nhận loss | Evaluate, phần lưu mô hình và trực quan hóa |
| Model · Evaluate | Đo hiệu suất với tham số được giữ cố định | Bảng so sánh và báo cáo |
| Inference | Nạp mô hình, dự đoán lớp và ánh xạ mã lớp sang tên sản phẩm | Phần hiển thị kết quả dự đoán |

## 8. Interface Design — Đặc tả dữ liệu giữa các module

Với $B$ là số ảnh thực tế trong một batch, giao diện dữ liệu dự kiến giữa các thành phần được mô tả dưới đây. Các kích thước này thể hiện cấu trúc tensor, chưa xác định batch size hoặc kiến trúc mạng cụ thể.

| Nơi tạo → Nơi nhận | Dữ liệu trao đổi | Đặc tả |
| --- | --- | --- |
| Data → Model | Batch ảnh `[B, 1, 28, 28]` | Các chiều lần lượt là số ảnh, số kênh, chiều cao và chiều rộng |
| Data → Loss và Evaluate | Batch nhãn `[B]` | Mỗi nhãn thuộc 0–9 và tương ứng với ảnh ở cùng vị trí |
| Forward → Loss | Điểm số các lớp `[B, 10]` | Mỗi hàng ứng với một ảnh, mỗi cột ứng với một lớp |
| Train → Visualization | Lịch sử loss và mốc ghi nhận | Loss được gắn với batch hoặc epoch tương ứng |
| Model → Inference | Trọng số, kiến trúc và quy ước biến đổi ảnh | Kiến trúc, thứ tự lớp và cách biểu diễn ảnh thống nhất với giai đoạn huấn luyện |
| Inference → Hiển thị | Ảnh, nhãn dự đoán và nhãn thực tế nếu có | Các thành phần cùng mô tả một mẫu dữ liệu |

## 9. Deep Learning Pipeline — Phương pháp thực hiện

Quy trình đề xuất gồm bảy giai đoạn, từ khảo sát dữ liệu đến lưu trữ và sử dụng mô hình.

| Giai đoạn | Nội dung | Sản phẩm dự kiến |
| ---: | --- | --- |
| 1 | Thu thập và xác định nguồn dữ liệu | Hai tập ảnh và nhãn train, test |
| 2 | Khảo sát kích thước ảnh, phân bố lớp và mẫu đại diện | Thống kê mô tả và hình minh họa dữ liệu |
| 3 | Thiết lập transforms và tổ chức batch | Tensor đầu vào phù hợp với mô hình |
| 4 | Xây dựng cấu trúc mạng và luồng forward | Mô hình tạo 10 điểm số cho mỗi ảnh |
| 5 | Huấn luyện và ghi nhận diễn biến loss | Tham số đã học và lịch sử huấn luyện |
| 6 | So sánh cấu hình và đánh giá mô hình | Accuracy, biểu đồ loss và nhận xét |
| 7 | Lưu, nạp mô hình và thực hiện suy luận | Trọng số được lưu và hình ảnh đối chiếu dự đoán |

Thiết kế thực nghiệm dự kiến lặp lại các giai đoạn xây dựng, huấn luyện và so sánh mô hình cho từng cấu hình. Việc lựa chọn cấu hình sử dụng tập validation tách từ tập train; tập test gốc dành cho đánh giá cuối cùng. Tỷ lệ chia tập và các thiết lập cụ thể chưa được xác định.

## 10. Folder Structure — Tổ chức dự án

Dự án được tổ chức theo các nhóm dữ liệu, mã nguồn, notebook báo cáo và đầu ra thực nghiệm. Bảng dưới đây mô tả vai trò của các đường dẫn trong thiết kế; các tệp thuộc `src/` hiện mới là khung rỗng, còn các thư mục đầu ra chi tiết là dự kiến.

| Đường dẫn tương đối | Vai trò |
| --- | --- |
| `README.md` | Tổng quan bài toán, thiết kế và báo cáo kết quả |
| `data/FashionMNIST/raw/` | Ảnh và nhãn gốc |
| `src/__init__.py` | Khai báo package Python |
| `src/data.py` | Dataset, transforms và DataLoader |
| `src/models.py` | Các lớp mô hình và phép tính forward |
| `src/engine.py` | Vòng lặp huấn luyện và đánh giá |
| `Practice_1.ipynb` | Điều phối các module, trình bày thí nghiệm và phân tích kết quả |
| `outputs/checkpoints/` | Trọng số mô hình |
| `outputs/figures/` | Biểu đồ loss và ảnh đối chiếu |
| `outputs/metrics/` | Chỉ số đánh giá và bảng so sánh |
| `requirements.txt` | Danh sách thư viện phụ thuộc |

## 11. Class Design — Thiết kế lớp

Thiết kế lớp cụ thể chưa được xác định trong phiên bản hiện tại. Phân chia chức năng ở cấp module được trình bày tại mục 7.

## 12. Model Architecture — Kiến trúc mô hình

Kiến trúc mạng chưa được triển khai. Đặc tả hiện tại xác định ảnh đầu vào một kênh kích thước 28 × 28 và đầu ra gồm 10 điểm số tương ứng với 10 lớp.

## 13. Training Configuration — Cấu hình huấn luyện

Chưa có cấu hình huấn luyện được ghi nhận. Các thành phần chưa xác định gồm hàm mất mát, optimizer, learning rate, batch size, số epoch, seed và tỷ lệ chia train–validation.

## 14. Experiments — Thực nghiệm

Dự án chưa có kết quả chạy thực nghiệm. Phạm vi khảo sát dự kiến gồm thay đổi kiến trúc mạng hoặc siêu tham số để phân tích ảnh hưởng đến quá trình học và hiệu suất phân loại.

## 15. Evaluation — Đánh giá

Chỉ số đánh giá chính là Accuracy, được xác định bằng tỷ lệ dự đoán đúng trên tổng số mẫu đánh giá:

$$
\mathrm{Accuracy} = \frac{1}{N}\sum_{i=1}^{N}\mathbf{1}(\hat{y}_i = y_i).
$$

Trong đó, $N$ là số mẫu của tập đánh giá và $\mathbf{1}$ nhận giá trị 1 khi dự đoán trùng nhãn thực tế, ngược lại nhận giá trị 0. Hiện chưa có giá trị Accuracy thực nghiệm để báo cáo.

## 16. Visualization — Trực quan hóa

Nội dung trực quan hóa dự kiến gồm biểu đồ loss theo tiến trình huấn luyện và các ảnh đối chiếu nhãn dự đoán với nhãn thực tế. Chưa có hình ảnh kết quả trong phiên bản hiện tại.

## 17. Results and Discussion — Kết quả và thảo luận

Kết quả hiện tại giới hạn ở đặc tả bài toán và thiết kế quy trình xử lý. Do chưa có mô hình được huấn luyện và số liệu đánh giá, báo cáo chưa đưa ra nhận định về độ chính xác, khả năng hội tụ hoặc ưu thế của từng cấu hình.

## 18. Conclusion — Kết luận

Dự án đã xác định bài toán phân loại 10 lớp trên FashionMNIST và đề xuất quy trình thực hiện bằng PyTorch, bao gồm chuẩn bị dữ liệu, xây dựng mô hình, huấn luyện, đánh giá và suy luận. Việc triển khai mã nguồn và thực nghiệm là cơ sở để hoàn thiện đánh giá hiệu suất cũng như các kết luận về mô hình.

## 19. References — Tài liệu tham khảo

- Zalando Research. [Fashion-MNIST — dữ liệu gốc, ánh xạ nhãn và mã kiểm tra](https://github.com/zalandoresearch/fashion-mnist). Bản quyền © 2017 Zalando SE, [giấy phép MIT](https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE).
- Xiao, H., Rasul, K. và Vollgraf, R. (2017). [Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms](https://arxiv.org/abs/1708.07747).
- PyTorch. [Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) và [Quickstart](https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html).
- PyTorch. [Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html) và [Build the Neural Network](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html).
