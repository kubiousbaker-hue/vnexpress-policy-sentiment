# Phân tích cảm xúc của người dân đối với tin tức và chính sách của Chính phủ qua bình luận trực tuyến trên VnExpress

> Đồ án cuối kỳ môn Xử lý ngôn ngữ tự nhiên (Natural Language Processing) – Đại học Kinh tế Thành phố Hồ Chí Minh (UEH).

## 1. Giới thiệu đề tài

Đề tài nghiên cứu và xây dựng hệ thống phân tích cảm xúc của người dân thông qua các bình luận trực tuyến trên báo điện tử VnExpress, tập trung vào những bài viết liên quan đến tin tức, chính sách và các vấn đề kinh tế – xã hội.

Thông qua việc kết hợp các kỹ thuật xử lý ngôn ngữ tự nhiên, học máy và học sâu, nhóm xây dựng hệ thống có khả năng tự động phân loại bình luận tiếng Việt thành ba nhóm cảm xúc:

- **Tích cực (Positive)** – Thể hiện sự đồng tình, ủng hộ, hài lòng hoặc kỳ vọng.
- **Trung tính (Neutral)** – Cung cấp thông tin, đặt câu hỏi hoặc chưa thể hiện rõ thái độ.
- **Tiêu cực (Negative)** – Thể hiện sự phản đối, bất bình, lo ngại hoặc không hài lòng.

Kết quả nghiên cứu góp phần hỗ trợ quá trình tổng hợp, phân tích và theo dõi phản hồi của độc giả đối với các vấn đề được đề cập trên báo chí.

## 2. Mục tiêu nghiên cứu

- Thu thập và xây dựng bộ dữ liệu bình luận tiếng Việt từ VnExpress.
- Xây dựng quy trình gán nhãn và đánh giá mức độ đồng thuận giữa các bên gán nhãn.
- Tiền xử lý dữ liệu văn bản tiếng Việt và phân tích khám phá dữ liệu (EDA).
- Trích xuất đặc trưng văn bản và xây dựng các mô hình phân loại cảm xúc.
- So sánh hiệu quả giữa các mô hình học máy và học sâu trên cùng bộ đặc trưng.
- Xây dựng ứng dụng hỗ trợ phân tích cảm xúc bình luận trực tuyến.

## 3. Bộ dữ liệu

Dữ liệu được nhóm thu thập bằng Python từ các bài báo trên [VnExpress](https://vnexpress.net/).

Các thành viên trong nhóm phân chia dữ liệu để gán nhãn, đọc lại, thảo luận và thống nhất nhãn cuối cùng trước khi tiến hành thực nghiệm.

### 3.1. Thống kê dữ liệu

| Thông tin | Số lượng |
|---|---:|
| Số bài báo | 81 |
| Số bình luận thu thập ban đầu | 1.409 |
| Số bình luận sau tiền xử lý | 1.402 |
| Số nhóm chủ đề | 6 |
| Số lớp cảm xúc | 3 |

### 3.2. Phân bố nhãn cảm xúc

| Nhãn cảm xúc | Số lượng | Tỷ lệ |
|---|---:|---:|
| Tiêu cực | 571 | 40,73% |
| Trung tính | 418 | 29,81% |
| Tích cực | 413 | 29,46% |
| **Tổng cộng** | **1.402** | **100%** |

### 3.3. Đánh giá độ đồng thuận gán nhãn

Nhóm sử dụng hệ số Cohen's Kappa để đánh giá mức độ đồng thuận giữa bộ nhãn của Khánh và bộ nhãn đã được nhóm thống nhất trên cùng 300 bình luận.

| Chỉ tiêu | Kết quả |
|---|---:|
| Số bình luận đối chiếu | 300 |
| Số bình luận trùng nhãn | 282 |
| Số bình luận khác nhãn | 18 |
| Tỷ lệ đồng thuận | 94,00% |
| Cohen's Kappa | **0,9095** |

Kết quả cho thấy mức độ đồng thuận cao giữa hai bộ nhãn trên mẫu đối chiếu.

### 3.4. Phân chia dữ liệu

Dữ liệu được phân chia theo mã bài báo nhằm hạn chế rò rỉ dữ liệu giữa các tập huấn luyện, xác thực và kiểm thử.

| Tập dữ liệu | Số bài báo | Số bình luận | Tỷ lệ |
|---|---:|---:|---:|
| Train | 52 | 997 | 71,11% |
| Validation | 14 | 184 | 13,12% |
| Test | 15 | 221 | 15,76% |
| **Tổng cộng** | **81** | **1.402** | **100%** |

## 4. Quy trình thực hiện

```mermaid
flowchart TD
    A[Thu thập bình luận từ VnExpress] --> B[Gán nhãn dữ liệu]
    B --> C[Tiền xử lý dữ liệu]
    C --> D[Phân tích khám phá dữ liệu - EDA]
    D --> E[Trích xuất đặc trưng]
    E --> F[Machine Learning]
    E --> G[Deep Learning]
    F --> H[Đánh giá và so sánh mô hình]
    G --> H
    H --> I[Xây dựng ứng dụng]
```

### 4.1. Tiền xử lý dữ liệu

- Kiểm tra dữ liệu thiếu, dữ liệu trùng lặp và gần trùng lặp.
- Chuẩn hóa Unicode và ký tự đặc biệt.
- Chuẩn hóa khoảng trắng và cách viết.
- Xử lý từ viết tắt theo ngữ cảnh.
- Chuẩn hóa và bảo toàn thông tin định lượng.
- Tách từ tiếng Việt bằng Underthesea.
- Kiểm tra tính nhất quán giữa dữ liệu và nhãn.
- Kiểm tra sự trùng lặp giữa các tập Train, Validation và Test.

### 4.2. Phân tích khám phá dữ liệu (EDA)

- Phân tích phân bố các lớp cảm xúc.
- Đánh giá độ đồng thuận bằng Cohen's Kappa.
- Phân tích cảm xúc theo nhóm chủ đề và bài báo.
- Khảo sát độ dài bình luận và lượt tương tác.
- Phân tích sự xuất hiện của từ phủ định và câu hỏi.
- Trực quan hóa các từ đặc trưng bằng WordCloud.
- Kiểm tra phân bố dữ liệu giữa các tập thực nghiệm.

### 4.3. Trích xuất đặc trưng

Nhóm kết hợp các phương pháp biểu diễn văn bản sau:

- **TF-IDF** – Biểu diễn mức độ quan trọng của từ và cụm từ với Unigram và Bigram.
- **Đặc trưng ngôn ngữ** – Khai thác các dấu hiệu thể hiện sự đồng thuận, phản đối, phủ định, kỳ vọng và các biểu hiện cảm xúc khác.
- **XLM-T** – Bổ sung ba điểm cảm xúc từ mô hình ngôn ngữ đa ngữ được huấn luyện trước.

Tổng số đặc trưng đầu vào là **6.037**.

Tất cả các mô hình học máy và học sâu đều sử dụng chung ma trận đặc trưng nhằm đảm bảo tính công bằng trong quá trình so sánh.

Bộ từ vựng và trọng số IDF được học trên tập Train, sau đó áp dụng cho tập Validation và Test.

## 5. Các mô hình sử dụng

### Machine Learning

- Multinomial Naive Bayes (MNB)
- Logistic Regression (LR)
- Linear Support Vector Machine (Linear SVM)

### Deep Learning

- Multilayer Perceptron (MLP) với ba lớp ẩn.

### Các chỉ số đánh giá

- Accuracy
- Precision
- Recall
- Macro-F1
- Confusion Matrix

Nhóm sử dụng Macro-F1 trên tập Validation làm tiêu chí chính để lựa chọn mô hình.

## 6. Kết quả thực nghiệm

| Mô hình | Macro-F1 Validation | Accuracy Test | Macro-F1 Test |
|---|---:|---:|---:|
| Multinomial NB | 58,44% | 68,78% | 67,37% |
| Logistic Regression | 66,37% | 67,42% | 67,65% |
| Linear SVM | 67,54% | 68,78% | **68,79%** |
| **MLP** | **68,16%** | **69,23%** | 68,68% |

**MLP** được lựa chọn làm mô hình mặc định cho ứng dụng do đạt Macro-F1 cao nhất trên tập Validation.

Trên tập Test, MLP dự đoán chính xác 153/221 bình luận và đạt Accuracy cao nhất. Linear SVM đạt Macro-F1 cao nhất với mức chênh lệch nhỏ so với MLP.

## 7. Cấu trúc thư mục

```text
vnexpress-policy-sentiment/
│
├── app/
│   ├── app.py
│   ├── article.py
│   ├── desktop.py
│   ├── sentiment.py
│   └── index.html
│
├── data/
│   ├── comments_all.csv
│   ├── comments_all_labeled.xlsx
│   ├── comments_300_kgn.xlsx
│   ├── comments_clean.csv
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
│
├── models/
│   ├── dac_trung_tfidf.joblib
│   ├── mo_hinh_ml.joblib
│   └── mo_hinh_mlp.joblib
│
├── notebooks/
│   ├── 01_thu_thap_binh_luan.ipynb
│   ├── 02b_tien_xu_ly_binh_luan.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_trich_xuat_dac_trung.ipynb
│   ├── 05_machine_learning.ipynb
│   └── 06_deep_learning.ipynb
│
├── VnExpress NLP.exe
└── README.md
```

| Thư mục | Chức năng |
|---|---|
| [app](app/) | Mã nguồn và giao diện ứng dụng |
| [data](data/) | Dữ liệu gốc, dữ liệu gán nhãn và dữ liệu sau tiền xử lý |
| [models](models/) | Bộ trích xuất đặc trưng và các mô hình đã huấn luyện |
| [notebooks](notebooks/) | Toàn bộ quy trình thực nghiệm |

## 8. Hướng dẫn chạy mã nguồn

### 8.1. Môi trường thực nghiệm

- Hệ điều hành Windows 64-bit.
- Python 3.13.2.
- Visual Studio Code.
- Jupyter Notebook.

### 8.2. Tải mã nguồn

```bash
git clone https://github.com/kubiousbaker-hue/vnexpress-policy-sentiment.git
cd vnexpress-policy-sentiment
```

### 8.3. Cài đặt thư viện

Tạo môi trường ảo Python trên Windows.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Cài đặt các thư viện cần thiết.

```bash
pip install numpy==2.2.6 pandas==2.3.0 scipy==1.16.3
pip install scikit-learn==1.9.1 joblib==1.6.0 threadpoolctl
pip install matplotlib seaborn wordcloud
pip install requests beautifulsoup4 openpyxl xlsxwriter
pip install underthesea==9.5.0
pip install onnxruntime==1.29.0 huggingface_hub tokenizers
pip install ipykernel tornado
```

### 8.4. Thứ tự thực thi notebook

Mở thư mục dự án bằng VS Code, chọn Python Kernel tương ứng với môi trường vừa cài đặt và thực hiện **Run All** lần lượt theo thứ tự sau.

| Bước | Notebook | Nội dung |
|---|---|---|
| 01 | [Thu thập bình luận](notebooks/01_thu_thap_binh_luan.ipynb) | Thu thập và kiểm tra dữ liệu VnExpress |
| 02 | [Tiền xử lý dữ liệu](notebooks/02b_tien_xu_ly_binh_luan.ipynb) | Làm sạch, chuẩn hóa và phân chia dữ liệu |
| 03 | [Phân tích EDA](notebooks/03_eda.ipynb) | Thống kê, trực quan hóa và đánh giá Kappa |
| 04 | [Trích xuất đặc trưng](notebooks/04_trich_xuat_dac_trung.ipynb) | Xây dựng ma trận đặc trưng |
| 05 | [Machine Learning](notebooks/05_machine_learning.ipynb) | Huấn luyện và đánh giá ba mô hình học máy |
| 06 | [Deep Learning](notebooks/06_deep_learning.ipynb) | Huấn luyện MLP và so sánh bốn mô hình |

**Lưu ý**

- Dữ liệu đã được thu thập và lưu sẵn trong thư mục `data/`.
- Notebook 01 mặc định tải thử một bài báo và đối chiếu với dữ liệu gốc.
- Notebook 04 cần kết nối Internet trong lần đầu tải mô hình XLM-T.
- Khi thay đổi dữ liệu hoặc đặc trưng, cần chạy lại các notebook liên quan theo đúng thứ tự.

## 9. Ứng dụng phân tích cảm xúc VnExpress

Nhóm xây dựng ứng dụng nhằm hỗ trợ người dùng khai thác các mô hình đã huấn luyện thông qua giao diện trực quan.

### 9.1. Phân tích bài báo

- Nhập đường dẫn bài báo VnExpress.
- Tự động thu thập bình luận công khai.
- Dự đoán cảm xúc của từng bình luận.
- Thống kê số lượng và tỷ lệ các lớp cảm xúc.
- Lọc bình luận theo nhãn dự đoán.
- Xuất kết quả sang Excel.

### 9.2. Dự đoán bình luận

- Nhập trực tiếp một bình luận tiếng Việt.
- Lựa chọn nhóm chủ đề phù hợp.
- Dự đoán cảm xúc bằng bốn mô hình.
- So sánh kết quả dự đoán giữa các mô hình.

### 9.3. Đánh giá mô hình

- Tải lên dữ liệu định dạng CSV hoặc Excel.
- Thực hiện dự đoán trực tiếp trên tập dữ liệu.
- Hiển thị Accuracy, Precision, Recall và Macro-F1.
- Trực quan hóa ma trận nhầm lẫn.
- Xem chi tiết các trường hợp dự đoán sai.
- So sánh hiệu suất giữa các mô hình.

Có thể sử dụng [test.csv](data/test.csv) để kiểm tra lại kết quả thực nghiệm.

### 9.4. Khởi chạy ứng dụng

**Cách 1. Chạy trực tiếp bằng file EXE**

[Tải ứng dụng VnExpress NLP cho Windows](https://media.githubusercontent.com/media/kubiousbaker-hue/vnexpress-policy-sentiment/main/VnExpress%20NLP.exe)

Sau khi tải xuống, mở `VnExpress NLP.exe` và đợi ứng dụng tự động khởi chạy trên trình duyệt. Người dùng không cần cài đặt Python hoặc các thư viện bổ sung.

**Cách 2. Chạy bằng Python**

Sau khi cài đặt thư viện và thực hiện các notebook cần thiết, chạy lệnh sau tại thư mục gốc của dự án.

```bash
python app/app.py
```

Truy cập địa chỉ:

http://127.0.0.1:8501

## 10. Hạn chế và hướng phát triển

### Hạn chế

- Quy mô dữ liệu còn hạn chế so với sự đa dạng của ngôn ngữ tự nhiên.
- Một số bình luận chứa ý nghĩa mỉa mai, hàm ý hoặc nhiều sắc thái cảm xúc.
- Các mô hình vẫn gặp khó khăn khi phân biệt bình luận trung tính và tiêu cực.
- Mô hình MLP có dấu hiệu quá khớp trên tập huấn luyện.
- Dữ liệu phản ánh ý kiến của những độc giả tham gia bình luận trên VnExpress và chưa đại diện cho toàn bộ người dân.

### Hướng phát triển

- Mở rộng quy mô dữ liệu và phạm vi chủ đề.
- Hoàn thiện tiêu chí gán nhãn và tăng số lượng mẫu đối chiếu.
- Nghiên cứu khả năng khai thác ngữ cảnh giữa bài báo và bình luận.
- Thử nghiệm các mô hình ngôn ngữ chuyên biệt cho tiếng Việt.
- Phát triển hệ thống theo dõi xu hướng cảm xúc theo thời gian.

## 11. Thành viên thực hiện

| STT | Họ và tên | MSSV |
|:---:|---|---|
| 1 | Trần Quốc Tú | 31241025754 |
| 2 | Trần Nhựt Hào | 31241020009 |
| 3 | Trần Nam Khánh | 31241025136 |
| 4 | Nguyễn Đạt Phúc | 31241027187 |

---

**Đại học Kinh tế Thành phố Hồ Chí Minh (UEH)**  
**Khoa Công nghệ Thông tin Kinh doanh**  
**Học phần Xử lý ngôn ngữ tự nhiên (NLP)**  
**Giảng viên hướng dẫn: TS. Đặng Ngọc Hoàng Thành**
