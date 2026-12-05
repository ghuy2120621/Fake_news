# Báo cáo đề tài phát hiện tin giả

## 1. Bài toán

Thực nghiệm phân loại văn bản tin tức tiếng Anh thành hai lớp `Real` và `Fake` dựa trên nhãn trong bộ dữ liệu Kaggle. Hệ thống có thể hỗ trợ sàng lọc bài cần xem xét. Xác minh một tuyên bố cụ thể vẫn cần đối chiếu bằng chứng.

## 2. Cơ sở lý thuyết

| Phương pháp | Vai trò trong đề tài |
|---|---|
| TF-IDF | Biểu diễn bài bằng vector thưa của các cụm từ. Trọng số tăng khi cụm xuất hiện nhiều trong bài và giảm khi cụm phổ biến trên cả tập huấn luyện. |
| Word embedding | Biểu diễn từ bằng vector dày. Thực nghiệm dùng trung bình vector Word2Vec cho Logistic Regression và embedding theo ngữ cảnh cho DistilBERT. Phép lấy trung bình làm mất trật tự từ. |
| Logistic Regression | Học tổ hợp tuyến tính của trọng số TF-IDF để ước lượng xác suất lớp Fake. Hệ số dương đẩy dự đoán về phía Fake. |
| Random Forest | Tổng hợp dự đoán từ các cây quyết định học trên mẫu bootstrap và tập con đặc trưng được xét ở mỗi nút. |
| DistilBERT | Tokenizer tách bài thành các đơn vị WordPiece. Bộ mã hóa Transformer tạo biểu diễn theo ngữ cảnh và được fine-tune cùng đầu phân loại. |

Accuracy là tỷ lệ dự đoán đúng. Với Fake là lớp dương, Precision đo tỷ lệ tin giả trong các bài bị gắn cờ, còn Recall đo tỷ lệ tin giả được phát hiện. F1 là trung bình điều hòa của Precision và Recall. Trung bình macro cho hai lớp trọng số bằng nhau. ROC-AUC đo khả năng xếp hạng hai lớp theo điểm dự đoán trên mọi ngưỡng.

## 3. Dữ liệu và EDA

Tệp `fake_and_real_news.csv` có 9.900 dòng và hai cột dạng chuỗi `Text`, `label`. Không có giá trị thiếu. Có 35 dòng trùng hoàn toàn trước chuẩn hóa. [Nguồn Kaggle](https://www.kaggle.com/datasets/vishakhdapat/fake-news-detection)

| Nhãn | Số bài | Số từ trung bình | Bài chứa Reuters |
|---|---:|---:|---:|
| Fake | 5.000 | 449,15 | 47 (0,94%) |
| Real | 4.900 | 396,13 | 4.895 (99,90%) |

Chênh lệch tần suất Reuters cho thấy dấu nguồn có thể dự đoán nhãn ngay cả khi bỏ qua thông tin mà bài trình bày. Các từ như `trump` và `president` xuất hiện thường xuyên ở cả hai lớp, cho thấy dữ liệu tập trung vào tin chính trị Mỹ. Biểu đồ từ phổ biến và phân bố theo lớp có trong [notebook EDA](notebooks/EDA.ipynb).

## 4. Phương pháp

Tiền xử lý nhẹ chuẩn hóa Unicode và khoảng trắng, bỏ URL, email, HTML và dấu nguồn Reuters, đồng thời giữ từ dừng và dấu câu cho tokenizer. Tiền xử lý mạnh chuyển chữ thường, giữ token chữ cái tiếng Anh, loại stop words bằng danh sách scikit-learn, giữ một số từ phủ định và dùng Snowball stemming của NLTK. Sau chuẩn hóa, lọc theo nội dung xử lý mạnh để tránh đưa cùng biểu diễn vào nhiều tập. Có 38 mẫu trùng bị loại và không có nhóm trùng với nhãn mâu thuẫn.

| Tập | Fake | Real | Tổng |
|---|---:|---:|---:|
| Train | 3.500 | 3.403 | 6.903 |
| Validation | 750 | 729 | 1.479 |
| Test | 750 | 730 | 1.480 |

Hai cách tiền xử lý dùng cùng mã bài, chia stratified 70/15/15 với seed 42. Với TF-IDF, `min_df=3`. So sánh 5.000 và 10.000 đặc trưng, unigram và unigram kết hợp bigram. Logistic Regression tìm `C` và penalty L1/L2 bằng 5-fold stratified CV, tối ưu F1 macro. Random Forest dùng cấu hình TF-IDF chọn từ CV của Logistic Regression và tìm ba tham số `n_estimators`, `max_depth`, `min_samples_leaf`. Hai mô hình dùng `class_weight="balanced"`. TF-IDF được fit bên trong từng fold, sau đó fit lại trên train đầy đủ.

Thực nghiệm Word2Vec dùng skip-gram, vector 100 chiều, cửa sổ 5 từ, `min_count=3` và 10 epoch trên văn bản đã xử lý mạnh của 6.903 bài train. Vector của bài là trung bình các vector từ có trong từ vựng. Logistic Regression chọn `C` trong ba giá trị 0,1, 1 và 10 theo F1 macro validation.

Quy trình DistilBERT trên GPU mặc định dùng 3 epoch, learning rate 2e-5, batch size 16 và giới hạn 256 token. Chọn checkpoint theo F1 macro validation, theo dõi train loss và validation loss. Hai lớp gần cân bằng nên quy trình dùng cross-entropy mặc định. Trong thử nghiệm CPU, DistilBERT dùng 256 bài chọn stratified từ train, 1 epoch, batch 16 và tối đa 64 token. Validation và test giữ nguyên số mẫu. [DistilBERT model card](https://huggingface.co/distilbert/distilbert-base-uncased)

## 5. Kết quả thực nghiệm

### Chọn đặc trưng TF-IDF

F1 macro trung bình 5 fold dưới đây là điểm CV tốt nhất của Logistic Regression tại mỗi cấu hình TF-IDF.

| Số đặc trưng tối đa | Unigram | Unigram và bigram |
|---:|---:|---:|
| 5.000 | 99,45% | 99,58% |
| 10.000 | 99,49% | 99,55% |

Logistic Regression chọn 5.000 đặc trưng với unigram và bigram, `C=8` và penalty L1. Thêm bigram làm điểm tăng nhẹ ở cả hai mốc. Với unigram và bigram, tăng giới hạn từ 5.000 lên 10.000 làm điểm CV giảm nhẹ. [Lưới Logistic Regression](outputs/lr_grid.csv)

Random Forest chọn 200 cây, chiều sâu không giới hạn và tối thiểu một mẫu ở lá. F1 macro validation của LR và RF lần lượt là 99,73% và 99,80%. [Lưới Random Forest](outputs/rf_grid.csv)

### Kết quả trên 1.480 bài test

| Mô hình | Accuracy | Precision macro | Recall macro | F1 macro | ROC-AUC | Thời gian huấn luyện |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression + TF-IDF | 99,46% | 99,46% | 99,47% | 99,46% | 0,99990 | 326,9 giây |
| Random Forest + TF-IDF | 99,86% | 99,86% | 99,87% | 99,86% | 0,99996 | 404,1 giây |
| Logistic Regression + Word2Vec | 99,46% | 99,46% | 99,46% | 99,46% | 0,99988 | 289,3 giây |
| DistilBERT, thử nghiệm CPU | 90,20% | 90,90% | 90,12% | 90,15% | 0,97852 | 128,5 giây |
| DistilBERT, Colab GPU đầy đủ | 99,86% | 99,86% | 99,87% | 99,86% | 1,00000 | 151,4 giây |

Lượt DistilBERT trên Colab dùng 6.903 bài train, 3 epoch, tối đa 256 token và FP16. F1 macro validation đạt 100% ở cả ba epoch, trong khi validation loss giảm từ 0,001147 xuống 0,000156. Trên test, Precision Fake đạt 100% và Recall Fake đạt 99,73%. Thời gian GPU được ghi riêng vì các pipeline TF-IDF chạy trên CPU và có tìm kiếm 5-fold. [Nhật ký Colab](outputs/distilbert_full/bert_history.csv) · [Chỉ số theo lớp](outputs/distilbert_full/bert_test_classes.csv)

Thời gian của hai pipeline TF-IDF gồm toàn bộ tìm kiếm 5-fold và bước fit lại trên 6.903 bài train. Thời gian của DistilBERT gồm một epoch trên 256 bài và một lượt validation. Khác biệt về số mẫu train và giới hạn token cần được tính đến khi đọc bảng. F1 macro validation của DistilBERT là 89,79% với train loss 0,6406 và validation loss 0,5902. Lượt chạy một epoch chỉ cung cấp một mốc loss để tham khảo. [Bảng tổng hợp CSV](outputs/comparison_test.csv) · [Nhật ký DistilBERT](outputs/bert_history.csv)

Trong bốn lượt chạy đầu bảng, Precision Fake lần lượt là 100%, 100%, 99,73% và 85,88%. Recall Fake lần lượt là 98,93%, 99,73%, 99,20% và 96,53%. [Chỉ số lớp của LR](outputs/lr_test_classes.csv) · [Chỉ số lớp của RF](outputs/rf_test_classes.csv) · [Chỉ số lớp của Word2Vec](outputs/word2vec_lr_test_classes.csv) · [Chỉ số lớp của DistilBERT CPU](outputs/bert_test_classes.csv)

Word2Vec + Logistic Regression chọn `C=10`, đạt F1 macro validation 98,85%. Mỗi bài test có ít nhất một từ trong từ vựng học từ train. Lượt chạy gồm huấn luyện Word2Vec và thử ba giá trị `C`. Hai mô hình Logistic Regression cùng đạt 99,46% accuracy trên test, với các mẫu dự đoán sai khác nhau. [Tham số Word2Vec + LR](outputs/word2vec_grid.csv) · [Lỗi Word2Vec + LR](outputs/word2vec_lr_test_errors.csv)

| Mô hình | Real → Real | Real → Fake | Fake → Real | Fake → Fake |
|---|---:|---:|---:|---:|
| Logistic Regression | 730 | 0 | 8 | 742 |
| Random Forest | 730 | 0 | 2 | 748 |
| Logistic Regression + Word2Vec | 728 | 2 | 6 | 744 |
| DistilBERT, thử nghiệm CPU | 611 | 119 | 26 | 724 |
| DistilBERT, Colab GPU đầy đủ | 730 | 0 | 2 | 748 |

[Ma trận nhầm lẫn LR](outputs/lr_test_confusion.png) · [Ma trận nhầm lẫn RF](outputs/rf_test_confusion.png) · [Ma trận nhầm lẫn DistilBERT](outputs/bert_test_confusion.png)

### Kiểm tra dấu hiệu nguồn và định dạng

Khi giữ dấu nguồn Reuters trên cả train và validation, F1 macro LR đạt 99,86%. Nếu mô hình này gặp validation đã bỏ Reuters, điểm còn 98,51%. Khi bỏ Reuters trên cả train và validation, điểm là 99,73%. Cả hai lượt huấn luyện dùng cùng tham số LR để đo ảnh hưởng của bước tiền xử lý. [Thử nghiệm Reuters](outputs/reuters_ablation.csv)

Các đặc trưng được LR gán trọng số Fake lớn nhất gồm `featur imag`, `getti` và `imag`. Trong tập train, các cụm *featured image(s)*, *Getty* và *screen capture(s)* lần lượt xuất hiện trong 83,17%, 62,86% và 11,34% bài Fake. Cả ba cụm vắng mặt trong các bài Real của tập train. [Hệ số Logistic Regression](outputs/lr_terms.csv) · [Tần suất cụm ghi công ảnh](outputs/caption_rates.csv)

Random Forest cũng xếp `imag` và `featur imag` cao nhất theo mức giảm độ hỗn tạp, lần lượt khoảng 0,081 và 0,078. Các đặc trưng này có thể cùng xuất phát từ một dòng ghi công ảnh, nên trọng số của chúng cần được đọc cùng kết quả che cụm. [Feature importance của Random Forest](outputs/rf_terms.csv)

| Cấu hình chẩn đoán | F1 macro validation |
|---|---:|
| Giữ ba cụm ghi công ảnh | 99,73% |
| Chỉ che ba cụm ở validation | 90,61% |
| Huấn luyện lại sau khi che ở train, rồi đánh giá trên validation đã che | 98,58% |

Khi chỉ che ở validation, F1 macro giảm 9,12 điểm phần trăm. Huấn luyện lại trên văn bản đã che thu hồi phần lớn mức giảm. Mô hình vẫn có thể học các dấu hiệu gián tiếp về nguồn, chủ đề hoặc văn phong. Thí nghiệm che cụm dùng riêng train và validation. Các tham số LR được giữ cố định. [Kết quả ablation](outputs/caption_ablation.csv)

### Phân tích lỗi

Hai lỗi của RF cũng nằm trong tám lỗi của LR. Bài 1751 nói về cờ cầu vồng ở khu phố của Mike Pence, dài 353 từ. RF cho xác suất Fake 0,495, sát ngưỡng 0,5. Bài 5841 về điều tra xâm nhập hệ thống bầu cử Mỹ dài 390 từ. Mô hình LR gán xác suất Fake 0,025 dù nhãn Kaggle là Fake. Cách trình bày như một tin tường thuật có thể góp phần vào dự đoán này. Hai mẫu đều dài hàng trăm từ nên độ dài ngắn khó giải thích hai lỗi chung. Xác định nhãn nhiễu hay phân biệt giữa nội dung thật, diễn giải sai và châm biếm cần kiểm chứng từng tuyên bố bằng nguồn độc lập. [Lỗi LR](outputs/lr_test_errors.csv) · [Lỗi RF](outputs/rf_test_errors.csv)

DistilBERT gắn cờ nhầm 119 bài Real và bỏ sót 26 bài Fake. Lỗi tập trung nhiều hơn ở hướng gắn cờ nhầm. Giới hạn 64 token làm mô hình chỉ nhận phần đầu của nhiều bài dài. Để đánh giá tác động của việc cắt ngắn, cần so sánh các giới hạn token trên validation với cùng tập train. [Lỗi DistilBERT](outputs/bert_test_errors.csv)

## 6. Kết luận và hạn chế

Random Forest có Recall Fake cao hơn Logistic Regression trên tập test nội bộ. Với mục tiêu giảm số bài giả bị bỏ sót trên dữ liệu tương tự, kết quả này ủng hộ RF. LR phù hợp khi cần giải thích dự đoán thông qua hệ số cụm từ. Mức chênh lệch giữa hai mô hình chỉ tương ứng sáu bài trên tập test.

DistilBERT GPU và Random Forest cùng đạt F1 macro 99,86%, cùng bỏ sót hai bài Fake và không gắn cờ nhầm bài Real nào. Hai bài DistilBERT bỏ sót có mã 3118 và 7753. Hai bài Random Forest bỏ sót có mã 1751 và 5841. AUC 1,000 của DistilBERT phản ánh thứ tự điểm trên tập test, trong khi hai bài Fake vẫn nằm dưới ngưỡng phân lớp. Các kết quả này mô tả hiệu năng trên bản chia nội bộ Kaggle. [Lỗi DistilBERT GPU](outputs/distilbert_full/bert_test_errors.csv) · [Ma trận nhầm lẫn DistilBERT GPU](outputs/distilbert_full/bert_test_confusion.png)

Mẫu train và test được chia ngẫu nhiên từ cùng bộ bài tiếng Anh. Khử trùng theo văn bản chuẩn hóa có thể để sót bài gần trùng hoặc nhiều bài về cùng sự kiện. Tần suất Reuters và ghi công ảnh cho thấy sự phụ thuộc mạnh vào nguồn. Cần một bộ kiểm thử khác nhà xuất bản, thời điểm và chủ đề để đo khả năng tổng quát. Xác suất dự đoán phản ánh mức tin cậy phân loại theo dữ liệu huấn luyện. Việc kiểm chứng độ xác thực cần thêm bằng chứng ngoài văn bản.

## 7. Kiểm thử ngoài bộ Kaggle và demo

LIAR gồm các phát biểu ngắn tiếng Anh đã được PolitiFact kiểm chứng. Thử nghiệm lấy phần test chính thức và quy đổi `true` thành Real, `false` và `pants-fire` thành Fake. Ba mức trung gian được loại. Còn 553 phát biểu, gồm 211 Real và 342 Fake. Không có văn bản trùng chính xác với train Kaggle sau chuẩn hóa. Hai pipeline TF-IDF được dùng nguyên trạng, không chỉnh ngưỡng hoặc huấn luyện lại trên LIAR. Phép thử đo chuyển miền đồng thời về nguồn, độ dài và cách gán nhãn. [Wang, ACL 2017](https://aclanthology.org/P17-2067/)

| Mô hình | Accuracy | Precision macro | Recall macro | F1 macro | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Luôn dự đoán Fake | 61,84% | 30,92% | 50,00% | 38,21% | 0,500 |
| Logistic Regression + TF-IDF | 40,14% | 49,42% | 49,79% | 34,68% | 0,487 |
| Random Forest + TF-IDF | 38,16% | 19,08% | 50,00% | 27,62% | 0,522 |

Cả hai mô hình có F1 macro thấp hơn mốc luôn dự đoán Fake. Random Forest gán cả 553 phát biểu vào lớp Real, bỏ sót toàn bộ 342 mẫu Fake. Kết quả này không cho phép suy rộng điểm Kaggle sang phát biểu ngắn cần kiểm chứng. DistilBERT đầy đủ chưa được kiểm thử trên LIAR vì tệp xuất từ Colab chỉ chứa kết quả đánh giá. [Kết quả LIAR](outputs/liar/comparison.csv)

Demo Streamlit nhận bài báo tiếng Anh, dùng cùng bước tiền xử lý như pipeline Random Forest và hiển thị điểm của hai lớp. Demo phục vụ minh họa mô hình trên bài báo kiểu Kaggle. [Hướng dẫn chạy demo](README.md)
