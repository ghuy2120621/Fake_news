# Phát hiện tin giả

## Demo và kiểm thử ngoài tập Kaggle

Demo **Bàn đọc tin** dùng Random Forest đã huấn luyện. Mở địa chỉ Streamlit in ra rồi bấm **Thử bài mẫu** để xem kết quả ngay, hoặc dán một bài báo tiếng Anh và bấm **Phân tích bài báo**.

```powershell
python -m pip install -r requirements-demo.txt
python -m streamlit run demo.py --server.address 127.0.0.1
```

Để lặp lại kiểm thử LIAR, tải bản ZIP vào `data/` rồi chạy script đánh giá. Kết quả được lưu trong `outputs/liar/`.

```powershell
curl.exe -fL https://www.cs.ucsb.edu/~william/data/liar_dataset.zip -o data/liar_dataset.zip
python evaluate_liar.py
```

Đề tài phân loại bài báo tiếng Anh theo nhãn `Real = 0` và `Fake = 1` trong bộ *Fake News Detection* của vishakhdapat. [Nguồn Kaggle](https://www.kaggle.com/datasets/vishakhdapat/fake-news-detection)

## Chạy thực nghiệm

Dùng Python 3.12. Tại thư mục dự án, cài thư viện rồi chạy tiền xử lý và hai mô hình TF-IDF. Bản ZIP đã tải nằm tại `data/kaggle.zip`. Hai lệnh tạo thư mục và tải tệp chỉ cần dùng nếu thiếu bản ZIP.

```powershell
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force data
curl.exe -fL https://www.kaggle.com/api/v1/datasets/download/vishakhdapat/fake-news-detection -o data/kaggle.zip
python prepare.py
python train.py --jobs 2
```

Nếu đã giải nén, dùng `python prepare.py --data data/fake_and_real_news.csv`. Mở [notebook EDA](notebooks/EDA.ipynb) để xem bảng thống kê và biểu đồ. [Báo cáo thực nghiệm](BAO_CAO.md) trình bày phương pháp và kết quả.

### Fine-tune DistilBERT trên GPU Colab

Mở [notebook DistilBERT trên Colab](notebooks/DistilBERT_Colab.ipynb) bằng cách tải notebook lên Colab, chọn GPU và chạy các ô theo thứ tự. Ở ô tải tệp, chọn [gói distilbert_colab.zip](outputs/distilbert_colab.zip) chứa mã nguồn và ba tập dữ liệu đã chia. Ô cuối tải về chỉ số, nhật ký và ma trận nhầm lẫn. Notebook chạy cấu hình đầy đủ trên 6.903 bài train.

Để tải trọng số và tokenizer từ phiên Colab còn hoạt động, chạy thêm ô sau. Tệp kết quả đánh giá được tải ở ô trước.

```python
from google.colab import files
from shutil import make_archive

checkpoint = "/content/fake_news/outputs/distilbert"
files.download(make_archive("/content/distilbert_full_model", "zip", checkpoint))
```

Đưa thư mục dự án lên Colab, gồm mã nguồn và bản ZIP gốc hoặc ba tệp `*_light.csv` đã chia trong `outputs/`. Chọn GPU trong cấu hình phiên Colab. Dùng `%cd` để chuyển vào thư mục dự án trước khi chạy các lệnh sau.

```python
%pip install -r requirements-bert.txt
# Chạy prepare.py nếu outputs/ chưa có ba tệp *_light.csv.
!python prepare.py
!python train_bert.py
```

Cấu hình mặc định dùng DistilBERT tiếng Anh, learning rate 2e-5, batch 16, 3 epoch và tối đa 256 token. Checkpoint được chọn theo F1 macro validation. Nếu bộ nhớ GPU hạn chế, có thể chạy `!python train_bert.py --batch-size 8`. Nhật ký `outputs/bert_history.csv` có loss huấn luyện và validation theo epoch. [DistilBERT model card](https://huggingface.co/distilbert/distilbert-base-uncased)

Để lặp lại thử nghiệm CPU, dùng `python train_bert.py --train-limit 256 --epochs 1 --max-length 64`. Có thể thêm `--model data/distilbert-base-uncased` để chạy với trọng số đã tải tại máy này.

### Word2Vec + Logistic Regression

Sau bước tiền xử lý, chạy hai lệnh sau. Word2Vec học trên train, vector của một bài là trung bình các vector từ có trong từ vựng và `C` được chọn theo F1 macro validation.

```powershell
python -m pip install -r requirements-word2vec.txt
python train_word2vec.py
```

Script lưu vector từ vào `outputs/word2vec.kv`, mô hình vào `outputs/word2vec_lr.joblib`, ma trận đặc trưng vào `outputs/word2vec_matrices.npz` và chỉ số vào các tệp `word2vec_lr_*_metrics.csv`.

## Tệp kết quả

| Tệp trong `outputs/` | Nội dung |
|---|---|
| `schema.csv`, `raw_summary.csv`, `eda_by_class.csv`, `cleaning.csv`, `split_counts.csv` | Thống kê dữ liệu, Reuters và kết quả làm sạch |
| `{train,validation,test}_{strong,light}.csv` | Hai phiên bản tiền xử lý dùng cùng mã bài và cách chia |
| `distribution.png`, `top_words.png` | Biểu đồ EDA |
| `{lr,rf}.joblib`, `{lr,rf}_tfidf.joblib` | Pipeline đã huấn luyện và vectorizer |
| `{lr,rf}_{train,validation,test}_tfidf.npz` | Ma trận thưa, thứ tự hàng giống CSV tương ứng |
| `{lr,rf}_grid.csv`, `{lr,rf}_terms.csv` | Thử nghiệm 5-fold CV và trọng số đặc trưng |
| `{lr,rf}_{validation,test}_{metrics,classes,errors}.csv`, `bert_test_{metrics,classes,errors}.csv` | Điểm tổng hợp, chỉ số theo lớp và lỗi |
| `{lr,rf}_{validation,test}_confusion.png`, `bert_test_confusion.png` | Ma trận nhầm lẫn |
| `reuters_ablation.csv` | Kiểm tra tác động của dấu nguồn trên validation |
| `caption_rates.csv`, `caption_ablation.csv` | Tần suất các cụm ghi công ảnh trên train và tác động khi che trên validation |
| `distilbert/`, `bert_parameters.json`, `bert_tokenizer.csv` | Trọng số, tokenizer và cấu hình sau khi chạy DistilBERT |

Mọi mô hình dùng tập test sau khi chốt cấu hình. CSV văn bản và dữ liệu Kaggle nằm ngoài Git.
