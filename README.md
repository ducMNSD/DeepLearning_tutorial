# DL_Tutorial
It contains the dataset and code for deep learning tutorial in my website: https://nttuan8.com/gioi-thieu-ve-deep-learning/

## Notebook cho từng bài (dành cho người mới học)

Notebook bám theo sách *Deep Learning cơ bản* (bản 2, 2020, Nguyễn Thanh Tuấn). Mỗi thư mục `L*` có 2 notebook:

- **Bài giảng** `L<số>_<chủ_đề>.ipynb`: lý thuyết tóm tắt theo chương sách, code tách thành từng bước có giải thích.
- **Bài tập** `L<số>_bai_tap.ipynb`: đề bài và code khung soạn sẵn. Học viên điền vào chỗ `# YOUR CODE HERE`, sau đó chạy ô **Kiểm tra** ngay bên dưới để tự chấm.

Lời giải của mọi bài nằm chung trong [Loi_giai_bai_tap.ipynb](Loi_giai_bai_tap.ipynb) ở thư mục gốc. Nên tự làm bài tập trước rồi mới xem lời giải. File code gốc (`.py`, `.ipynb` cũ) giữ nguyên.

| Bài | Chủ đề | Chương sách | Bài giảng | Bài tập | Dữ liệu và cách chạy |
|---|---|---|---|---|---|
| L1 | Linear regression | 3 | [L1_linear_regression](L1/L1_linear_regression.ipynb) | [L1_bai_tap](L1/L1_bai_tap.ipynb) | Có sẵn trong repo. Bài giảng đã kèm output. |
| L2 | Logistic regression | 4 | [L2_logistic_regression](L2/L2_logistic_regression.ipynb) | [L2_bai_tap](L2/L2_bai_tap.ipynb) | Có sẵn trong repo. Bài giảng đã kèm output. |
| L3 | Neural network | 5 | [L3_neural_network](L3/L3_neural_network.ipynb) | [L3_bai_tap](L3/L3_bai_tap.ipynb) | Không cần dữ liệu. Bài giảng đã kèm output. |
| L4 | Backpropagation | 6 | [L4_backpropagation](L4/L4_backpropagation.ipynb) | [L4_bai_tap](L4/L4_bai_tap.ipynb) | Có sẵn trong repo. Bài giảng đã kèm output. |
| L5 | Giới thiệu về xử lý ảnh | 7 | [L5_xu_ly_anh](L5/L5_xu_ly_anh.ipynb) | [L5_bai_tap](L5/L5_bai_tap.ipynb) | Dùng ảnh mẫu của matplotlib. Bài giảng đã kèm output. |
| L6 | Convolutional neural network | 8 | [L6_cnn](L6/L6_cnn.ipynb) | [L6_bai_tap](L6/L6_bai_tap.ipynb) | Keras tự tải weights VGG16 (khoảng 58 MB). Bài giảng đã kèm output. |
| L7 | Keras và phân loại ảnh MNIST | 9 | [L7_keras_mnist](L7/L7_keras_mnist.ipynb) | [L7_bai_tap](L7/L7_bai_tap.ipynb) | Keras tự tải MNIST. Nên chạy trên GPU (Colab). |
| L8 | Ứng dụng CNN cho ô tô tự lái | 10 | [L8_o_to_tu_lai](L8/L8_o_to_tu_lai.ipynb) | [L8_bai_tap](L8/L8_bai_tap.ipynb) | Cần dữ liệu thu từ Udacity simulator (xem mục 0 trong notebook). |
| L9 | Transfer learning và data augmentation | 11 | [L9_transfer_learning](L9/L9_transfer_learning.ipynb) | [L9_bai_tap](L9/L9_bai_tap.ipynb) | Giải nén `dataset.zip` có sẵn. Nên chạy trên GPU. |
| L10 | Các kỹ thuật cơ bản trong deep learning | 12 | [L10_ky_thuat_co_ban](L10/L10_ky_thuat_co_ban.ipynb) | [L10_bai_tap](L10/L10_bai_tap.ipynb) | Dữ liệu tổng hợp và MNIST. Bài giảng đã kèm output. |
| L11 | Object detection với Faster R-CNN (đọc thêm: phát hiện biển số xe, chương 14) | 13 | [L11_object_detection](L11/L11_object_detection.ipynb) | [L11_bai_tap](L11/L11_bai_tap.ipynb) | Phần chạy thử model đã train sẵn cần PyTorch/torchvision. Bài giảng đã kèm output. |
| L12 | Image segmentation với U-Net | 15 | [L12_unet_segmentation](L12/L12_unet_segmentation.ipynb) | [L12_bai_tap](L12/L12_bai_tap.ipynb) | Notebook tự tải dữ liệu membrane (khoảng 35 MB). Nên chạy trên GPU. |
| L13 | Recurrent neural network | 16 | [L13_rnn](L13/L13_rnn.ipynb) | [L13_bai_tap](L13/L13_bai_tap.ipynb) | Dữ liệu tổng hợp. Bài giảng đã kèm output. |
| L14 | Long short term memory (LSTM) | 17 | [L14_lstm](L14/L14_lstm.ipynb) | [L14_bai_tap](L14/L14_bai_tap.ipynb) | Dữ liệu tổng hợp. Bài giảng đã kèm output. |
| L15 | Image captioning | 18 | [L15_image_captioning](L15/L15_image_captioning.ipynb) | [L15_bai_tap](L15/L15_bai_tap.ipynb) | Cần Flickr8k (khoảng 1,1 GB) và GloVe (khoảng 822 MB). Nên chạy trên GPU. |

**Môi trường**

- Code trong notebook đã cập nhật cho TensorFlow 2.16+ / Keras 3. Code gốc viết cho Keras 2 cũ.
- Chỗ nào khác code gốc đều có ghi chú "⚠️ Khác code gốc" trong notebook.
- Các bài L6, L10, L11, L13, L14 không có code gốc trong repo. Code của các bài này viết mới theo nội dung sách.
- Cài thư viện: `pip install numpy pandas matplotlib scikit-learn opencv-python scikit-image tensorflow`. Riêng L11 cần thêm `pip install torch torchvision` cho phần chạy thử model; L15 cần thêm `nltk` cho bài tập tính BLEU.
- Notebook lời giải phải được mở từ thư mục gốc của repo. Mỗi mục trong đó tự chuyển vào thư mục của bài tương ứng.

**Thứ tự học đề xuất:** L1 → L15 theo số thứ tự.
