# Dự đoán Bệnh Tiểu Đường bằng K-Nearest Neighbors (KNN)

Dự án này ứng dụng thuật toán Học máy **K-Nearest Neighbors (KNN)** bằng thư viện `scikit-learn` trong Python để dự đoán khả năng mắc bệnh tiểu đường của bệnh nhân dựa trên các chỉ số y tế.

## 1. Giới thiệu Bộ dữ liệu (Dataset)
Bộ dữ liệu được sử dụng là **Pima Indians Diabetes Database** (tệp `diabetes.csv` đi kèm).
Mục tiêu của tập dữ liệu này là chẩn đoán xem một bệnh nhân có bị bệnh tiểu đường hay không, dựa trên các phép đo chẩn đoán nhất định có trong tập dữ liệu.

* **Số lượng mẫu:** 768 bệnh nhân.
* **Số lượng đặc trưng (Features):** 8 cột (Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age).
* **Biến mục tiêu (Target/Label):** Cột `Outcome` (0: Không mắc bệnh, 1: Có mắc bệnh).

## 2. Các công nghệ và thư viện sử dụng
Dự án được triển khai trên nền tảng Jupyter Notebook (Google Colab) với các thư viện phổ biến:
* **Numpy & Pandas:** Xử lý và thao tác dữ liệu dạng bảng.
* **Matplotlib:** Trực quan hóa dữ liệu (vẽ biểu đồ).
* **Scikit-learn (sklearn):** Xây dựng mô hình Machine Learning, chia tập dữ liệu và đánh giá hiệu suất.

## 3. Quy trình thực hiện (Pipeline)
1. **Tải và Khám phá dữ liệu:** Đọc file CSV bằng Pandas, kiểm tra cấu trúc (shape) và các giá trị mẫu.
2. **Chia tập dữ liệu (Train/Test Split):** * Dữ liệu được chia thành tập huấn luyện (Train) và tập kiểm thử (Test) với tỷ lệ `test_size=0.4`.
   * Sử dụng tham số `stratify=y` để đảm bảo tỷ lệ lớp 0 và 1 trong tập Train/Test đồng đều như dữ liệu gốc.
3. **Xây dựng mô hình KNN cơ bản:**
   * Thử nghiệm huấn luyện mô hình với các giá trị $K$ từ 1 đến 8.
   * Vẽ biểu đồ so sánh `Training Accuracy` và `Testing Accuracy` để tìm giá trị $K$ phù hợp nhất, tránh tình trạng Overfitting hoặc Underfitting.
   * Kết quả: $K=7$ cho độ chính xác cao nhất trên tập Test ở bước kiểm tra thủ công.
4. **Đánh giá mô hình (Evaluation):**
   * Sử dụng Ma trận nhầm lẫn (**Confusion Matrix**) để xem chi tiết số lượng dự đoán đúng/sai (True Positives, False Positives...).
   * In Báo cáo phân loại (**Classification Report**) để xem các chỉ số Precision, Recall, và F1-score.
   * Vẽ Đường cong **ROC** và tính diện tích dưới đường cong (**AUC**) đạt ~`0.734`.
5. **Tinh chỉnh Siêu tham số (Hyperparameter Tuning):**
   * Áp dụng kỹ thuật **GridSearchCV** kết hợp với 5-Fold Cross Validation.
   * Thử nghiệm tự động các giá trị $K$ từ 1 đến 49.
   * **Kết quả cuối cùng:** Thuật toán tìm ra $K=14$ là giá trị tối ưu nhất, mang lại độ chính xác trung bình (Best Score) là **~75.78%**.

## 4. Cách chạy dự án
1. Clone repository này về máy của bạn.
2. Đảm bảo bạn đã cài đặt Python và các thư viện yêu cầu (`pip install numpy pandas matplotlib scikit-learn`).
3. Mở file `knn_for_classification_using_scikit_learn.ipynb` bằng Jupyter Notebook hoặc tải lên Google Colab.
4. Chạy tuần tự các cell code để xem kết quả. (Lưu ý: Sửa lại đường dẫn đọc file `diabetes.csv` cho phù hợp với môi trường của bạn).

---
*Dự án tham khảo từ cộng đồng Kaggle.*
