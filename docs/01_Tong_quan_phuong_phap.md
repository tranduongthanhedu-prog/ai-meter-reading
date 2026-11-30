# TÀI LIỆU TỔNG QUAN PHƯƠNG PHÁP
**Đề tài:** AI đọc chỉ số đồng hồ điện nước  
**Sinh viên thực hiện:** Trần Thanh Dương — **MSSV:** 234821  
**Đơn vị:** Khoa Công nghệ Thông tin, Trường Đại học Nam Cần Thơ  

---

## 1. Tổng quan bài toán đọc chỉ số đồng hồ từ hình ảnh

Bài toán tự động đọc chỉ số đồng hồ điện và đồng hồ nước từ hình ảnh thuộc nhóm bài toán Thị giác máy tính (Computer Vision) kết hợp Nhận dạng ký tự quang học (OCR). Trong điều kiện thực tế, ảnh chụp đồng hồ thường gặp các thách thức như: ánh sáng yếu, phản chiếu lóa trên mặt kính, góc chụp bị nghiêng, nền xung quanh phức tạp, chữ số đồng hồ cơ đang quay nửa chừng hoặc nhiễu từ các ký tự không phải chỉ số (số serial, năm sản xuất, đơn vị `kWh`, `m³`).

Trong phạm vi đề tài cá nhân 8 tuần, hệ thống tập trung giải quyết bài toán cho **hai nhóm đồng hồ phổ biến** có dãy chữ số hiển thị nằm ngang rõ ràng:
1. **Đồng hồ nước cơ học dạng dãy số (bánh xe số):** gồm phần nguyên (chữ số đen) và phần thập phân (chữ số đỏ, nếu có).
2. **Đồng hồ điện (công tơ điện cơ 1 pha và công tơ điện tử màn hình LCD):** hiển thị trực tiếp dãy chỉ số tiêu thụ (`kWh`) trên một dòng chính.

Hiện nay, các nghiên cứu giải quyết bài toán này theo hai hướng tiếp cận chính:
* **Hướng 1 (1 giai đoạn – End-to-End Digit Detection):** Dùng một mô hình phát hiện đối tượng để định vị và phân loại trực tiếp từng chữ số `0–9`, sau đó sắp xếp theo tọa độ ngang để ghép thành chuỗi (ví dụ: Martinelli và cộng sự, 2023 dùng YOLOv5s). Nhược điểm là tốn nhiều công sức gán nhãn từng chữ số riêng lẻ.
* **Hướng 2 (2 giai đoạn – Region Detection + OCR):** Phát hiện khung vùng hiển thị chỉ số trước, cắt và tiền xử lý vùng ảnh đó, rồi đưa vào mô hình OCR để đọc toàn bộ chuỗi chữ số (ví dụ: Syahfahlevi và cộng sự, 2026 kết hợp YOLOv8 và PP-OCRv4). Đây là hướng tiếp cận linh hoạt, tiết kiệm thời gian gán nhãn và phù hợp với tiến độ đề tài.

---

## 2. Khảo sát các phương pháp xử lý ảnh và phát hiện vùng chỉ số

### 2.1. Xử lý ảnh truyền thống (OpenCV)
* **Nguyên lý:** Sử dụng các thuật toán lọc nhiễu, chuyển ảnh xám, cân bằng sáng (CLAHE), phân ngưỡng (Thresholding), phát hiện biên (Canny) và tìm đường viền (Contour) để khoanh vùng chữ số.
* **Ưu điểm:** Rất nhẹ, tốc độ xử lý nhanh trên CPU, không cần dữ liệu huấn luyện hay GPU.
* **Hạn chế:** Rất dễ thất bại khi ảnh chụp có ánh sáng thay đổi, mặt kính bị lóa hoặc nền đồng hồ nhiều chi tiết nhiễu. Do đó, OpenCV phù hợp nhất ở vai trò **tiền xử lý** (cắt vùng, lọc nhiễu, căn chỉnh góc nghiêng *deskew*) sau khi mô hình học sâu đã định vị được vùng chỉ số.

### 2.2. Mạng nơ-ron tích chập 2 giai đoạn (Faster R-CNN)
* **Nguyên lý:** Giai đoạn 1 sinh ra các vùng đề xuất (Region Proposal Network), giai đoạn 2 phân loại đối tượng và tinh chỉnh khung bao.
* **Ưu điểm:** Độ chính xác định vị cao (được khảo sát trong nghiên cứu của Liang và cộng sự, 2022).
* **Hạn chế:** Kiến trúc nặng, tốc độ suy luận chậm, khó đáp ứng mượt mà khi tích hợp triển khai demo Web trên máy cá nhân.

### 2.3. Mô hình phát hiện 1 giai đoạn họ YOLO (YOLOv5, YOLOv8, YOLO26n)
* **Nguyên lý:** Dự đoán trực tiếp tọa độ khung bao (Bounding Box) và nhãn lớp trong một lượt truyền thẳng duy nhất qua mạng nơ-ron.
* **Ưu điểm:** Cân bằng tốt giữa tốc độ và độ chính xác; đặc biệt phiên bản nano (**YOLO26n**) thông qua thư viện **Ultralytics (PyTorch)** có kích thước gọn nhẹ, dễ huấn luyện trên Kaggle Notebook GPU và chạy suy luận nhanh trên Backend FastAPI.
* **Hạn chế:** Khung chữ nhật ngang (Horizontal Bounding Box) có thể cắt dính phần nền thừa nếu ảnh bị chụp quá nghiêng — cần kết hợp thêm bước căn chỉnh góc bằng OpenCV.

### 2.4. Kiến trúc Vision Transformer (ViT, Swin Transformer, TrOCR)
* **Nguyên lý:** Chia ảnh thành các mảnh nhỏ (patches) và dùng cơ chế Self-Attention để nắm bắt ngữ cảnh toàn cục của hình ảnh.
* **Ưu điểm:** Khả năng tổng quát hóa và hiểu ngữ cảnh rất mạnh trên các tập dữ liệu lớn.
* **Hạn chế:** Đòi hỏi tập dữ liệu huấn luyện rất lớn và tài nguyên GPU cao; dễ bị quá khớp (overfitting) khi huấn luyện trên tập ảnh vừa và nhỏ trong phạm vi 8 tuần.

---

## 3. Khảo sát các phương pháp nhận dạng ký tự (OCR) và hậu xử lý

* **Tesseract OCR:** Công cụ mã nguồn mở cổ điển, chạy nhẹ trên CPU nhưng chủ yếu tối ưu cho văn bản scan phẳng; độ chính xác giảm mạnh với ảnh chụp đồng hồ ngoài thực tế có nền tối, lóa sáng hoặc hơi nghiêng.
* **EasyOCR:** Hỗ trợ nhiều ngôn ngữ và dễ cài đặt trên PyTorch, nhưng tốc độ suy luận trên CPU tương đối chậm và đôi khi kém ổn định với chuỗi số bị sát nhau.
* **PaddleOCR (nền tảng PaddlePaddle):** Bộ công cụ OCR hiện đại (gồm phát hiện chữ, phân loại hướng và nhận dạng chuỗi), đạt độ chính xác cao trên ảnh cảnh tự nhiên (được minh chứng trong nghiên cứu của Syahfahlevi và cộng sự, 2026), đồng thời hỗ trợ chạy ổn định trên CPU khi tích hợp Web Backend.
* **Hậu xử lý (Regex & Logic nghiệp vụ):** Vì OCR vẫn có thể đọc lẫn số serial, đơn vị `kWh`/`m³` hoặc nhầm lẫn khi chữ số cơ quay nửa chừng, cần bổ sung:
  * Biểu thức chính quy (**Regex**) lọc định dạng kết hợp logic xử lý **phần thập phân** theo từng loại đồng hồ (không xóa máy móc mọi ký tự không phải số).
  * **Cơ chế cảnh báo kết quả không chắc chắn** dựa trên *confidence score* của OCR và tính hợp lệ của chuỗi số để nhắc người dùng kiểm tra lại.

---

## 4. Bảng so sánh tổng hợp các phương pháp

| Nhóm phương pháp | Đại diện tiêu biểu | Ưu điểm | Hạn chế với bài toán đồng hồ điện nước | Quyết định áp dụng |
| :--- | :--- | :--- | :--- | :--- |
| **Xử lý ảnh truyền thống** | OpenCV (CLAHE, Denoise, Deskew) | Rất nhẹ, không cần GPU, không cần gán nhãn | Dễ hỏng khi lóa sáng, thiếu sáng, nền phức tạp | **Chọn làm tiền xử lý** (cắt vùng, lọc nhiễu, căn chỉnh góc) |
| **CNN 2 giai đoạn** | Faster R-CNN | Độ chính xác định vị cao | Chậm, nặng, khó chạy mượt trên CPU khi demo Web | Không chọn |
| **CNN 1 giai đoạn (YOLO)** | YOLOv5, YOLOv8, **YOLO26n** | Nhanh, nhẹ (bản nano), dễ huấn luyện trên Kaggle GPU với Ultralytics | Khung ngang dễ dính nền nếu ảnh chụp quá nghiêng | **Chọn YOLO26n** để phát hiện vùng hiển thị chỉ số |
| **Vision Transformer** | ViT, Swin Transformer, TrOCR | Mạnh về ngữ cảnh toàn cục trên dữ liệu lớn | Cần tập dữ liệu lớn và GPU mạnh, dễ overfit với tập ảnh nhỏ | Không chọn (để hướng phát triển) |
| **Công cụ OCR** | Tesseract, EasyOCR, **PaddleOCR** | **PaddleOCR** mạnh với ảnh cảnh tự nhiên, hỗ trợ chạy CPU ổn định | Có thể đọc nhầm số serial, đơn vị hoặc chữ số cơ đang quay | **Chọn PaddleOCR** kết hợp Regex, xử lý phần thập phân và cảnh báo độ tin cậy |

---

## 5. Đề xuất phương pháp và quy trình cho đề tài

Từ phân tích trên, đề tài lựa chọn kiến trúc **2 giai đoạn (YOLO26n + OpenCV + PaddleOCR + Hậu xử lý)** tích hợp vào ứng dụng Web (**FastAPI + ReactJS + PostgreSQL/SQLAlchemy**), với luồng xử lý thống nhất 9 bước:

1. Người dùng tải ảnh đồng hồ điện/nước lên giao diện Web (ReactJS).
2. Backend (FastAPI) kiểm tra định dạng (`JPEG`/`PNG`) và dung lượng tệp ảnh.
3. **YOLO26n (Ultralytics/PyTorch)** phát hiện vùng hiển thị chỉ số. Nếu không phát hiện được (ảnh mờ nặng, thiếu sáng hoặc không có đồng hồ), hệ thống **dừng luồng AI**, ghi nhận trạng thái thất bại và trả thông báo yêu cầu tải lại ảnh rõ hơn.
4. **OpenCV** cắt vùng chỉ số, lọc nhiễu và căn chỉnh góc nghiêng (*deskew*).
5. **PaddleOCR (PaddlePaddle)** (dự kiến chạy CPU khi tích hợp Backend nhằm đơn giản hóa môi trường và hạn chế xung đột CUDA) nhận dạng dãy chữ số.
6. **Regex và logic hậu xử lý** lọc chuỗi đúng định dạng, xử lý phần thập phân, loại bỏ ký tự nhiễu và kích hoạt **cảnh báo không chắc chắn** nếu *confidence score* thấp hoặc chữ số không rõ.
7. Backend lưu tệp ảnh tĩnh và lưu đường dẫn ảnh, kết quả, trạng thái cảnh báo vào **PostgreSQL** qua **SQLAlchemy**.
8. Backend trả kết quả phản hồi về giao diện qua **REST API**.
9. Frontend hiển thị ảnh đã xử lý, chỉ số nhận dạng (kèm cảnh báo nếu có) và cập nhật lịch sử.

### Bộ chỉ số đánh giá dự kiến
* **Phát hiện vùng (YOLO26n):** `Precision`, `Recall`, `mAP@50`, `mAP@50-95`.
* **Nhận dạng chuỗi (PaddleOCR):** `Character Error Rate (CER)` và `Exact Match Accuracy`.
* **Toàn quy trình:** `End-to-End Reading Accuracy` (tính trên toàn bộ tập kiểm thử độc lập, bao gồm cả ảnh YOLO không phát hiện được) và thời gian xử lý trung bình mỗi ảnh.

---

## 6. Tài liệu tham khảo chính
1. Liang et al. (2022). *Research on water meter reading recognition based on deep learning*. Scientific Reports. DOI: `https://doi.org/10.1038/s41598-022-17255-3`
2. Hong et al. (2021). *Image-Based Automatic Watermeter Reading under Challenging Environments*. Sensors. DOI: `https://doi.org/10.3390/s21020434`
3. Martinelli, Mercaldo & Santone (2023). *Water Meter Reading for Smart Grid Monitoring*. Sensors. DOI: `https://doi.org/10.3390/s23010075`
4. Li et al. (2024). *Reading Recognition Method of Mechanical Water Meter Based on Convolutional Neural Network in Natural Scenes*. JACIII. DOI: `https://doi.org/10.20965/jaciii.2024.p0206`
5. Syahfahlevi, Sudianto & Sa’adah (2026). *Enhancing Water Meter Digit Recognition Using YOLO-OCR*. ETASR. DOI: `https://doi.org/10.48084/etasr.17291`
6. Tài liệu kỹ thuật chính thức: Ultralytics (`docs.ultralytics.com`), PyTorch (`pytorch.org/docs`), OpenCV (`docs.opencv.org`), PaddleOCR (`paddleocr.ai`), FastAPI (`fastapi.tiangolo.com`), React (`react.dev`), PostgreSQL (`postgresql.org/docs`).