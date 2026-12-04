# Kế hoạch Chi tiết Quy trình Huấn luyện Mô hình AI

Huấn luyện một mô hình trí tuệ nhân tạo không đơn thuần là hoạt động viết mã nguồn, mà là một vòng đời phức tạp đòi hỏi tư duy hệ thống và thử nghiệm liên tục. Như nội dung phân tích trong tài liệu về huấn luyện mô hình AI từ cơ bản đến nâng cao của Mì AI, quy trình này không vận hành theo một đường thẳng tắp từ điểm đầu đến điểm cuối, mà là một vòng lặp liên tục nhằm cân bằng giữa chuẩn bị dữ liệu, lựa chọn thuật toán, theo dõi, chẩn đoán và khắc phục sự cố. Bản kế hoạch này được thiết kế như một lộ trình thực thi theo từng giai đoạn, giúp người làm kỹ thuật nắm vững các khái niệm nền tảng để chủ động chẩn đoán, gỡ rối và tối ưu hóa hiệu suất mô hình thay vì trông chờ vào may mắn.

---

## 1. Giai đoạn 1: Thiết kế Phân chia Dữ liệu và Bảo vệ Tính Khách quan

Nền tảng dữ liệu vững chắc là điều kiện tiên quyết để toàn bộ quá trình huấn luyện phía sau có thể kiểm soát được. Trước khi đưa dữ liệu vào bất kỳ thuật toán học lặp nào, dữ liệu cần được tổ chức tách biệt thành các tập có chức năng riêng biệt nhằm phục vụ đồng thời hai mục tiêu: cho phép mô hình học, tinh chỉnh cấu hình và đảm bảo phép đo cuối cùng phản ánh đúng năng lực thực tế.

### 1.1. Phân tách Ba Tập Dữ liệu và Tư duy Linh hoạt về Tỉ lệ

Theo chuẩn mực được trình bày trong tài liệu nguồn, dữ liệu thường được chia thành ba tập riêng biệt gồm Training, Validation và Test. Một điểm quan trọng mà tài liệu nhấn mạnh là không nên áp dụng một cách cứng nhắc tỉ lệ phân chia truyền thống như mốc 60-20; con số này chỉ đóng vai trò như một điểm khởi đầu tham khảo, và người thực hành cần nhìn nhận tỉ lệ phân chia một cách linh hoạt tùy theo bài toán. Bảng dưới đây hệ thống hóa vai trò cốt lõi của từng tập dữ liệu trong giai đoạn chuẩn bị này.

| Tập dữ liệu | Vai trò cốt lõi trong kế hoạch | Hoạt động thực thi trọng tâm |
| :--- | :--- | :--- |
| **Training** | Cung cấp dữ liệu để mô hình học các quy luật và cập nhật trọng số qua các vòng lặp | Huấn luyện mô hình cơ bản và đo lường lỗi huấn luyện để theo dõi khả năng tiếp thu của mô hình |
| **Validation** | Đóng vai trò "bài kiểm tra nháp" để đánh giá trung gian và điều hướng quá trình tinh chỉnh | Tinh chỉnh các siêu tham số, lựa chọn kiến trúc mô hình và quyết định thời điểm dừng huấn luyện sớm |
| **Test** | Đóng vai trò thước đo độc lập cuối cùng cho hiệu suất mô hình | Giữ tách biệt hoàn toàn trong suốt quá trình thử nghiệm để đánh giá kết quả khách quan ở bước cuối |

Việc phân định rạch ròi ba tập ngay từ đầu giúp thiết lập kỷ luật thử nghiệm cho toàn bộ các giai đoạn sau. Đặc biệt, tập Validation là nơi diễn ra các quyết định kỹ thuật quan trọng như chọn kiến trúc phù hợp hoặc xác định khi nào nên dừng quá trình huấn luyện sớm.

### 1.2. Kiểm soát Rủi ro Rò rỉ Thông tin từ Tập Validation

Mặc dù tập Validation sinh ra để phục vụ việc tinh chỉnh mô hình, việc lạm dụng nó lại tiềm ẩn một rủi ro nghiêm trọng được tài liệu cảnh báo. Nếu quá trình phát triển dựa dẫm quá nhiều vào tập Validation qua nhiều lần thử nghiệm và điều chỉnh liên tiếp, thông tin từ tập này có thể vô tình bị rò rỉ vào mô hình, làm mất đi tính đại diện khách quan ban đầu.

> Nguyên tắc bảo vệ tính toàn vẹn dữ liệu: Vai trò chính của tập Validation là hỗ trợ tinh chỉnh mô hình, nhưng toàn bộ quy trình phải đảm bảo tập Test cuối cùng luôn hoàn toàn sạch và hoàn toàn khách quan.

Khi kỷ luật phân chia dữ liệu và ranh giới bảo vệ tập Test đã được thiết lập vững chắc, kế hoạch sẽ chuyển sang giai đoạn vận hành cơ chế học lặp đi lặp lại của mô hình trên tập Training.

---

## 2. Giai đoạn 2: Thiết lập Cơ chế Học Lặp và Tối ưu hóa Gradient

Ở giai đoạn này, mô hình bắt đầu quá trình học thông qua việc xử lý dữ liệu theo từng phần nhỏ qua các lượt lặp (iteration) và cập nhật dần các tham số để giảm thiểu sai số. Việc cấu hình đúng cơ chế tối ưu hóa quyết định trực tiếp đến tốc độ hội tụ cũng như chất lượng nghiệm mà mô hình tìm được.

### 2.1. Cân bằng Batch Size giữa Tốc độ và Khả năng Thoát Tối ưu Cục bộ

Trong quá trình học lặp đi lặp lại, lựa chọn kích thước lô dữ liệu (batch size) không phải là một thiết lập tùy tiện mà là một sự đánh đổi tinh tế giữa tốc độ tính toán và chất lượng hội tụ. Tài liệu chỉ rõ hai thái cực đối lập khi lựa chọn thông số này, được tổng hợp trong bảng đối chiếu dưới đây để làm cơ sở quyết định khi thiết lập kế hoạch huấn luyện.

| Phương án Batch Size | Tác động lên tốc độ và hướng đi | Rủi ro và lợi thế tìm điểm tối ưu |
| :--- | :--- | :--- |
| **Batch size lớn** | Quá trình học diễn ra nhanh hơn; hướng đi của gradient ổn định hơn | Dễ bị mắc kẹt ở một điểm tối ưu cục bộ ("thung lũng nhỏ") chưa chắc đã là phương án tốt nhất |
| **Batch size nhỏ** | Tốn nhiều thời gian huấn luyện hơn; tạo ra nhiều nhiễu hơn trong quá trình cập nhật | Nhiễu cập nhật lại có lợi thế giúp mô hình nhảy ra khỏi các điểm tối ưu cục bộ, tăng khả năng tìm ra giải pháp tốt hơn và tổng quát hơn |

Do đó, khi lập kế hoạch cấu hình batch size, người thực hành cần cân nhắc giữa quỹ thời gian huấn luyện cho phép và nhu cầu giúp mô hình thoát khỏi các điểm tối ưu cục bộ để đạt khả năng tổng quát hóa cao hơn.

### 2.2. Vận hành Hàm Mất mát, Gradient Descent và Kiểm soát Learning Rate

Để mô hình nhận biết được mình đang dự đoán đúng hay sai và tự sửa sai qua từng bước lặp, hệ thống sử dụng hàm mất mát (loss function) nhằm đo lường lỗi, kết hợp với thuật toán gradient descent để giảm lỗi bằng cách đi xuống dốc của hàm lỗi. Trong cơ chế này, tài liệu nhấn mạnh rất nhiều đến tốc độ học (learning rate), xem việc chọn sai thông số này là gốc rễ của nhiều vấn đề phát sinh trong quá trình huấn luyện.

Learning rate quyết định độ lớn của bước nhảy mà mô hình thực hiện khi cố gắng đi xuống dốc của hàm lỗi, kéo theo các kịch bản vận hành sau:

1. **Bước nhảy quá lớn (Learning rate quá cao)**: Mô hình di chuyển quá nhanh và có thể nhảy vọt qua mất điểm đáy tối ưu, khiến quá trình giảm lỗi không hội tụ được vào điểm tốt nhất.
2. **Bước nhảy quá nhỏ (Learning rate quá thấp)**: Mô hình tiến xuống dốc rất chậm gây tốn kém thời gian, hoặc tệ hơn là bị kẹt lại ở một chỗ lõm nào đó trên đường đi mà không phải là đáy thật sự của hàm lỗi.
3. **Ứng dụng cơ chế tự động điều chỉnh**: Các nghiên cứu gần đây được tài liệu đề cập đã hướng tới những phương pháp tự động điều chỉnh learning rate nhằm giúp người huấn luyện giảm bớt gánh nặng phải dò dẫm thủ công thông số nhạy cảm này.

Ngay cả khi cơ chế học lặp và tốc độ học đã được thiết lập cẩn trọng, mô hình vẫn có thể rơi vào các trạng thái sai lệch trong quá trình dò tìm điểm tối ưu, đòi hỏi một giai đoạn theo dõi và chẩn đoán trực quan.

---

## 3. Giai đoạn 3: Theo dõi Đường cong Học tập và Chẩn đoán Bias–Variance

Trong lúc mô hình dò đường tìm điểm tối ưu, hai cái bẫy lớn nhất thường xuyên xuất hiện là underfitting và overfitting. Kế hoạch huấn luyện hiệu quả bắt buộc phải tích hợp bước theo dõi đường cong học tập (learning curves) để phát hiện sớm hai trạng thái này, từ đó hình dung rõ sự đánh đổi giữa độ lệch (bias) và phương sai (variance).

### 3.1. Đọc vị Đường cong Học tập (Learning Curves)

Đường cong học tập cung cấp góc nhìn trực quan về diễn biến sai số trên cả tập Training và tập Validation theo tiến trình huấn luyện. Dựa vào hình thái của hai đường lỗi này, người thực hành có thể chẩn đoán chính xác vấn đề gốc rễ của mô hình theo ma trận dưới đây.

| Hiện tượng trên Learning Curves | Chẩn đoán trạng thái | Nguyên nhân bản chất theo tài liệu |
| :--- | :--- | :--- |
| Lỗi trên cả tập Training và tập Validation đều **cao** và có xu hướng **đi ngang** | **Underfitting** (High Bias) | Mô hình quá đơn giản nên không học nổi các quy luật trong dữ liệu |
| Lỗi trên tập Training **rất thấp**, nhưng lỗi trên tập Validation **bắt đầu tăng lên**, tạo ra **khoảng cách lớn** giữa hai đường | **Overfitting** (High Variance) | Mô hình quá phức tạp nên đã học thuộc luôn cả nhiễu có trong dữ liệu Training |

Việc đối chiếu liên tục biểu đồ đường cong học tập với ma trận chẩn đoán này giúp loại bỏ phỏng đoán cảm tính khi mô hình đạt kết quả kém. Nếu đường cong phản ánh trạng thái Underfitting do mô hình quá đơn giản, người thực hành cần rà soát lại kiến trúc hoặc tốc độ học trước khi đi tiếp; ngược lại, nếu phát hiện Overfitting, kế hoạch cần chuyển ngay sang các biện pháp kiểm soát ở Giai đoạn 4.

### 3.2. Tìm Điểm Cân bằng Độ lệch – Phương sai

Bản chất của quá trình theo dõi và điều chỉnh trong giai đoạn này là đi tìm điểm cân bằng tốt nhất giữa hai thái cực: độ lệch cao (high bias) khi mô hình quá đơn giản và phương sai cao (high variance) khi mô hình quá phức tạp. Khi phát hiện mô hình đang nghiêng về thái cực overfitting — tức là học quá sâu vào nhiễu của dữ liệu huấn luyện — kế hoạch cần kích hoạt các kỹ thuật kiểm soát độ phức tạp của trọng số ở giai đoạn tiếp theo.

---

## 4. Giai đoạn 4: Kiểm soát Overfitting bằng Kỹ thuật Regularization

Khi đường cong học tập chỉ ra dấu hiệu overfitting với khoảng cách ngày càng nới rộng giữa lỗi Training và lỗi Validation, các kỹ thuật regularization được áp dụng để kiềm chế sự phức tạp của mô hình. Hai phương pháp trọng tâm được tài liệu phân tích rõ cơ chế khác biệt là L1 và L2.

### 4.1. Lựa chọn giữa L1 (Lasso) để Lọc Đặc trưng và L2 (Ridge) để Giảm Trọng số

Mặc dù cùng hướng tới mục tiêu chống overfitting, L1 và L2 tác động lên trọng số của mô hình theo hai cách hoàn toàn khác nhau. Bảng so sánh dưới đây làm rõ cơ chế hoạt động và điều kiện áp dụng tương ứng của từng kỹ thuật để đưa vào kế hoạch xử lý sự cố.

| Kỹ thuật Regularization | Cơ chế tác động lên trọng số | Hiệu quả thực tế và điều kiện ưu tiên sử dụng |
| :--- | :--- | :--- |
| **L1 (Lasso)** | Có xu hướng đưa trọng số của những đặc trưng được đánh giá là không quan trọng về hẳn giá trị 0 | Hoạt động như cơ chế tự động chọn lọc đặc trưng, giúp làm gọn mô hình; rất hữu ích khi nghi ngờ dữ liệu chứa nhiều thông tin thừa, không liên quan |
| **L2 (Ridge)** | Không loại bỏ hẳn đặc trưng nào mà chỉ làm giảm độ lớn của tất cả các trọng số xuống | Giữ lại hầu hết các đặc trưng nhưng giảm bớt ảnh hưởng của chúng lên đầu ra của mô hình |

Việc lựa chọn giữa L1 hay L2 trong kế hoạch không mang tính cố định mà phụ thuộc trực tiếp vào đặc điểm của tập dữ liệu đang xử lý cũng như hình thái mô hình mà người thiết kế mong muốn đạt được. Sau khi đã có một mô hình cơ bản ổn định và kiểm soát được xu hướng overfitting, quy trình bước vào giai đoạn tinh chỉnh các siêu tham số để tối ưu hóa hiệu suất.

---

## 5. Giai đoạn 5: Tinh chỉnh Siêu tham số và Tối ưu Tài nguyên Tính toán

Bước tinh chỉnh siêu tham số (hyperparameter tuning) đóng vai trò như lần tinh chỉnh hoàn thiện sau khi đã xây dựng được mô hình cơ bản. Các đối tượng chính cần đưa vào phạm vi tinh chỉnh bao gồm tốc độ học (learning rate), kích thước lô (batch size) và các tham số regularization.

### 5.1. Chiến lược Tìm kiếm: Grid Search và Random Search

Để tìm ra bộ siêu tham số mang lại hiệu suất tốt nhất trên tập Validation mà không làm cạn kiệt nguồn lực tính toán, kế hoạch cần lựa chọn phương pháp tìm kiếm phù hợp. Tài liệu đối chiếu trực tiếp hai chiến lược phổ biến là Grid Search và Random Search với những ưu, nhược điểm rõ rệt như sau.

| Phương pháp tìm kiếm | Cách thức vận hành | Đánh giá hiệu quả thực tế |
| :--- | :--- | :--- |
| **Grid Search** | Thử nghiệm toàn bộ tất cả các tổ hợp siêu tham số có thể có | Mang tính toàn diện nhưng tiêu tốn tài nguyên tính toán cực kỳ lớn, đặc biệt khi số lượng siêu tham số tăng lên |
| **Random Search** | Thử nghiệm các tổ hợp siêu tham số một cách ngẫu nhiên | Được các nguồn nghiên cứu ủng hộ hơn trong thực tế vì thường tìm ra bộ tham số tốt hoặc gần tốt nhanh hơn rất nhiều |

Lý do cốt lõi khiến Random Search vượt trội hơn về mặt hiệu quả thực tế nằm ở đặc tính phân bố tác động của siêu tham số: thông thường chỉ có một vài siêu tham số thực sự ảnh hưởng lớn nhất đến kết quả cuối cùng, do đó việc dò ngẫu nhiên giúp tiếp cận vùng tham số tối ưu nhanh hơn thay vì lãng phí tài nguyên quét toàn bộ không gian tổ hợp như Grid Search. Kết quả tinh chỉnh ở giai đoạn này sẽ khép lại một chu kỳ lặp và quyết định xem mô hình đã sẵn sàng để kiểm chứng độc lập trên tập Test sạch hay cần quay lại điều chỉnh dữ liệu hoặc kiến trúc.

---

## 6. Quy trình Vận hành Vòng lặp và Câu hỏi Mở về Tự động hóa (AutoML)

Vì huấn luyện mô hình AI là một vòng lặp liên tục thay vì một quy trình tuyến tính một chiều, giá trị thực tiễn của bản kế hoạch nằm ở khả năng kết nối các giai đoạn trên thành một chu trình kiểm soát khép kín.

### 6.1. Checklist Kiểm soát Toàn Vòng đời Huấn luyện

Để đảm bảo quy trình không bị chệch hướng hoặc bỏ sót các bước chẩn đoán quan trọng, người thực hành cần tuân thủ trình tự vận hành lặp lại dưới đây trong mỗi chu kỳ thử nghiệm:

1. **Chuẩn bị và phân tách dữ liệu**: Chia dữ liệu thành ba tập Training, Validation và Test với tỉ lệ linh hoạt phù hợp thay vì rập khuôn mốc 60-20; thiết lập hàng rào bảo vệ để tập Test hoàn toàn sạch.
2. **Thiết lập thông số học lặp**: Khởi tạo mô hình cơ bản với batch size cân bằng giữa tốc độ học và khả năng thoát tối ưu cục bộ, cùng với learning rate hợp lý hoặc áp dụng cơ chế tự động điều chỉnh learning rate.
3. **Huấn luyện và giám sát đường cong học tập**: Theo dõi song song lỗi Training và lỗi Validation qua learning curves để nhận diện sớm dấu hiệu underfitting (hai đường đều cao và đi ngang) hoặc overfitting (lỗi Training rất thấp trong khi lỗi Validation tăng lên tạo khoảng cách lớn).
4. **Can thiệp cân bằng Bias–Variance**: Nếu gặp overfitting, áp dụng L1 (Lasso) để tự động loại bỏ đặc trưng thừa làm gọn mô hình hoặc L2 (Ridge) để giảm độ lớn toàn bộ trọng số, tùy thuộc vào tính chất dữ liệu.
5. **Tinh chỉnh siêu tham số**: Sử dụng tập Validation để tinh chỉnh learning rate, batch size và tham số regularization, ưu tiên chiến lược Random Search để tiết kiệm tài nguyên tính toán mà vẫn nhanh chóng đạt bộ tham số tốt.
6. **Kiểm soát rò rỉ và lặp lại**: Đảm bảo không lạm dụng Validation dẫn đến rò rỉ thông tin; chỉ đưa mô hình đi đánh giá cuối cùng trên tập Test khách quan khi các vòng lặp chẩn đoán và tinh chỉnh đã đạt điểm cân bằng mong muốn.

### 6.2. Vai trò Chuyên gia trước Xu hướng Học máy Tự động

Toàn bộ chu trình từ thiết kế dữ liệu, đọc hiểu gradient descent, phân tích learning curves đến lựa chọn regularization và tinh chỉnh siêu tham số cho thấy quá trình huấn luyện AI đòi hỏi rất nhiều kinh nghiệm và sự thử nghiệm liên tục. Điều này cũng đặt ra một câu hỏi mở mang tính định hướng được tài liệu gợi ý để người làm kỹ thuật cùng suy ngẫm: liệu trong tương lai, các hệ thống học máy tự động (AutoML) có thể thay thế hoàn toàn con người trong quy trình phức tạp này hay không, hay sự hiểu biết sâu sắc về nền tảng cùng khả năng tinh chỉnh của chuyên gia vẫn luôn là yếu tố then chốt để đạt được kết quả tối ưu nhất.
