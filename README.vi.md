# Tối ưu hóa cận kề có phép chiếu và kiểm chứng số cho phản ví dụ Witsenhausen

[English](README.md) · [Français](README.fr.md) · [Nederlands](README.nl.md) · **Tiếng Việt**

Kim-Phuc Tran · **Bài báo đang được phản biện**

[Mở sổ tay kiểm tra trên Google Colab](https://colab.research.google.com/github/kimphuctran/witsenhausen-projected-proximal/blob/master/diagnostics.ipynb)

## Nhiễu Gauss liên tục

**Đã chứng nhận cực tiểu địa phương nghiêm ngặt trên phân hoạch cố định**

Hộp tham số của phép tính cũ với 61 nút không chứa điểm dừng nào của hàm mục tiêu khi dùng nhiễu liên tục. Trong hộp đó, thành phần thứ hai của gradient luôn nhỏ hơn −0,00036. Giải phương trình gradient bằng 0 rồi kiểm tra một hộp mới cho thấy hộp mới chứa đúng một điểm dừng. Đó là cực tiểu địa phương nghiêm ngặt với chi phí nằm trong khoảng từ **0,171455977308331 đến 0,171455977308335**. Thí nghiệm giữ nguyên cách phân hoạch 201 trạng thái và thay đổi ba mức tái tạo dương.

Xem [suy dẫn và phạm vi kết quả](CONTINUOUS.md), [mã tái lập phép tính](code/certify_continuous.py) và [bản ghi các khoảng đã kiểm chứng](data/continuous_certificate.json). Trong sổ tay, màu đỏ đánh dấu nội dung đã sửa. Phần cuối chạy phép tính số học khoảng trên máy cá nhân hoặc trên Colab.

## Vì sao hành động có thể truyền thông tin?

Bộ điều khiển thứ nhất quan sát trạng thái x và chịu chi phí cho tác động u. Bộ điều khiển thứ hai chỉ quan sát y = x + u + nhiễu rồi ước lượng trạng thái mới x + u. Như vậy, tác động đầu tiên vừa làm thay đổi trạng thái vật lý vừa thay đổi thông tin mà bộ điều khiển thứ hai nhận được. Cả hai phải cân bằng chi phí điều khiển với chi phí do ước lượng sai.

Xét hai trạng thái 1,8 và 2,2. Đưa cả hai về 2 tốn chi phí nhưng giúp bộ điều khiển thứ hai khỏi phải phân biệt chúng. Nếu các nhóm khác cũng được đưa về những mức đủ xa nhau, bộ điều khiển thứ hai thường có thể nhận ra mức đích dù có nhiễu. Quy tắc tỷ lệ chỉ nhân khoảng cách giữa các trạng thái với cùng một hệ số. Trong một số điều kiện, chính sách phi tuyến dạng bậc thang có thể tốt hơn mọi chính sách tuyến tính. Tuy nhiên, khoảng cách giữa các mức càng lớn thì tác động cần thiết cũng càng lớn. Lợi ích phụ thuộc vào nhiễu, phân phối trạng thái và trọng số trong hàm chi phí.

### Có thể khảo sát sự đánh đổi này ở đâu?

| Bối cảnh | Thông tin mà hành động có thể truyền | Cách đánh giá |
|---|---|---|
| Điều khiển qua mạng và IoT | Cơ cấu chấp hành tại chỗ có thể đưa một đại lượng vật lý về những mức mà cảm biến ở xa phân biệt được. Lượng tử hóa thông điệp theo cách thông thường sử dụng một kênh truyền tường minh riêng. | So sánh chi phí điều khiển và sai số ở khâu sau với cùng ngân sách truyền thông. |
| Robot, thiết bị bay không người lái và xe tự hành | Khi liên lạc vô tuyến bị hạn chế, một chuyển động dễ quan sát có thể báo trước ý định rẽ cho thành viên khác trong nhóm. | Trong mô phỏng, so sánh mức độ dễ nhận biết ý định, độ trễ và năng lượng với cùng ràng buộc an toàn. |
| Học tăng cường đa tác nhân | Chính sách mà tác nhân đầu tiên học được có thể tạo ra các cụm để tác nhân thứ hai nhận diện từ quan sát có nhiễu. | So sánh với một cặp chính sách tuyến tính đã tối ưu. Gây nhiễu quan sát để kiểm tra xem lợi ích phối hợp có mất đi không. |
| Kinh tế học và thiết kế cơ chế | Cam kết năng lực cung ứng có chi phí có thể tiết lộ thông tin riêng cho nhà cung cấp đang quyết định sản lượng. | Nêu riêng các động cơ khuyến khích và niềm tin của từng bên. Các bên có thể có mục tiêu xung đột, trong khi hai bộ điều khiển cùng tối ưu một mục tiêu. |

### Đóng góp của nghiên cứu

Dạng bậc thang trong nghiệm số có thể phụ thuộc vào cách xấp xỉ tích phân theo nhiễu. Trong sổ tay, hãy thay đổi bậc của công thức cầu phương và giữ nguyên phân hoạch. So sánh phần dư của công thức hữu hạn với gradient của bài toán liên tục trước khi kết luận một nghiệm là điểm dừng. Chứng nhận chỉ xác minh một tính chất địa phương trong họ hữu hạn đã nêu. Kết quả chưa chứng minh chiến lược truyền tin tối ưu toàn cục hay dự báo mức tiết kiệm trong những ứng dụng trên.

Về sự khác biệt giữa truyền thông tin qua hệ vật lý và gửi một thông điệp riêng, xem P. Grover và A. Sahai, [Implicit and explicit communication in decentralized control](https://arxiv.org/abs/1010.4854).

## Tái lập chứng nhận cho nhiễu liên tục

Từ thư mục gốc của kho mã, dùng Python 3.12 và chạy các lệnh sau.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/certify_continuous.py
python -m unittest discover -s tests -v
```

Lệnh đầu tiên sau khi cài đặt tính lại các khoảng bao và ghi vào `results/continuous_certificate.json`. Các phép thử tính đạo hàm độc lập theo một biểu diễn dùng tọa độ nhiễu, đối chiếu kết quả đã lưu và kiểm tra điều kiện bác bỏ.

## Tái lập phép tính hữu hạn ban đầu

```bash
python code/witsenhausen_complete_certified_solver.py
python verify.py
```

Chương trình đọc nhãn các khối từ `data/staircase_controller.csv`. Thiết lập mặc định dùng 61 nút và hộp có bán kính `1e-7`. Các phép kiểm tra đối chiếu tệp vừa tạo `results/certificate.json` với `data/certificate.json`, xác minh ảnh của toán tử Krawczyk nằm hoàn toàn trong phần trong của hộp và kiểm tra cận dưới của ma trận Jacobi đối xứng. Tệp `data/gauss_hermite_rule.csv` lưu các nút và trọng số cầu phương kèm biểu diễn thập lục phân.

## Kiểm tra chi phí của bộ điều khiển đã lưu

```bash
python code/witsenhausen_validated_quadrature.py data/staircase_controller.csv --truncation 12 --target-width 2e-6
```

Phép tính riêng này dùng cầu phương theo khoảng và cận trên cho phần đuôi phân phối Gauss. Thời gian chạy có thể dài hơn nhiều so với khi lập chứng nhận hữu hạn. Hãy so sánh khoảng tổng chi phí được in ra với khoảng bao chi phí liên tục trong `data/certificate.json`.

Tệp gốc `data/certificate.json` lưu phép tính ban đầu. Phép tính độc lập với độ chính xác 144 bit kiểm tra lại công thức cầu phương cố định và xét riêng gradient liên tục. Cả hai kết quả đều chưa chứng minh được tính tối ưu toàn cục.
