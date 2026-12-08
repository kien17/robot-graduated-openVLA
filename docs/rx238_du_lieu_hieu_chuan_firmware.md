# Phiếu dữ liệu hiệu chuẩn RX238 17 DOF

**Trạng thái: Các giá trị HOME/MIN/MAX trong cấu hình đã được xác nhận chạy
ổn định trên robot thật theo xác nhận của người dùng.** Phiếu vẫn thiếu dữ
liệu góc–xung thực đo, thông tin người/ngày đo và một số thông tin an toàn
của phần cứng; không dùng các mục chưa có dữ liệu để suy đoán.

Điền các mục còn trống và gửi lại file này để chuẩn bị dữ liệu cho firmware
Calib17. Đây là phiếu thu thập thông tin, **không phải file firmware hoặc file
cấu hình có thể nạp trực tiếp**. Các giá trị lấy từ cấu hình hoặc ảnh không
tự chứng minh đã được đo hoặc an toàn trên robot thật; phần xác nhận vận
hành ở đây dựa trên thông tin do người dùng cung cấp.

## 1. Nguồn và đơn vị

- Giá trị cấu hình bên dưới lấy từ
  [`calib_17dof.json`](../features/configs/calib_17dof.json) và
  [`rx238_geometry.json`](../models/rx238_geometry.json). Theo xác nhận của
  người dùng, cấu hình Calib17 này đã hoạt động tốt trên robot thật.
- [`robot17_calib.json`](../features/configs/calib/robot17_calib.json) là
  template, không phải bản export NVS đã xác nhận; không dùng các giới hạn
  mặc định trong file đó thay cho cấu hình đang vận hành.
- PWM tính bằng **tick**, tại 50 Hz một tick danh nghĩa là 4,8828 µs. Cần xác
  nhận tần số và cách quy đổi thực tế cho từng loại đầu ra.
- Góc trong phiếu tính bằng **độ**, góc HOME tương ứng 0° theo quy ước mô
  phỏng. Dấu góc phải theo đúng chiều dương của khớp tương ứng trong mô hình;
  không chỉ ghi thuận/ngược chiều kim đồng hồ mà thiếu hướng nhìn và trục.
- Thanh góc 0–180° trên giao diện Calib17 chỉ quy đổi tuyến tính thành tick
  150–600; đây không phải góc khớp đo so với HOME.
- Servo MG995 có Operating Motor Speed ở 4.8 V là:  0.2 sec/60 degrees
- Nguồn từ pin cấp vào là ~5V.
- Không điền các giá trị giả định vào cột đo thực. Ghi `chưa đo` nếu chưa rõ.

## 2. Bảng cấu hình đã xác nhận vận hành

`HOME/MIN/MAX` là tick từ cấu hình Calib17 đã được xác nhận hoạt động trên
robot thật. Khoảng góc là `joint_ranges_deg` trong geometry mô phỏng; không
phải các cặp góc–xung đã đo trên robot.

| Index | Tên khớp          | HOME  | MIN | MAX | Khoảng góc (°) |
|---:   |---                |---:   |---: |---: |---:            |
| 0     | ankle_roll_left   | 385   | 350 | 430 |   -20 đến 20   |
| 1     | ankle_roll_right  | 475   | 380 | 500 |   -20 đến 20   |
| 2     | ankle_pitch_left  | 335   | 155 | 515 |   -30 đến 30   |
| 3     | ankle_pitch_right | 405   | 170 | 520 |   -30 đến 30   |
| 4     | knee_pitch_left   | 275   | 115 | 515 |   -5 đến 100   |
| 5     | knee_pitch_right  | 485   | 115 | 515 |   -5 đến 100   |
| 6     | hip_pitch_left    | 465   | 205 | 515 |   -40 đến 70   |
| 7     | hip_pitch_right   | 285   | 145 | 515 |   -40 đến 70   |
| 8     |shoulder_pitch_left| 375   | 105 | 515 |   -90 đến 90   |
| 9    |shoulder_pitch_right| 460   | 150 | 600 |   -90 đến 90   |
| 10    | elbow_yaw_left    | 195   | 125 | 515 |   -90 đến 90   |
| 11    | elbow_yaw_right   | 455   | 150 | 505 |   -90 đến 90   |
| 12    | forearm_yaw_left  | 365   | 110 | 515 |   -90 đến 90   |
| 13    | forearm_yaw_right | 285   | 110 | 515 |   -90 đến 90   |
| 14    | hip_yaw_left      | 475   | 220 | 510 |   -45 đến 45   |
| 15    | hip_yaw_right     | 295   | 170 | 510 |   -45 đến 45   |
| 16    | neck_yaw          | 380   | 150 | 600 |   -60 đến 60   |

### Các điểm cần lưu ý

- Bảng trên là bộ HOME/MIN/MAX được xác nhận vận hành; các MIN/MAX ghi trong
  ảnh Calib17 cũ là bộ khác và không được trộn vào đây.
- Kênh 9 trong JSON ghi `pca9685`, nhưng firmware Calib17 và
  `config_pins.h` điều khiển vai phải trực tiếp bằng LEDC GPIO9. Giới hạn
  cứng trong firmware là 200–520 tick, trong khi MIN/MAX hiệu chuẩn là
  150–600; không mở rộng giới hạn cứng nếu chưa sửa và kiểm thử firmware.
- Trường `direction` trong JSON hiện là 1 cho mọi khớp; Calib17 xuất cố định
  giá trị này, nên không coi đây là chiều quay đã đo.
- Firmware Calib17 lưu HOME/MIN/MAX trong NVS trên ESP32; file JSON trong
  repository không tự động được nạp vào NVS. Calib17 clamp lệnh theo giới
  hạn cứng 80–720 tick (kênh 9: 200–520), không tự áp dụng MIN/MAX đã đánh
  dấu như giới hạn chuyển động.
- Giá trị `robot.height` trong geometry là 0,364 m.

## 3. Thông tin chung cần xác nhận

- Ngày đo, người đo và phiên bản robot: không có trong JSON; cần ghi bổ sung.
- File cấu hình đã xác nhận: [`calib_17dof.json`](../features/configs/calib_17dof.json).
  File export gốc từ NVS và ngày export: chưa có trong repository.
- Phiên bản firmware: Calib17 17DOF; mã nguồn không khai báo số phiên bản.
- Tư thế HOME: các tick HOME theo bảng cấu hình ở mục 2; mô tả/ảnh tư thế
  chưa có trong repository.
- Khớp chưa lắp hoặc bị giới hạn bởi dây/cơ cấu: firmware có cấu hình 17
  kênh; tình trạng cơ khí từng khớp chưa được ghi trong dữ liệu.
- Loại servo: 16 Servo MG995 và 1 Servo MG90 ở cổ theo firmware. Điện áp,
  dòng cấp và nguồn cấp thực tế: chưa được ghi.
- Đấu dây theo `config_pins.h`: PCA9685 địa chỉ `0x40`; SDA GPIO1; SCL GPIO2;
  vai phải GPIO9 (LEDC); cổ GPIO18 (LEDC). MPU6050 dùng chung bus I2C tại
  địa chỉ `0x68`.
- Chiều cao theo geometry: 364 mm; khối lượng robot đã lắp pin: chưa có dữ liệu.
- Phản hồi góc từng khớp: không có trong firmware; Calib17 chỉ điều khiển
  xung servo và không đọc encoder/chiết áp phản hồi góc.
- Giá đỡ bảo vệ và công tắc **cắt nguồn servo độc lập**: chưa có dữ liệu xác nhận.

GPIO4 trong Calib17 là đầu vào dừng do phần mềm xử lý, không phải mạch cắt
nguồn servo độc lập. Cần xác nhận cách ngắt nguồn thực tế trước khi thử.

## 4. Bảng số đo từng khớp — cần điền

Với mỗi khớp, ghi HOME đã xác nhận là 0°; hai điểm góc–xung đã đo so với
HOME, tốt nhất ở hai phía nếu cơ cấu cho phép; giới hạn an toàn đã kiểm
chứng có dự phòng; và chiều tăng xung theo dấu góc mô phỏng. Nếu chỉ đo được
một phía, ghi rõ; không ngoại suy sang phía chưa đo.

`A`, `B` là các điểm đo an toàn, **không bắt buộc là MIN/MAX**. Việc đo do
người vận hành có kinh nghiệm thực hiện, với robot cố định và nguồn servo
có thể ngắt độc lập; không tự quét đến điểm chặn cơ khí. Dừng nếu bị kẹt,
quá nóng hoặc có dấu hiệu bất thường.

HOME trong bảng dưới là giá trị cấu hình đã được xác nhận vận hành trên robot.
Các dải MIN/MAX lấy từ JSON cấu hình; theo xác nhận của người dùng, chúng đã
hoạt động tốt trên robot thật. Tuy nhiên, Calib17 không áp dụng các MIN/MAX
này làm clamp; giới hạn cứng thực thi được nêu ở mục 2. Export JSON không
chứa các cặp góc mô hình–tick đã đo, nên không suy ra A/B hay chiều góc từ
`direction` hoặc từ `joint_ranges_deg`.

| Index | Tên khớp | HOME tick (đã xác nhận) | A: góc ° / tick | B: góc ° / tick | MIN/MAX cấu hình đã vận hành | Tăng tick → góc tăng hay giảm? |
|---:|---|---:|---|---|---|---|
| 0 | ankle_roll_left | 385 | 350: +16° | 430: -42° | 350 / 430 | Góc tăng |
| 1 | ankle_roll_right | 475 | 380: +44° | 500: -19° | 380 / 500 | Góc giảm |
| 2 | ankle_pitch_left | 335 | 155: -100° | 515: +100° | 155 / 515 | Góc tăng |
| 3 | ankle_pitch_right | 405 | 170: +100° | 520: -100° | 170 / 520 | Góc giảm |
| 4 | knee_pitch_left | 275 | Chưa có trong export | Chưa có trong export | 115 / 515 | Chưa xác nhận |
| 5 | knee_pitch_right | 485 | Chưa có trong export | Chưa có trong export | 115 / 515 | Chưa xác nhận |
| 6 | hip_pitch_left | 465 | Chưa có trong export | Chưa có trong export | 205 / 515 | Chưa xác nhận |
| 7 | hip_pitch_right | 285 | Chưa có trong export | Chưa có trong export | 145 / 515 | Chưa xác nhận |
| 8 | shoulder_pitch_left | 375 | 105: +160° | 515: -110° | 105 / 515 | Giảm góc |
| 9 | shoulder_pitch_right | 375 | 105: +160° | 515: -110° | 105 / 515 | Giảm |
| 10 | elbow_yaw_left | 195 | 125: +110° | 515: -110° | 125 / 515 | Giảm góc |
| 11 | elbow_yaw_right | 455 | 150: +110° | 505: -100° | 150 / 505 | Giảm góc |
| 12 | forearm_yaw_left | 365 | 110: +120° | 515: -110° | 110 / 515 | Giảm góc |
| 13 | forearm_yaw_right | 285 | 110: +110° | 515: -120° | 110 / 515 | Giảm góc |
| 14 | hip_yaw_left | 475 | Chưa có trong export | Chưa có trong export | 220 / 510 | Chưa xác nhận |
| 15 | hip_yaw_right | 295 | Chưa có trong export | Chưa có trong export | 170 / 510 | Chưa xác nhận |
| 16 | neck_yaw | 380 | Chưa có trong export | Chưa có trong export | 150 / 600 | Chưa xác nhận |

Đối với các khớp có quan hệ góc–xung không tuyến tính hoặc rơ đáng kể, bổ
sung các điểm trung gian, chiều tiếp cận và sai số đo tại đây:

_____________________________________________________________________

Không suy ra giới hạn an toàn của robot thật từ khoảng góc mô phỏng hoặc từ
giới hạn mặc định của servo. Việc ngoại suy ngoài các điểm đã đo và lựa chọn
biên độ động tác cần được xem xét riêng sau khi có dữ liệu.

Bảng HKD mới:

| Index | Khớp | HOME (tick) | k (tick/°) | dir (+1/−1) | Ghi chú |
|---:|---|---:|---|---|---|
| 0 | ankle_roll_left | 385 | 2.222 | 1 | |
| 1 | ankle_roll_right | 475 | 2.222 | 1 | |
| 2 | ankle_pitch_left | 335 | 2.222 | 1 | |
| 3 | ankle_pitch_right | 405 | 2.222 | 1 | |
| 4 | knee_pitch_left | 275 | 2.222 | 1 | |
| 5 | knee_pitch_right | 485 | 2.222 | 1 | |
| 6 | hip_pitch_left | 465 | 2.222 | 1 | |
| 7 | hip_pitch_right | 285 | 2.222 | 1 | |
| 8 | shoulder_pitch_left | 375 | 2.222 | 1 | |
| 9 | shoulder_pitch_right | 375 | 2.222 | 1 | Kênh LEDC GPIO9, clamp cứng 200–520 |
| 10 | elbow_yaw_left | 195 | 2.222 | 1 | |
| 11 | elbow_yaw_right | 455 | 2.222 | 1 | |
| 12 | forearm_yaw_left | 365 | 2.222 | 1 | |
| 13 | forearm_yaw_right | 285 | 2.222 | 1 | |
| 14 | hip_yaw_left | 475 | 2.222 | 1 | |
| 15 | hip_yaw_right | 295 | 2.222 | 1 | |
| 16 | neck_yaw | 380 | 2.222 | | MG90, LEDC GPIO18 |

## 5. Yêu cầu chuyển động

Trang web Calib17 hiện chỉ có điều khiển servo, nudge, HOME, đánh dấu
MIN/MAX/HOME, sweep, STOP sweep, SAVE/RESET và export JSON qua HTTP. Firmware
không có các lệnh đi bộ, cúi chào hoặc quay trái/phải; bảng sau là yêu cầu
cho firmware chuyển động khác, không phải chức năng đã có của Calib17.

| Nút | Mong muốn cụ thể | Điều kiện / giới hạn thử nghiệm |
|---|---|---|
| Đi bộ | Số bước hoặc thời gian: __________ | ______________________________ |
| Cúi chào | Góc hoặc mức cúi: ________________ | ______________________________ |
| Quay trái | Số bước hoặc mục tiêu: __________ | ______________________________ |
| Quay phải | Số bước hoặc mục tiêu: __________ | ______________________________ |
| Dừng | Cách dừng mong muốn: ______________ | ______________________________ |
| Về HOME | Điều kiện cho phép: ______________ | ______________________________ |

- Chế độ thử đã chọn: **robot được giữ trên giá đỡ**.
- Bạn muốn cúi **thân** như lệnh `bow` hay gật **đầu**? ______________
  Mô hình hiện có `neck_yaw` quay đầu trái/phải, không có khớp gật đầu riêng.
- Giới hạn tốc độ/biên độ đã kiểm chứng cho từng khớp hoặc từng động tác:
  _________________________________________________________________
- Khi mất kết nối, nhấn STOP hoặc nhấn GPIO4, robot phải làm gì?
  _________________________________________________________________
- IMU đã kiểm tra hướng trục và cách phát hiện ngã chưa? ______________

Benchmark mô phỏng đi/quay bằng cách đặt lại vị trí/hướng thân ảo trực tiếp,
không chứng minh các quỹ đạo khớp đó tạo được di chuyển thực tế. Các nút thử
nghiệm không thể bảo đảm robot tự giữ thăng bằng, đi đúng quãng đường hoặc
quay đúng góc. Cần kiểm thử và thiết kế điều khiển riêng cho phần cứng.

## 6. Checklist trước khi chuẩn bị firmware

- [ ] Đã xuất bản NVS đang dùng và đối chiếu với JSON trong repository.
- [ ] Đã xác nhận mapping dây, driver, tên và thứ tự tất cả khớp liên quan.
- [ ] Đã đo các cặp góc–xung, chiều quay và giới hạn an toàn cho từng khớp
      tham gia; không còn giá trị cần thiết bị để trống.
- [ ] Đã xác nhận nguồn servo, giá đỡ và mạch cắt nguồn độc lập.
- [ ] Đã thống nhất điều kiện thử, nút dừng, xử lý mất kết nối và HOME.
- [ ] Đã kiểm tra riêng từng khớp trước khi phối hợp nhiều khớp.
- [ ] Đã thống nhất chuyển động nào chỉ là thử nghiệm, không cam kết đi/quay.

Hoàn thành phiếu không đồng nghĩa firmware đã sẵn sàng hoặc robot đã an toàn:
cần kiểm tra dữ liệu, thiết kế và kiểm thử phần mềm trước khi nạp.
