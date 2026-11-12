# Báo cáo phiên làm việc: hình học và chuyển động RX238

**Ngày làm việc:** 07/11/2026  
**Ngày lập báo cáo:** 08/11/2026  
**Nhánh:** `Fix/rx238_Geometry`  
**Commit:** `2a6578bda6375ab90ffa73eada5e2ceb46cdda3a` — `Fix RX238 geometry and simulated movements`

## 1. Mục tiêu

- Đối chiếu cấu hình điều khiển 17 khớp trên ESP32 với mô phỏng.
- Cập nhật thông số hình học, hiệu chuẩn và mô hình MuJoCo của RX238.
- Sửa hiện tượng robot đi lùi khi nhận lệnh đi tới trong chế độ mô phỏng tương tác.
- Chỉnh động tác vẫy tay và hướng hai bàn tay ở tư thế đứng chuẩn.

Phạm vi báo cáo là các thay đổi đã được commit ở trên, cùng những kết quả kiểm tra và lưu ý được ghi nhận trong phiên. Một số thay đổi cấu hình đã có sẵn trong working tree trước khi được đưa vào commit.

## 2. Cấu hình phần cứng được xác nhận

Theo xác nhận của người dùng, cấu hình đúng để đối chiếu với phần cứng là firmware [Calib17](../features/firmware/Calib17/Calib17.ino):

| Nhóm servo | Đường tín hiệu |
|---|---|
| 15 servo, index 0–8 và 10–15 | PCA9685 địa chỉ `0x40` |
| Vai phải, index 9 | PWM trực tiếp từ ESP32-S3 `GPIO9` |
| Cổ, index 16 | PWM trực tiếp từ ESP32-S3 `GPIO18` |

ESP32 giao tiếp với PCA qua I²C: `GPIO1` là SDA và `GPIO2` là SCL. Nguồn servo cần đủ dòng và nối GND chung với ESP32.

**Chưa được thống nhất:** firmware [Humanoid17](../features/firmware/Humanoid17/Humanoid17.ino) vẫn dùng hai PCA cho 17 servo và có thứ tự khớp khác Calib17. Hub, web panel và một số cấu hình/tài liệu vẫn theo thiết kế Humanoid17. Calib17 là công cụ hiệu chuẩn riêng, không phải firmware WebSocket điều khiển qua hub. Không nạp hoặc vận hành trên robot thật theo giả định hai cấu hình này tương đương.

Trong Calib17, tốc độ thay đổi xung được giới hạn bởi `INT_SPEED_TICK = 8` mỗi chu kỳ 20 ms; chưa có profile gia tốc riêng. Đây là giới hạn lệnh, không phải phép đo tốc độ thực của servo.

**Kích hoạt MÔ PHỎNG**
    1. 
    python features/simulation/rx238_view.py  
    Chỉ xem mô phỏng mô hình RX238
    2.
    python features/simulation/rx238_interactive_benchmark.py
    Mô phỏng mô hình RX238 và chạy bài đánh giá bằng lệnh: benchmark,...
## 3. Thay đổi đã commit

### 3.1. Hiệu chuẩn

- Cập nhật `pulse_home` cho 16 trên 17 khớp trong cả [robot17_calib.json](../features/configs/calib/robot17_calib.json) và [calib_17dof.json](../features/configs/calib_17dof.json); vai trái giữ giá trị `375`.
- Các thay đổi này cập nhật dữ liệu hiệu chuẩn trong repository, không xác nhận đã nạp dữ liệu đó vào NVS của ESP32.
- Lưu ý hai file chưa thống nhất đầy đủ về đường điều khiển: `robot17_calib.json` ghi vai phải là `ledc_gpio9`, còn `calib_17dof.json` vẫn ghi PCA kênh 9. Cần đối chiếu trước khi sử dụng cấu hình cho phần cứng.

### 3.2. Kích thước, khối lượng và khớp mô phỏng

Trong [rx238_geometry.json](../models/rx238_geometry.json) và [robot_config.yaml](../features/configs/robot_config.yaml):

- Chiều cao khai báo thay đổi từ `0,410 m` thành `0,364 m`; khoảng cách tâm vai từ `0,124 m` thành `0,180 m`.
- Kích thước hình học thân thành `0,124 × 0,104 × 0,107 m`; chiều dài cổ, độ lệch đầu và bán kính đầu được cập nhật.
- Khối lượng thân trong geometry đổi từ `0,65` thành `1,10 kg`; mỗi bàn chân từ `0,09` thành `0,12 kg`. Khối lượng tổng khai báo trong YAML là `2,30 kg`.
- Giới hạn cơ khí `forearm_yaw` thay đổi từ `[0°, 110°]` sang `[-90°, 90°]`.

Trong [gen_mjcf.py](../features/firmware/tools/gen_mjcf.py), trục `hip_pitch` được đổi thành `(0, -1, 0)`, hai khớp vai dùng trục Y ngược chiều nhau, còn `elbow_yaw` và `forearm_yaw` dùng trục X. Mô hình được cập nhật tương ứng tại [rx238_humanoid.xml](../models/rx238_humanoid.xml). Đây là thay đổi trong mô phỏng, không phải bằng chứng hướng quay servo thật đã được kiểm chứng.

### 3.3. Sửa lệnh đi tới trong mô phỏng

Trong [rx238_interactive_benchmark.py](../features/simulation/rx238_interactive_benchmark.py), `_apply_step` được thay đổi để:

1. Tính vị trí và hướng thân mới theo hướng hiện tại.
2. Chạy một bước vật lý MuJoCo.
3. Đặt lại tư thế thân theo quỹ đạo, đặt vận tốc root về 0 và gọi `mj_forward`.

Với phép tái hiện trước khi sửa, lệnh `move forward 50 cm` cho độ dịch chuyển theo hướng trước khoảng **−2,04 m**, dù tổng dịch chuyển root được yêu cầu là **+0,60 m**. Sau sửa, phép thử headless ghi nhận **+0,60 m** ở hướng ban đầu 0° và 90°, và phép xoay 30° đạt 30° khi kết thúc quỹ đạo.

Theo yêu cầu, `generate_walk_forward` **không được thay đổi**. Vì hàm này làm tròn số chu kỳ, lệnh 50 cm hiện tạo quỹ đạo root 60 cm. Cách sửa là điều khiển thân kiểu động học trong mô phỏng, không chứng minh robot tự bước bằng lực chân; sau quỹ đạo vật lý vẫn có thể làm robot trôi.

### 3.4. Vẫy tay và hướng bàn tay

- Trong `generate_wave`, đảo dấu mục tiêu `elbow_yaw_right` và `forearm_yaw_right` để tay phải hướng ra ngoài thay vì vào trong.
- Xoay hình học của hai bàn tay ở tư thế đứng chuẩn: lòng hướng vào thân, mu hướng ra ngoài; thêm site màu sẫm đánh dấu lòng bàn tay.
- Cập nhật cả bộ sinh MJCF và XML để thay đổi bàn tay không bị mất khi sinh lại mô hình.
- Bàn tay vẫn gắn cố định vào cẳng tay, không có khớp xoay riêng. Hướng lòng bàn tay vì vậy thay đổi khi cánh tay cử động; kiểm tra hướng vào thân chỉ áp dụng ở tư thế home.

### 3.5. Công cụ xem mô phỏng

Trong [rx238_view.py](../features/simulation/rx238_view.py), bước điều chỉnh khớp bằng phím tăng từ `0,005` lên `0,015 rad`, và bước lớn từ `0,050` lên `0,150 rad`. Viewer cũng in lại khớp đã chọn sau khi thay đổi mục tiêu và tắt hiển thị biểu tượng ánh sáng.

## 4. Kiểm tra đã thực hiện

Lệnh kiểm tra được chạy tại thư mục gốc repository:

```powershell
.\.venv\Scripts\python.exe -m unittest features.tests.test_rx238_hands features.tests.test_rx238_wave -v
```

Kết quả: **3 kiểm tra đạt**:

- Hai lòng bàn tay hướng vào thân ở tư thế home.
- Geometry bàn tay trong XML khớp với đầu ra của bộ sinh MJCF.
- Quỹ đạo wave đưa bàn tay phải ra ngoài và vẫn có chuyển động vẫy.

Thử nghiệm MuJoCo headless bổ sung với chuyển động wave sau khi chỉnh hình học ghi nhận độ lệch ngang của bàn tay phải so với vai trong pha vẫy từ khoảng **−0,127 m đến −0,081 m** theo khung thân. Chưa có kết quả kiểm tra trên robot thật trong phiên này.

## 5. Hạn chế và việc cần tiếp tục

1. **Đi lùi chưa được hỗ trợ:** parser local nhận các từ chung `move`/`walk` thành `move_forward`; chưa có quỹ đạo `move_backward`. Prompt NaVILA hiện cũng không liệt kê đi lùi.
2. **Nguồn của “Predicted Action”:** khi chạy không có `--vla-server`, kết quả hiển thị do parser local tạo, không phải suy luận NaVILA thật. Nhãn pipeline trên dashboard có thể gây hiểu nhầm.
3. **Đồng bộ phần cứng:** cần thống nhất thứ tự khớp, GPIO/PCA, dữ liệu hiệu chuẩn và giao thức giữa Calib17, Humanoid17, hub và mô phỏng trước khi điều khiển robot thật.
4. **Dáng đi vật lý:** muốn đánh giá khả năng đi thật cần controller cân bằng, phản hồi trạng thái và đo quãng đường thực, thay cho việc đặt trực tiếp vị trí root.
5. **An toàn:** kiểm tra riêng từng khớp, hướng quay, giới hạn cơ khí và nguồn servo trước khi chạy chuyển động toàn thân.

## 6. Trạng thái Git

Commit gồm 10 file: hai file hiệu chuẩn, cấu hình robot, bộ sinh MJCF, mô hình geometry/XML, hai chương trình mô phỏng và hai file kiểm tra. Nhánh `Fix/rx238_Geometry` đã được push lên `origin` trong phiên làm việc. Báo cáo này được tạo sau commit và không nằm trong commit `2a6578b`.
