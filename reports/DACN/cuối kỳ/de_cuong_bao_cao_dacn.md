# ĐỀ CƯƠNG BÁO CÁO ĐỒ ÁN CHUYÊN NGÀNH (KHMT — HK261)

**Đề tài:** *Nghiên cứu và ứng dụng mô hình OpenVLA trong điều hướng tự chủ cho Robot hình người*  
**Trường:** Đại học Bách Khoa — ĐHQG TP.HCM | **Khoa:** Khoa học và Kỹ thuật Máy tính  
**Ngày lập đề cương:** 08/12/2026 *(cập nhật theo Biên bản họp nhóm 04/12/2026 & cấu trúc 2 phiên bản LCVN)*

---

## 1. Thông tin hành chính & Ràng buộc nộp báo cáo

> Rút trích từ `docs/TB_nopbaocao_Doan-DeCuong-DATN_261.docx` (Mục: Báo cáo Đồ án chuyên ngành KHMT).

| Hạng mục | Yêu cầu bắt buộc |
| :--- | :--- |
| **Nhóm thực hiện (3 SV)** | 1. Nguyễn Trần Trung Kiên — MSSV: `2411759`<br>2. Trương Lục Gia Bảo — MSSV: `2310270`<br>3. Nguyễn Tấn Lộc — MSSV: `2311957` |
| **Hạn nộp file PDF** | **09:00, ngày 21/12/2026** trên `https://project-cse.hcmut.edu.vn/login` *(bắt buộc được GVHD duyệt & xác nhận trước khi nộp)* |
| **Quy cách đặt tên file** | `Mã đồ án_MSSVx.pdf` (VD: `HK261-DAGD1_2411759_2310270_2311957.pdf`) |
| **Độ dài báo cáo** | **50 – 150 trang A4** (không tính phụ lục) — **Mục tiêu nhóm: ~95 – 115 trang** |
| **Yêu cầu nhóm ≥ 2 SV** | **Bắt buộc thể hiện rõ Phần nội dung chung của nhóm và Phần nội dung riêng của từng sinh viên** |
| **Phản biện & Bảo vệ** | **KHÔNG thực hiện phản biện**. Bảo vệ trực tiếp trước Hội đồng (tuần `21/12`, `28/12/2026` hoặc `04/01/2027`), tối đa **20 phút** (~6 phút/SV), có slide PowerPoint. |
| **Biểu mẫu & Rubric** | Tải tại `cse.hcmut.edu.vn` (Tin học vụ → Biểu mẫu) & xem rubric tại `1_HDSD_BM_HuongDanSuDungBieuMau_ThongTinKhac_ShareSV.docx`. |

---

## 2. Định vị đề tài & Lộ trình nghiên cứu (Narrative)

### 2.1. Mạch tiến hóa nghiên cứu: OpenVLA → Nhân NaVILA → Mở rộng sang LCVN (2 phiên bản)
1. **Xuất phát điểm (OpenVLA):** Khảo sát nền tảng **OpenVLA** (VLA mã nguồn mở cho manipulation 7-DoF) và nhận diện giới hạn khi đưa vào bài toán **điều hướng tự chủ cho robot hình người** (thiếu lịch sử không gian-thời gian, không phù hợp điều khiển cân bằng 50 Hz trực tiếp).
2. **Xây dựng nhân ban đầu với NaVILA + RX238:** Nhóm tái hiện, tinh chỉnh LoRA SFT mô hình **NaVILA** (`LLaMA-3-8B` + `SigLIP`, 8 khung hình) và ghép vòng kín với **Digital Twin MuJoCo của Robot hình người 17-DOF RX238** + huấn luyện **PPO** tầng thấp.
3. **Mở rộng nghiên cứu sang LCVN (Trọng tâm báo cáo ĐACN):** Từ nền tảng NaVILA, nhóm mở rộng sang bài toán điều hướng **Open-loop Full-Trajectory (LCVN / WorldNav)** để giải quyết sâu 3 thách thức cốt lõi. Trong quá trình nghiên cứu, nhóm phát triển **2 phiên bản LCVN độc lập (chưa kết hợp)**:
   * **Bài báo gốc LCVN (`LCVN-Uni`):** Làm mốc đối chiếu (baseline).
   * **Phiên bản 1 (Sườn MẠNH — máy Kiên / repo hiện tại `worldnav/`):** Cải tiến sâu toàn diện qua các pha **A → G → H → I/I2 → J** (Qwen2.5-VL 3B/7B, FRF regression head `head_b_qwen7b_frf`, pose tuyệt đối trên lưới thời gian gốc, unwrapped yaw + deadband, length shrink, cross-scale & TTA/OOF validation).
   * **Phiên bản 2 (Sườn NHẸ — máy anh Lộc):** Một hướng tiếp cận/nâng cấp LCVN độc lập khác *(để khung gọn gồm kiến trúc, benchmark sau nâng cấp, ưu/nhược điểm để anh Lộc điền chi tiết)*.
4. **Định hướng Giai đoạn 2 (ĐATN):** **Kết hợp Phiên bản 1 và Phiên bản 2 của LCVN** để tận dụng ưu điểm & bù trừ nhược điểm của hai bản, sau đó phát triển tiếp thành hệ thống hoàn chỉnh gắn lên **robot hình người RX238** (tích hợp tầng điều khiển vòng kín + tối ưu nhúng biên).

### 2.2. Ba vấn đề thách thức cốt lõi (Core Research Challenges)
1. **Thách thức 1 (C1 — Nhận thức không gian & điểm dừng Open-loop):**
   > *Quỹ đạo trong open-loop có thể được nhận diện chỉ bằng **1 ảnh RGB ban đầu** và **1 câu lệnh mô tả** hay không (cụ thể: nhận định được **đi bao xa** và **dừng ở đâu**)?*
2. **Thách thức 2 (C2 — Chuyển giao tỷ lệ bước đi đa robot / Cross-Embodiment Scale Calibration):**
   > *Khi một robot đã có khả năng di chuyển, có thể chỉ cần thu thập **một lượng nhỏ dữ liệu trong mô phỏng** để biết 1 bước đi / action tương ứng bao nhiêu rồi chuyển giao nhanh sang các robot khác nhau thay vì đo đạc thủ công không?*
3. **Thách thức 3 (C3 — Khoảng cách góc nhìn, thiếu phản hồi khớp & động lực học trên Robot hình người cỡ nhỏ / Viewpoint & Embodiment Gap):**
   > *Sự chênh lệch giữa góc nhìn dữ liệu chuẩn (~1.0–1.5m, chuyển động phẳng) và robot hình người cỡ nhỏ **RX238** (camera đầu chỉ cao **0.364m**, thân dao động khi bước hai chân, không LiDAR, **17 servo RC không có tín hiệu phản hồi góc/tải thực** — hiện khắc phục tạm bằng lớp giả lập tín hiệu phản hồi để dễ thay phần cứng về sau, và IMU MPU6050 trôi góc) ảnh hưởng dây chuyền ra sao lên cân bằng, PPO Sim-to-Real, phát hiện kẹt/quá tải và độ lệch quỹ đạo trong MuJoCo cũng như ngoài đời thực?*

---

## 3. Phân công Phần chung & Phần riêng (Nhóm 3 sinh viên)

> *(Điều chỉnh lại tên nếu có hoán đổi phần giữa Kiên và Bảo)*

| Phần | Vai trò / Trụ cột | Nội dung phụ trách chính | Phụ trách | Trang dự kiến |
| :--- | :--- | :--- | :--- | :---: |
| **Phần chung** | Toàn nhóm | Đặt vấn đề, 3 thách thức C1–C3, kiến trúc tổng thể, nhân **NaVILA** & nền tảng **RX238**, bảng so sánh tổng hợp 2 phiên bản LCVN, kết luận & kế hoạch GĐ2 (kết hợp 2 phiên bản). | Cả 3 thành viên | ~18 trang |
| **Phần riêng 1** | **LCVN Phiên bản 1 (Sườn MẠNH)** + C1/C2 | Thiết kế, hiện thực và thực nghiệm chuyên sâu **LCVN Phiên bản 1** (`worldnav/`, Phases A–J, Qwen2.5-VL 3B/7B + `head_b_qwen7b_frf`, cross-scale, TTA, OOF, benchmark 5 nguồn dữ liệu, ưu/nhược điểm) + khảo sát QVLA. | Nguyễn Trần Trung Kiên (`2411759`) | ~35 trang |
| **Phần riêng 2** | **LCVN Phiên bản 2 (Sườn NHẸ)** | Thiết kế, hiện thực và đánh giá **LCVN Phiên bản 2** (kiến trúc cải tiến so với bài báo gốc, benchmark sau nâng cấp, phân tích ưu/nhược điểm và đề xuất điểm ghép với Phiên bản 1). | Nguyễn Tấn Lộc (`2311957`) | ~18 trang |
| **Phần riêng 3** | **Nền tảng RX238 (MuJoCo + Robot thật) & C2/C3** | Digital Twin MuJoCo (`gen_mjcf.py`, `Rx238Sim`, PPO), Firmware ESP32-S3 (`Calib17`, `Humanoid17`), Web Hub, thu dữ liệu nhỏ Scale Calibration (**C2**), **code & thực nghiệm robot thật RX238 đi ngoài đời thực** (**C3**). | Trương Lục Gia Bảo (`2310270`) *(cùng phối hợp)* | ~28 trang |

---

## 4. Đề cương chi tiết 6 Chương

### Phần mở đầu *(không tính vào số trang nội dung)*
* Trang bìa chính & bìa phụ (biểu mẫu Khoa KH&KT Máy tính), Lời cam đoan, Lời cảm ơn.
* Tóm tắt (Tiếng Việt & Tiếng Anh — Abstract).
* **Bảng phân công nhiệm vụ 3 thành viên (Phần chung & Phần riêng)**.
* Mục lục, Danh mục hình ảnh, Danh mục bảng biểu, Danh mục thuật ngữ & từ viết tắt.

---

### Chương 1: Tổng quan đề tài và Các vấn đề thách thức *(~8 trang — Phần chung)*
* **1.1. Đặt vấn đề và Lộ trình tiếp cận của nhóm**
  * 1.1.1. Bài toán điều hướng tự chủ cho robot hình người và xuất phát điểm từ **OpenVLA**.
  * 1.1.2. Từ **nhân NaVILA** (điều hướng vòng kín cho robot có chân) mở rộng sang nghiên cứu chuyên sâu **LCVN** (điều hướng quỹ đạo mở với 2 phiên bản độc lập).
* **1.2. Ba vấn đề thách thức cốt lõi (C1, C2, C3)**
  * 1.2.1. **C1:** Nhận diện quỹ đạo, ước lượng khoảng cách & điểm dừng trong open-loop từ 1 ảnh + 1 câu lệnh.
  * 1.2.2. **C2:** Chuyển giao tỷ lệ bước đi qua các robot khác nhau từ tập dữ liệu mô phỏng nhỏ thay đo thủ công.
  * 1.2.3. **C3:** Khoảng cách góc nhìn (`0.364m` vs `~1.5m`), **hạn chế 17 servo không có tín hiệu phản hồi** (giải pháp lớp giả lập tín hiệu & 4 hệ quả dây chuyền) và động lực học thân lắc/trôi góc IMU trên RX238.
* **1.3. Mục tiêu và Phạm vi theo 2 giai đoạn**
  * *Giai đoạn 1 (ĐACN):* Hoàn thiện nhân NaVILA + nền tảng RX238 (MuJoCo & robot thật đi được), nghiên cứu & đánh giá độc lập **2 phiên bản LCVN** so với bài báo gốc trên 3 thách thức C1–C3.
  * *Giai đoạn 2 (ĐATN):* **Kết hợp 2 phiên bản LCVN**, phát triển tích hợp hoàn chỉnh lên robot hình người RX238 & tối ưu biên.
* **1.4. Các đóng góp chính và Bố cục báo cáo**

---

### Chương 2: Cơ sở lý thuyết và Nghiên cứu liên quan *(~16 trang)*
* **2.1. Mô hình Thị giác – Ngôn ngữ – Hành động (VLA): OpenVLA & Nhân NaVILA**
  * 2.1.1. Kiến trúc **OpenVLA** và hạn chế khi áp dụng trực tiếp vào điều hướng robot hình người.
  * 2.1.2. Kiến trúc **NaVILA** (`SigLIP-SO400M` + `mlp_downsample` + `LLaMA-3-8B`, 8 khung hình lịch sử, phân cấp 2 tầng).
* **2.2. Bài báo gốc LCVN (`LCVN-Uni`) và Bài toán Điều hướng Open-loop**
  * 2.2.1. Phát biểu bài toán Open-loop Full-Trajectory (1 ảnh RGB + 1 instruction → chuỗi action local $[\Delta x, \Delta y, \Delta\psi]$).
  * 2.2.2. Tập dữ liệu `fly1113/LCVN` (39,016 quỹ đạo, 117,048 câu lệnh thuộc 3 phong cách *concise / intricate / landmark-grounded*; 5 nguồn robot đa dạng: `recon, sacson, scand, stanford, tartan_drive`).
  * 2.2.3. Kiến trúc & cách tiếp cận của **bài báo gốc LCVN**, cùng các hạn chế của bản gốc (mốc đối chiếu cho 2 phiên bản nâng cấp).
  * 2.2.4. Hệ thống thước đo đánh giá chính thức: **FRF** (phạt đi thừa nặng gấp đôi đi thiếu), **HTF** (độ nhạy rung yaw), **ATE**, **RPE**, **SR** và công thức tổng `Score`.
* **2.3. Mô phỏng Vật lý MuJoCo, Chuyển giao Đa hình thái & Điều khiển Robot Hình người**
  * 2.3.1. Digital Twin MuJoCo (*Single Source of Truth*), bài toán **Cross-Embodiment Scale Calibration (C2)** và **Viewpoint/Embodiment Gap (C3)**.
  * 2.3.2. Điều khiển vận động 17-DOF (sinh quỹ đạo dáng đi, **PPO**) và phần cứng nhúng ESP32-S3 / PCA9685 / MPU6050.

---

### Chương 3: Nền tảng Robot RX238 & Thiết kế Kiến trúc Nhân NaVILA – LCVN *(~22 trang)*
* **3.1. Kiến trúc tổng thể và Nền tảng nhân NaVILA – RX238** *(Phần chung)*
  * 3.1.1. Tóm tắt kiến trúc nhân **NaVILA** tích hợp vòng kín Cloud A100 ↔ Local MuJoCo (`rx238_interactive_benchmark.py`).
  * 3.1.2. Thiết kế phần cứng 17-DOF RX238 (ESP32-S3, 2× PCA9685, 16× MG995 + 1× MG90, MPU6050), giao thức WebSocket (`docs/protocol.md`) và lõi AI nền tảng (Memory, Safety, Event Bus, Language Pipeline).
  * 3.1.3. Thiết kế Digital Twin MuJoCo (`calib_17dof.json` + `rx238_geometry.json` → `gen_mjcf.py` → `Rx238Sim` 50 Hz) phục vụ **C2** (thu dữ liệu nhỏ hiệu chuẩn tỷ lệ bước) và **C3** (`head_cam` cao `0.364m`, IMU 3 chế độ, **lớp trừu tượng giả lập phản hồi khớp** và phân tích 4 hệ quả dây chuyền của servo vòng hở: sai số bám ẩn, lệch quan sát PPO Sim-to-Real, không phát hiện kẹt/quá tải/tiếp đất, sai số động học thuận CoM/ZMP).
* **3.2. Thiết kế LCVN — Phiên bản 1 (SƯỜN MẠNH — Trình bày chuyên sâu)** *(Máy Kiên / `worldnav/`)*
  * 3.2.1. **Phân tích khoảng trống của bài báo gốc LCVN & các quyết định thiết kế cốt lõi (v1 → v2):**
    * Chuyển từ waypoint thưa (decode bước 0.10m gây lệch chỉ số ATE/RPE) → **Pose tuyệt đối trên lưới thời gian gốc** ($T \le 27$).
    * Chuyển từ wrap góc $\psi$ sau parse (gây turn giả $\pm 2\pi$ phạt nặng HTF) → **Giữ yaw liên tục (unwrapped yaw) + deadband yaw**.
    * Tối ưu trực tiếp bất đối xứng độ dài FRF bằng **Length Shrink** tinh chỉnh trên tập validation.
    * Tối ưu kỳ vọng điểm chính thức không cần train thêm bằng **MBR Decoding** và **Test-Time Augmentation (TTA)**.
  * 3.2.2. **Kiến trúc mô hình Phiên bản 1:** Backbone **Qwen2.5-VL (3B → 7B)** tinh chỉnh LoRA kết hợp đầu hồi quy tối ưu trực tiếp hình học tuyến đường (**FRF Head — `head_b_qwen7b_frf`**).
  * 3.2.3. **Thiết kế cơ chế Cross-Scale & Chuyển giao tỷ lệ (gắn trực tiếp với C2):** Chuẩn hóa tỷ lệ bước đi theo nguồn robot (`cross_scale` trên 5 nguồn dữ liệu `recon, sacson, scand, stanford, tartan_drive`) và quy trình thu dữ liệu nhỏ trong MuJoCo để ước lượng tỷ lệ bước cho RX238.
  * 3.2.4. **Thiết kế kiểm định khoa học nghiêm ngặt (OOF Validation & Acceptance Gate):** Thiết kế tập validation triplets (`phase_i` / `phase_i2`) với kiểm định Out-of-Fold (OOF) tránh quá khớp hậu xử lý.
* **3.3. Thiết kế LCVN — Phiên bản 2 (SƯỜN NHẸ — Khung gọn để anh Lộc điền)** *(Máy anh Lộc)*
  * 3.3.1. Ý tưởng & hướng tiếp cận khác biệt so với bài báo gốc LCVN và Phiên bản 1 *(nhấn mạnh mục tiêu cải tiến chính của Phiên bản 2)*.
  * 3.3.2. Kiến trúc tổng quan & các thành phần nâng cấp chính *(sơ đồ khối + mô tả ngắn gọn các module)*.
  * 3.3.3. Điểm giao thoa tiềm năng để kết hợp với Phiên bản 1 ở Giai đoạn 2.

---

### Chương 4: Hiện thực Hệ thống *(~24 trang — Tách rõ phần riêng)*
* **4.1. [SƯỜN MẠNH] Hiện thực LCVN Phiên bản 1 (`worldnav/` — Phases A đến J)** *(Kiên)*
  * 4.1.1. Pipeline xử lý dữ liệu quy mô lớn 85.3 GB: **stream-extract** trên Colab Pro (A100-40GB / L4), quản lý checkpoint trên Google Drive & kiểm thử hồi quy (`worldnav/tests/`).
  * 4.1.2. Hiện thực hệ thống các baseline đối chiếu (heuristic, image retrieval, text retrieval, VLM không ảnh — phục vụ chứng minh **C1**).
  * 4.1.3. Hiện thực chuỗi nâng cấp qua các pha:
    * *Phases A – G:* Dựng lõi suy luận/đánh giá, tinh chỉnh hậu xử lý (`postprocess_phase_g.json`), tối ưu tốc độ suy luận theo batch.
    * *Phase H:* Huấn luyện **Qwen2.5-VL-7B + `head_b_qwen7b_frf`** (resume checkpoint step 2000 → hoàn tất 3403/3403 steps, effective batch 16), tích hợp `cross_scale` và `7b_tta_support`.
    * *Phases I / I2 / J:* Tạo val triplets (`phase_i_make_val_triplets.py`), kiểm định OOF (`phase_i2_oof_report.json`), xác thực đóng gói submission & cấu hình (`verify_phase_h_config.py`, `validate_phase_h_zips.py`).
* **4.2. [SƯỜN NHẸ] Hiện thực LCVN Phiên bản 2** *(Anh Lộc — khung gọn)*
  * 4.2.1. Môi trường triển khai, cấu trúc mã nguồn & cấu hình huấn luyện/suy luận.
  * 4.2.2. Các tinh chỉnh kỹ thuật chính đã thực hiện để nâng cấp từ bài báo gốc LCVN.
* **4.3. Hiện thực Nhân NaVILA, Digital Twin MuJoCo & Robot thật RX238** *(Bảo + Nhóm)*
  * 4.3.1. Tái hiện & LoRA SFT **NaVILA** trên dữ liệu FPV sinh từ MuJoCo (`make_p0_data.py`), FastAPI Server + đường hầm `bore.pub` ↔ Local MuJoCo 3D Benchmark.
  * 4.3.2. Hiện thực lõi mô phỏng `Rx238Sim` 50 Hz, kịch bản thu dữ liệu nhỏ hiệu chuẩn tỷ lệ bước đi (**C2**), và huấn luyện đi bộ **PPO** (`Rx238WalkingEnv`).
  * 4.3.3. Hiện thực Firmware ESP32-S3 (`Calib17`, `Humanoid17`), Hub WebSocket, Web Panel và **code điều khiển dáng đi thực tế cho Robot RX238 đi được ngoài đời thực** *(bổ sung trong quá trình viết báo cáo)*.

---

### Chương 5: Thực nghiệm, Benchmark & So sánh Đánh giá *(~24 trang)*
* **5.1. Thiết lập môi trường thực nghiệm**
  * Hạ tầng huấn luyện/suy luận (Colab Pro A100/L4, PC local GTX 1060), môi trường mô phỏng MuJoCo và không gian chạy robot thật RX238.
* **5.2. [SƯỜN MẠNH] Benchmark & Đánh giá LCVN Phiên bản 1 (Trả lời C1 & C2)**
  * 5.2.1. **Đánh giá C1 (Open-loop từ 1 ảnh + 1 lệnh):** Bảng ablation so sánh *Baseline bài báo gốc / Heuristic / Retrieval / VLM không ảnh* vs *Phiên bản 1 có ảnh* — chứng minh mô hình nhận diện được khoảng cách và điểm dừng.
  * 5.2.2. **Bảng Benchmark chi tiết sau nâng cấp qua các pha (Phase G → H → I/I2 → J)** trên từng nguồn robot (`recon, sacson, scand, stanford` trên `val_seen` và `tartan_drive` trên `val_unseen`):
    * Trình bày đầy đủ 6 chỉ số `SR, ATE, RPE, FRF, HTF, Score` (VD Phase H `cross_scale`: `tartan_drive` đạt **60.31 Score**, **FRF 0.7038**, **HTF 0.9694**; `scand` đạt **52.48 Score**, **HTF 0.9652**; `stanford` đạt **SR 0.80**).
    * So sánh `cross_scale` vs `7b_tta_support` (chứng minh hiệu quả cơ chế scale theo robot — liên hệ trực tiếp **C2**).
    * Phân tích kết quả kiểm định OOF (`Phase I` vs `Phase I2`: giải thích vì sao `Phase I2` bị từ chối khi `oof_delta < 0`, thể hiện quy trình đánh giá chặt chẽ không overfitting).
  * 5.2.3. **Đánh giá Ưu điểm & Nhược điểm của LCVN Phiên bản 1:**
    * *Ưu điểm:* Tối ưu trực tiếp metric chính thức (FRF/HTF), HTF rất cao (`0.96+` trên `scand`/`tartan_drive`), loại bỏ lỗi rung yaw, hỗ trợ `cross_scale` tốt qua các nguồn robot, quy trình kiểm định OOF chặt chẽ.
    * *Nhược điểm:* Vẫn mang bản chất open-loop (không điều chỉnh được nếu xuất hiện vật cản mới hoặc sai số tích lũy dài), chi phí tính toán 7B + TTA còn lớn (chưa chạy real-time trực tiếp trên phần cứng yếu), nhạy cảm khi chuyển sang góc nhìn rất thấp (`0.364m`).
* **5.3. [SƯỜN NHẸ] Benchmark & Đánh giá LCVN Phiên bản 2** *(Anh Lộc điền số liệu)*
  * 5.3.1. Bảng Benchmark sau nâng cấp so với bài báo gốc LCVN (`val_seen`, `val_unseen` — các chỉ số `Score, FRF, HTF, SR, ATE, RPE`).
  * 5.3.2. Phân tích **Ưu điểm & Nhược điểm của LCVN Phiên bản 2**.
* **5.4. So sánh đối chiếu tổng hợp: Bài báo gốc LCVN vs Phiên bản 1 vs Phiên bản 2**
  * Bảng so sánh đa chiều (Kiến trúc, Cơ chế dự đoán quỹ đạo, Benchmark `val_seen`/`val_unseen`, Tốc độ/Tài nguyên, **Ưu điểm nổi bật**, **Nhược điểm cốt lõi**).
  * Phân tích **tính bổ trợ** giữa Phiên bản 1 và Phiên bản 2 — làm cơ sở trực tiếp cho việc kết hợp ở Giai đoạn 2.
* **5.5. Thực nghiệm trên Nền tảng RX238 (Trả lời C2 & C3 + Kết quả Nhân NaVILA/PPO)**
  * 5.5.1. **Đánh giá C2 (Scale Calibration bằng dữ liệu mô phỏng nhỏ):** Độ hội tụ tỷ lệ bước theo số mẫu mô phỏng MuJoCo so với đo thủ công; đối chiếu sai số quãng đường/góc khi áp lên RX238.
  * 5.5.2. **Đánh giá C3 (Viewpoint & Embodiment Gap trên RX238 thật & MuJoCo):** So sánh góc nhìn `0.364m` vs `~1.5m`; kết quả **RX238 bước đi thực tế ngoài đời thực** (ảnh chụp, quãng đường thực, dao động pitch/roll, trôi góc IMU MPU6050 so với 3 chế độ sim, độ ổn định).
  * 5.5.3. Tóm tắt kết quả nhân **NaVILA** (Zero-shot & LoRA SFT: loss `1.17 → 0.40`, latency `1.79s`, VRAM `17.43 GiB`), **PPO** (v1 `0.230m` → v4 `0.304m`, `+32%`) và 14/14 module AI.

---

### Chương 6: Kết luận và Kế hoạch cho Giai đoạn sau (ĐATN) *(~6–8 trang — Phần chung)*
* **6.1. Tổng kết kết quả Đồ án Chuyên ngành**
  * Đối chiếu kết quả đạt được với 3 thách thức **C1, C2, C3**, nhân **NaVILA**, **2 phiên bản LCVN** và **Robot thật RX238**.
* **6.2. Kế hoạch phát triển Giai đoạn 2 (Đồ án Tốt nghiệp)**
  * **Bước 1 (Trọng tâm hàng đầu) — Kết hợp 2 phiên bản LCVN (Phiên bản 1 + Phiên bản 2):**
    * Thiết kế cơ chế hợp nhất (ensemble / hybrid architecture / chọn lọc theo đặc trưng cảnh & câu lệnh) nhằm lấy ưu điểm của bản này bù cho nhược điểm của bản kia.
  * **Bước 2 — Tích hợp hoàn chỉnh LCVN (bản hợp nhất) với tầng điều khiển vòng kín (NaVILA / PPO) trên RX238:**
    * LCVN bản hợp nhất lập kế hoạch quỹ đạo toàn cục từ ảnh ban đầu; NaVILA/PPO + Trajectory Interpolator xử lý góc nhìn thấp (`0.364m`), tránh vật cản và giữ thăng bằng 50 Hz.
  * **Bước 3 — Hoàn thiện phần cứng (phản hồi khớp, IMU) & Tối ưu nhúng biên:**
    * Nâng cấp các khớp chân chịu tải sang **servo có tín hiệu phản hồi vị trí/tải** (cắm trực tiếp vào lớp giao diện phản hồi đã trừu tượng hóa sẵn mà không phải sửa kiến trúc tầng trên); bộ lọc bù/Madgwick cho IMU chống trôi góc trên RX238 thật; lượng tử hóa thực (`W4A16` / Action-Aware QVLA) và chưng cất policy tầng thấp xuống ESP32-S3.

---

## 5. Checklist Hình ảnh & Bảng biểu cốt lõi

| Mã | Loại | Nội dung | Phục vụ mục | Nguồn / Tình trạng |
| :---: | :---: | :--- | :---: | :--- |
| H1 | Sơ đồ | Lộ trình tiến hóa **OpenVLA → Nhân NaVILA → 2 phiên bản LCVN → Kết hợp ở GĐ2** | Ch.1 & Ch.3 | Vẽ mới (Mermaid / Draw.io) |
| H2 | Sơ đồ | Kiến trúc chi tiết **LCVN Phiên bản 1** (Qwen2.5-VL-7B + `head_b_qwen7b_frf` + Unwrapped Yaw + Cross-Scale + MBR/TTA) | Ch.3 (3.2) | Vẽ từ `docs/worldnav_lcvn_architecture.md` |
| B1 | Bảng | Ablation **C1** & Benchmark **Phiên bản 1** qua Phases G → H → I/I2 → J (5 nguồn: `recon, sacson, scand, stanford, tartan_drive`) | Ch.5 (5.2) | **Sẵn có** trong `artifacts/phase_g/`, `artifacts/phase_h/` |
| B2 | Bảng | Benchmark **Phiên bản 2** so với bài báo gốc LCVN | Ch.5 (5.3) | Anh Lộc bổ sung số liệu |
| B3 | Bảng | **So sánh tổng hợp 3 cột:** Bài báo gốc LCVN vs Phiên bản 1 vs Phiên bản 2 (Kiến trúc, Benchmark, Ưu/Nhược) | Ch.5 (5.4) | Tổng hợp từ B1 & B2 |
| B4 | Bảng | **Scale Calibration (C2):** đo thủ công vs ước lượng từ $N$ mẫu MuJoCo (thời gian, sai số %) | Ch.5 (5.5) | Chạy thực nghiệm ngắn trên `Rx238Sim` |
| H3 | Ảnh ghép | So sánh góc nhìn camera LCVN (~1.5m) vs `head_cam` RX238 (`0.364m`) (**C3**) | Ch.5 (5.5) | Trích 1 frame LCVN + 1 frame `Rx238Sim` |
| H4 | Ảnh chụp thật | Chuỗi khung hình **RX238 thật bước đi ngoài đời thực** + biểu đồ IMU pitch/roll/yaw | Ch.4 & Ch.5 | Chụp/quay & xuất log khi chạy robot thật |

---

## 6. Lịch chạy nước rút 13 ngày (08/12 → 21/12/2026)

| Thời gian | Nhánh Code & Thực nghiệm | Nhánh Viết Báo cáo (3 thành viên) |
| :--- | :--- | :--- |
| **08/12 – 10/12** | Hoàn thiện code dáng đi trên **robot thật RX238**; chạy thực nghiệm nhỏ đo hội tụ Scale (**C2**) trong MuJoCo. | Chốt đề cương; Kiên viết sâu **Ch.3.2, Ch.4.1, Ch.5.2 (Phiên bản 1)**; Lộc điền khung **Phiên bản 2**; Bảo viết **Ch.2 & Ch.3.1/3.5**. |
| **11/12 – 14/12** | Chạy **RX238 đi ngoài đời thực**, quay video, đo sai số quãng đường/góc (**C2**) & xuất log IMU (**C3**). | Hoàn thiện **Bảng so sánh 3 cột (Bài báo gốc vs Bản 1 vs Bản 2)** ở Ch.5.4; hoàn thiện Ch.1 & Ch.4. |
| **15/12 – 17/12** | Đóng băng code, xuất toàn bộ hình/biểu đồ chất lượng cao. | Hoàn thiện **Ch.5.5 (kết quả RX238 thật)** & **Ch.6 (kế hoạch ghép 2 phiên bản LCVN ở GĐ2)**; ghép bài & chuẩn hóa format Khoa. |
| **18/12 – 19/12** | — | **Gửi GVHD duyệt**; chỉnh sửa ngay theo nhận xét của GVHD. |
| **20/12 – 09:00 21/12** | — | Xuất PDF đúng tên file, **nộp trước 09:00 ngày 21/12/2026**; chuẩn bị slide bảo vệ 20 phút. |
