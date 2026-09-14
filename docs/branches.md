# Phân nhánh Git — Humanoid 17DOF

Tài liệu mô tả **nhiệm vụ của từng nhánh** trong repo `robot-graduated-openVLA`
(fork OpenVLA + lớp robot Otto 17DOF).

## Sơ đồ phân nhánh

```
main (OpenVLA base) ──────────────────────────────── không động đến
  │
  └── chore/add-gitignore  (nhánh TÍCH HỢP — tip chứa tất cả feature)
        │
        ├── feature/refactor   ├── feature/config
        ├── feature/ai         ├── feature/firmware
        │                      ├── feature/server
        └── ...                └── feature/docs
```

Quy ước: mỗi `feature/*` là **đỉnh nhánh** trỏ vào đúng commit của feature đó trong
chuỗi lịch sử tuyến tính — tức nhánh kế thừa toàn bộ các commit đứng trước nó, nên
tự nó vẫn chạy được (dependency đầy đủ). `chore/add-gitignore` = nhánh tổng hợp toàn
bộ (đỉnh cuối chuỗi).

## Nhiệm vụ từng nhánh

| Nhánh | Tip commit | Nhiệm vụ |
|---|---|---|
| `main` | `1e6f2be` | **Nền OpenVLA gốc** — giữ nguyên như upstream, không chứa code otto. Dùng để đối chiếu / upgrade upstream. |
| `chore/add-gitignore` | `5f066f9` | **Nhánh tích hợp (integration)** — toàn bộ hệ thống chạy được: models checkpoints/logs bị untrack, gitignore phân loại tài nguyên lớn, đủ mọi feature. Đây là nơi build/test thực tế. |
| `feature/refactor` | `4c430b7` | **Di dời kiến trúc** — chuyển toàn bộ layer robot (hardware, simulation, tests, runner) vào cây `features/`, chuẩn hóa ~80 import (`from ai.*` → `from features.ai.*`) và đường dẫn depth-based (hub, servo_ctrl, otto_env, gen_config). Tách code otto khỏi scripts upstream. |
| `feature/ai` | `835f3b5` | **Lớp AI** — inference server, language pipeline (ASR/Qwen2.5/TTS), memory (episodic/semantic/working/procedural), sleep manager, safety monitor, event_bus; `features/__init__.py`. Không phụ thuộc hardware/simulation nên có thể phát triển độc lập. |
| `feature/config` | `db42018` | **Cấu hình 17DOF 1 nguồn** — `features/configs/robot_config.yaml` là nguồn duy nhất; `robot17_joints.json` (sinh ra) chỉ phục vụ hub/web/tooling. |
| `feature/firmware` | `17c6b73` | **Firmware ESP32-S3** — sketch `Humanoid17` (bridge-only WebSocket client: Comms, ServoDriver, MotionPlayer, Sensors, Safety) + tool `gen_config.py` sinh header C từ YAML. |
| `feature/server` | `767d9ce` | **Hub + Web panel + giao thức** — `hub.py` (aiohttp, route `/ws/robot`, `/ws/web`, `/`), `web/index.html`, và `docs/protocol.md` (giao thức JSON giữa firmware ↔ hub ↔ web). |
| `feature/docs` | `5f066f9` | **Tài liệu** — `README_otto.md`, đồng bộ đường dẫn `features/` trong protocol/README/report/comments firmware, và bản đồ nhánh này. |

## Luồng làm việc đề xuất

1. **Phát triển 1 feature** → checkout nhánh tương ứng (`git checkout feature/ai`...),
   commit vào đó.
2. **Đưa feature vào nhánh tích hợp** → `git checkout chore/add-gitignore && git merge feature/<x>`
   (thường là fast-forward vì feature đứng trước trong chuỗi).
3. **Muốn xem riêng 1 lớp** → `git checkout feature/<x>` — repo chỉ có đúng phạm vi
   lớp đó trên nền chuỗi phía trước.
4. **Kiểm chứng build** → luôn chạy trên `chore/add-gitignore`.

## Quy tắc giữ chuỗi sạch

- Không sửa `main` (nền upstream).
- Giữ thứ tự dependency: `ai → refactor → config → firmware → server → docs`
  (commit sau chỉ nên tham chiếu cấu trúc đã có từ commit trước).
- Nếu đã push nhánh feature, mọi thao tác viết lại lịch sử (rebase/amend/force-push)
  phải thông báo với cả nhóm vì các nhánh khác kế thừa cùng chuỗi commit.
- `models/checkpoints*`, `models/logs*`, `docs/conversation_history.md` → gitignore,
  không commit.