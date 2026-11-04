"""
navila_server.py

REST API Server phục vụ suy luận mô hình NaVILA (chạy trên Google Colab A100 hoặc GPU Server).
Nhận 8 frame FPV từ môi trường mô phỏng MuJoCo và câu lệnh, trả về hành động chính xác từ LLaMA-3-8B.

Chạy trên Colab:
    python colab/navila_server.py --port 8000 --model-path a8cheng/navila-llama3-8b-8f

Sau đó mở tunnel bằng bore hoặc ngrok để máy local kết nối vào:
    bore local 8000 --to bore.pub
"""

import argparse
import base64
import io
import time
from typing import List, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from PIL import Image

import sys
from unittest.mock import MagicMock
# Mock flash_attn de khong bao gio bi loi InternVisionTower
try:
    import flash_attn
except ImportError:
    mock_fa = MagicMock()
    sys.modules["flash_attn"] = mock_fa
    sys.modules["flash_attn.flash_attn_interface"] = mock_fa
    sys.modules["flash_attn.bert_padding"] = mock_fa

from llava.constants import IMAGE_TOKEN_INDEX
from llava.conversation import SeparatorStyle, conv_templates
from llava.mm_utils import KeywordsStoppingCriteria, get_model_name_from_path, process_images, tokenizer_image_token
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init

app = FastAPI(title="NaVILA Inference Server", version="1.0.0")

# Biến toàn cục lưu model
MODEL = None
TOKENIZER = None
IMAGE_PROCESSOR = None
MODEL_NAME = None


class ActRequest(BaseModel):
    instruction: str
    images_base64: List[str]  # Danh sách 8 ảnh mã hóa base64 JPEG
    num_video_frames: int = 8
    max_new_tokens: int = 64


class ActResponse(BaseModel):
    action_text: str
    latency_ms: float
    peak_vram_gib: float
    status: str = "success"


@app.get("/health")
def health():
    return {
        "status": "ready" if MODEL is not None else "loading",
        "model_name": MODEL_NAME,
        "cuda_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


@app.post("/act", response_model=ActResponse)
def act(req: ActRequest):
    global MODEL, TOKENIZER, IMAGE_PROCESSOR

    if MODEL is None:
        raise HTTPException(status_code=503, detail="Mô hình NaVILA chưa sẵn sàng.")

    if len(req.images_base64) == 0:
        raise HTTPException(status_code=400, detail="Cần ít nhất 1 frame ảnh đầu vào.")

    # Giải mã ảnh từ base64
    images = []
    for b64 in req.images_base64[-req.num_video_frames :]:
        raw_bytes = base64.b64decode(b64)
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        images.append(img)

    # Đảm bảo đủ số frame (pad thêm nếu thiếu)
    while len(images) < req.num_video_frames:
        images.insert(0, Image.new("RGB", (224, 224), (0, 0, 0)))

    # Xây dựng prompt chuẩn NaVILA
    image_token = "<image>\n"
    qs = (
        f"Imagine you are a robot programmed for navigation tasks. You have been given a video "
        f"of historical observations {image_token * (req.num_video_frames - 1)}, and current observation <image>\n. "
        f'Your assigned task is: "{req.instruction}" '
        f"Analyze this series of images to decide your next action, which could be turning left or right by a specific "
        f"degree, moving forward a certain distance, or stop if the task is completed."
    )

    conv = conv_templates["llama_3"].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    t0 = time.perf_counter()

    images_tensor = process_images(images, IMAGE_PROCESSOR, MODEL.config).to(MODEL.device, dtype=torch.float16)
    input_ids = tokenizer_image_token(prompt, TOKENIZER, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0)
    input_ids = input_ids.to(MODEL.device)

    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
    stopping = KeywordsStoppingCriteria([stop_str], TOKENIZER, input_ids)

    with torch.inference_mode():
        output_ids = MODEL.generate(
            input_ids,
            images=images_tensor,
            do_sample=False,
            temperature=0.0,
            max_new_tokens=req.max_new_tokens,
            use_cache=True,
            stopping_criteria=[stopping],
            pad_token_id=TOKENIZER.eos_token_id,
        )

    latency_ms = (time.perf_counter() - t0) * 1000.0

    text = TOKENIZER.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    if text.endswith(stop_str):
        text = text[: -len(stop_str)].strip()

    peak_vram = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0

    return ActResponse(
        action_text=text,
        latency_ms=latency_ms,
        peak_vram_gib=peak_vram,
        status="success",
    )


def load_model(model_path: str):
    global MODEL, TOKENIZER, IMAGE_PROCESSOR, MODEL_NAME
    print(f"[NaVILA Server] Bắt đầu nạp mô hình từ {model_path}...")
    disable_torch_init()
    t0 = time.time()
    MODEL_NAME = get_model_name_from_path(model_path)
    TOKENIZER, MODEL, IMAGE_PROCESSOR, _ = load_pretrained_model(
        model_path, MODEL_NAME, None, device_map="auto"
    )
    print(f"[NaVILA Server] Nạp mô hình hoàn tất trong {time.time() - t0:.1f}s!")


def main():
    parser = argparse.ArgumentParser(description="NaVILA Inference API Server")
    parser.add_argument("--model-path", default="a8cheng/navila-llama3-8b-8f", help="Checkpoint NaVILA hoặc LoRA")
    parser.add_argument("--port", type=int, default=8000, help="Cổng chạy server")
    parser.add_argument("--host", default="0.0.0.0", help="Host IP")
    args = parser.parse_args()

    load_model(args.model_path)
    print(f"[NaVILA Server] Server sẵn sàng lắng nghe tại http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

