"""Smoke test inference NaVILA tren 8 frame render tu MuJoCo (chay tren Colab)."""

import argparse
import time
from pathlib import Path

import torch
from PIL import Image

from llava.constants import IMAGE_TOKEN_INDEX
from llava.conversation import SeparatorStyle, conv_templates
from llava.mm_utils import KeywordsStoppingCriteria, get_model_name_from_path, process_images, tokenizer_image_token
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="a8cheng/navila-llama3-8b-8f")
    parser.add_argument("--frames-dir", default="/content/data/p0_rx238/frames")
    parser.add_argument("--query", default="Move forward 50 cm.")
    parser.add_argument("--num-video-frames", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    paths = sorted(Path(args.frames_dir).glob("*.jpg"))[-args.num_video_frames :]
    assert len(paths) == args.num_video_frames, f"can {args.num_video_frames} frame, co {len(paths)}"
    images = [Image.open(p).convert("RGB") for p in paths]

    disable_torch_init()
    t0 = time.time()
    model_name = get_model_name_from_path(args.model_path)
    tokenizer, model, image_processor, _ = load_pretrained_model(args.model_path, model_name, None)
    print(f"load      : {time.time() - t0:.1f}s")

    image_token = "<image>\n"
    qs = (
        f"Imagine you are a robot programmed for navigation tasks. You have been given a video "
        f"of historical observations {image_token * (args.num_video_frames - 1)}, and current observation <image>\n. "
        f'Your assigned task is: "{args.query}" '
        f"Analyze this series of images to decide your next action, which could be turning left or right by a specific "
        f"degree, moving forward a certain distance, or stop if the task is completed."
    )
    conv = conv_templates["llama_3"].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    images_tensor = process_images(images, image_processor, model.config).to(model.device, dtype=torch.float16)
    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0)
    input_ids = input_ids.to(model.device)
    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
    stopping = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)

    t0 = time.time()
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=images_tensor,
            do_sample=False,
            temperature=0.0,
            max_new_tokens=args.max_new_tokens,
            use_cache=True,
            stopping_criteria=[stopping],
            pad_token_id=tokenizer.eos_token_id,
        )
    latency = time.time() - t0

    text = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    if text.endswith(stop_str):
        text = text[: -len(stop_str)].strip()

    print(f"latency   : {latency:.2f}s")
    print(f"output    : {text}")
    print(f"peak_vram : {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
