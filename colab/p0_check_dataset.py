"""Kiem tra mixture rx238 + doc thu 1 sample truoc khi train (chay tren Colab)."""

import os

os.environ.setdefault("RX238_DATA_ROOT", "/content/data/p0_rx238")

import torch
from flash_attn import flash_attn_func
from transformers import AutoTokenizer, SiglipImageProcessor

from llava.data.dataset import LazyVLNCEDataset
from llava.train.args import DataArguments, TrainingArguments


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(
        "a8cheng/navila-llama3-8b-8f", subfolder="llm", use_fast=False, legacy=False
    )
    processor = SiglipImageProcessor.from_pretrained("google/siglip-so400m-patch14-384")
    data_args = DataArguments(
        data_path=os.path.join(os.environ["RX238_DATA_ROOT"], "annotations.json"),
        image_folder=os.environ["RX238_DATA_ROOT"],
        data_mixture="rx238",
        num_video_frames=8,
        image_aspect_ratio="resize",
        is_multimodal=True,
    )
    data_args.image_processor = processor
    training_args = TrainingArguments(output_dir="/content/tmp_check", bf16=True, report_to=[])

    q = torch.randn(2, 64, 8, 64, device="cuda", dtype=torch.float16, requires_grad=True)
    print("flash_attn", tuple(flash_attn_func(q, q, q).shape))

    dataset = LazyVLNCEDataset(
        data_path=data_args.data_path,
        image_folder=data_args.image_folder,
        tokenizer=tokenizer,
        data_args=data_args,
        training_args=training_args,
    )
    sample = dataset[0]
    print("len       ", len(dataset))
    print("input_ids ", tuple(sample["input_ids"].shape))
    print("image     ", tuple(sample["image"].shape), sample["image"].dtype)
    labels = sample["input_ids"][sample["labels"] != -100]
    print("label     ", tokenizer.decode(labels)[:200])
    print("torch cuda", torch.cuda.is_available())


if __name__ == "__main__":
    main()
