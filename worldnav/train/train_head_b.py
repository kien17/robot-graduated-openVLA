"""Train the Head B regression head on frozen Qwen2.5-VL features."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from worldnav.data.lcvn_dataset import LCVNDataset, make_collator
from worldnav.models.prompt import load_source_stats
from worldnav.train.head_b_loss import (
    action_frame_loss,
    frf_proxy_loss,
    metric_aware_loss,
)
from worldnav.models.regression_head import (
    HeadBModel,
    TrajectoryRegressionHead,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", required=True, type=Path)
    parser.add_argument("--val-manifest", type=Path, default=None)
    parser.add_argument(
        "--model-name", default="Qwen/Qwen2.5-VL-3B-Instruct"
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-stats", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--depth-root", type=Path, default=None)
    parser.add_argument("--depth-image-size", type=int, default=224)
    parser.add_argument("--max-poses", type=int, default=32)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--head-hidden-dim", type=int, default=0)
    parser.add_argument("--head-blocks", type=int, default=2)
    parser.add_argument("--head-dropout", type=float, default=0.1)
    parser.add_argument("--temporal-layers", type=int, default=0)
    parser.add_argument("--temporal-heads", type=int, default=8)
    parser.add_argument("--stop-weight", type=float, default=1.0)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument(
        "--skip-samples",
        type=int,
        default=0,
        help="Skip the first N samples of the epoch's shuffled order. "
        "Use with --init-checkpoint to continue a saved run without trainer state.",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Initialize head and LoRA weights from an existing head_b.pt.",
    )
    parser.add_argument("--lora-adapter", type=Path, default=None)
    parser.add_argument(
        "--train-lora",
        action="store_true",
        help="Inject a NEW trainable LoRA into the Qwen LLM and train it "
        "end-to-end together with the regression head.",
    )
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument(
        "--metric-loss",
        action="store_true",
        help="Add step-delta, asymmetric length and heading loss terms.",
    )
    parser.add_argument("--step-weight", type=float, default=1.0)
    parser.add_argument("--length-weight", type=float, default=0.5)
    parser.add_argument("--heading-weight", type=float, default=0.5)
    parser.add_argument("--over-multiplier", type=float, default=2.5)
    parser.add_argument(
        "--action-loss",
        action="store_true",
        help="Add local action-consistency and endpoint losses.",
    )
    parser.add_argument("--action-weight", type=float, default=1.0)
    parser.add_argument("--endpoint-weight", type=float, default=1.0)
    parser.add_argument(
        "--frf-loss",
        action="store_true",
        help="Add span-normalized soft-max deviation loss (FRF proxy).",
    )
    parser.add_argument("--frf-weight", type=float, default=0.5)
    parser.add_argument("--frf-beta", type=float, default=4.0)
    parser.add_argument("--mirror-prob", type=float, default=0.0)
    parser.add_argument(
        "--grad-checkpoint",
        action="store_true",
        help="Enable gradient checkpointing on the VLM backbone (for 7B).",
    )
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _strategy_kwargs() -> dict:
    parameters = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in parameters:
        return {"eval_strategy": "no", "save_strategy": "steps"}
    return {"evaluation_strategy": "no", "save_strategy": "steps"}


def _warmup_steps(args: argparse.Namespace, dataset_size: int) -> int:
    if args.warmup_steps > 0:
        return args.warmup_steps
    steps_per_epoch = max(
        1,
        dataset_size // max(1, args.batch_size * args.grad_accum),
    )
    return max(
        1,
        int(round(steps_per_epoch * args.epochs * args.warmup_ratio)),
    )


def infer_hidden_size(model) -> int:
    config = model.config
    if hasattr(config, "hidden_size"):
        return int(config.hidden_size)
    text_config = getattr(config, "text_config", None)
    if text_config is not None and hasattr(text_config, "hidden_size"):
        return int(text_config.hidden_size)
    raise ValueError("cannot infer Qwen hidden size from model config")


def load_base_model(args: argparse.Namespace):
    processor = AutoProcessor.from_pretrained(
        args.model_name, trust_remote_code=True
    )
    dtype = torch.float32 if args.no_bf16 else torch.bfloat16
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    if args.lora_adapter is not None:
        from peft import PeftModel

        base_model = PeftModel.from_pretrained(
            base_model, str(args.lora_adapter)
        ).merge_and_unload()
    base_model.config.use_cache = False
    for parameter in base_model.parameters():
        parameter.requires_grad = False
    lora_config = None
    if args.train_lora:
        from worldnav.models.lora_utils import inject_head_b_lora

        lora_config = inject_head_b_lora(
            base_model, r=args.lora_r, alpha=args.lora_alpha, dropout=0.0
        )
    if args.grad_checkpoint:
        base_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()
    base_model.eval()
    return base_model, processor, lora_config


class IndexListSampler(Sampler):
    """Yield a fixed list of dataset indices in order."""

    def __init__(self, indices: list[int]) -> None:
        self.indices = list(indices)

    def __iter__(self):
        return iter(self.indices)

    def __len__(self) -> int:
        return len(self.indices)


class HeadBTrainer(Trainer):
    """SmoothL1 pose loss + BCE stop loss (+ optional metric-aware terms)."""

    def __init__(
        self,
        *args,
        stop_weight: float = 1.0,
        metric_loss: bool = False,
        loss_kwargs: dict | None = None,
        action_loss: bool = False,
        action_weight: float = 1.0,
        action_kwargs: dict | None = None,
        frf_loss: bool = False,
        frf_weight: float = 0.5,
        frf_beta: float = 4.0,
        skip_samples: int = 0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.stop_weight = float(stop_weight)
        self.metric_loss = bool(metric_loss)
        self.loss_kwargs = loss_kwargs or {}
        self.action_loss = bool(action_loss)
        self.action_weight = float(action_weight)
        self.action_kwargs = action_kwargs or {}
        self.frf_loss = bool(frf_loss)
        self.frf_weight = float(frf_weight)
        self.frf_beta = float(frf_beta)
        self.skip_samples = int(skip_samples)

    def get_train_dataloader(self) -> DataLoader:
        loader = super().get_train_dataloader()
        if self.skip_samples <= 0:
            return loader
        all_indices = list(loader.sampler)
        if self.skip_samples >= len(all_indices):
            raise ValueError(
                f"skip_samples={self.skip_samples} >= samples={len(all_indices)}"
            )
        remaining = all_indices[self.skip_samples :]
        print(
            json.dumps(
                {
                    "train_skip_samples": self.skip_samples,
                    "remaining_samples": len(remaining),
                }
            ),
            flush=True,
        )
        kwargs = {
            "dataset": loader.dataset,
            "batch_size": self._train_batch_size,
            "sampler": IndexListSampler(remaining),
            "collate_fn": loader.collate_fn,
            "num_workers": loader.num_workers,
            "pin_memory": loader.pin_memory,
            "drop_last": self.args.dataloader_drop_last,
            "timeout": loader.timeout,
            "worker_init_fn": loader.worker_init_fn,
            "persistent_workers": loader.persistent_workers,
            "multiprocessing_context": loader.multiprocessing_context,
        }
        if loader.prefetch_factor is not None:
            kwargs["prefetch_factor"] = loader.prefetch_factor
        return DataLoader(**kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        poses = inputs.pop("poses")
        valid = inputs.pop("valid")
        stop = inputs.pop("stop")
        outputs = model(**inputs)
        predicted_poses = outputs[..., :3]
        predicted_stop = outputs[..., 3]

        pose_loss = F.smooth_l1_loss(
            predicted_poses, poses, reduction="none"
        ).mean(dim=-1)
        pose_loss = (pose_loss * valid).sum() / valid.sum().clamp(min=1.0)
        stop_loss = F.binary_cross_entropy_with_logits(
            predicted_stop, stop
        )
        loss = pose_loss + self.stop_weight * stop_loss
        extra = None
        if self.metric_loss:
            extra = metric_aware_loss(
                predicted_poses, poses, valid, **self.loss_kwargs
            )
            loss = loss + extra["total"]
        extra_action = None
        if self.action_loss:
            extra_action = action_frame_loss(
                predicted_poses, poses, valid, **self.action_kwargs
            )
            loss = loss + self.action_weight * extra_action["total"]
        extra_frf = None
        if self.frf_loss:
            extra_frf = frf_proxy_loss(
                predicted_poses, poses, valid, beta=self.frf_beta
            )
            loss = loss + self.frf_weight * extra_frf["total"]
        if return_outputs:
            logs = {
                "loss": loss.detach(),
                "pose_loss": pose_loss.detach(),
                "stop_loss": stop_loss.detach(),
            }
            if extra is not None:
                logs["metric_loss"] = extra["total"].detach()
            if extra_action is not None:
                logs["action_loss"] = extra_action["action"]
                logs["endpoint_loss"] = extra_action["endpoint"]
            if extra_frf is not None:
                logs["frf_loss"] = extra_frf["frf_proxy"]
            return loss, logs
        return loss


def build_checkpoint_payload(
    args: argparse.Namespace,
    head: TrajectoryRegressionHead,
    base_model,
    lora_config: dict | None,
    hidden_size: int,
) -> dict:
    payload = {
        "model_name": args.model_name,
        "hidden_size": hidden_size,
        "num_queries": args.max_poses,
        "head_hidden_dim": args.head_hidden_dim or hidden_size,
        "head_blocks": args.head_blocks,
        "head_dropout": args.head_dropout,
        "head_state_dict": head.state_dict(),
        "lora_adapter": (
            str(args.lora_adapter) if args.lora_adapter else None
        ),
        "image_size": args.image_size,
        "temporal_layers": int(getattr(args, "temporal_layers", 0)),
        "temporal_heads": int(getattr(args, "temporal_heads", 8)),
        "use_depth": getattr(args, "depth_root", None) is not None,
        "depth_image_size": int(getattr(args, "depth_image_size", 224)),
    }
    if lora_config is not None:
        from worldnav.models.lora_utils import lora_state_dict

        payload["lora_config"] = lora_config
        payload["lora_state_dict"] = lora_state_dict(base_model)
    return payload


def save_checkpoint(
    path: Path,
    args: argparse.Namespace,
    head: TrajectoryRegressionHead,
    base_model,
    lora_config: dict | None,
    hidden_size: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        build_checkpoint_payload(
            args, head, base_model, lora_config, hidden_size
        ),
        path,
    )


class HeadBSaveCallback(TrainerCallback):
    def __init__(
        self,
        output_dir: Path,
        save_steps: int,
        args: argparse.Namespace,
        head: TrajectoryRegressionHead,
        base_model,
        lora_config: dict | None,
        hidden_size: int,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.save_steps = int(save_steps)
        self.train_args = args
        self.head = head
        self.base_model = base_model
        self.lora_config = lora_config
        self.hidden_size = hidden_size

    def on_step_end(self, args, state, control, **kwargs):
        if self.save_steps <= 0 or state.global_step == 0:
            return
        if state.global_step % self.save_steps != 0:
            return
        try:
            save_checkpoint(
                self.output_dir / "head_b.pt",
                self.train_args,
                self.head,
                self.base_model,
                self.lora_config,
                self.hidden_size,
            )
            print(
                json.dumps(
                    {"saved_step": state.global_step, "path": str(self.output_dir)}
                ),
                flush=True,
            )
        except Exception as exc:
            print(
                json.dumps(
                    {"save_error": str(exc), "step": state.global_step}
                ),
                flush=True,
            )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    source_stats = load_source_stats(args.source_stats)

    base_model, processor, lora_config = load_base_model(args)
    hidden_size = infer_hidden_size(base_model)
    head = TrajectoryRegressionHead(
        hidden_size=hidden_size,
        num_queries=args.max_poses,
        hidden_dim=args.head_hidden_dim or hidden_size,
        num_blocks=args.head_blocks,
        dropout=args.head_dropout,
        temporal_layers=args.temporal_layers,
        temporal_heads=args.temporal_heads,
    )
    model = HeadBModel(base_model, head, num_queries=args.max_poses)
    if args.init_checkpoint is not None:
        payload = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        head.load_state_dict(payload["head_state_dict"])
        if payload.get("lora_state_dict") and lora_config is not None:
            from worldnav.models.lora_utils import load_lora_state

            load_lora_state(base_model, payload["lora_state_dict"])
            print(json.dumps({"loaded_lora": str(args.init_checkpoint)}))
        print(json.dumps({"loaded_head": str(args.init_checkpoint)}))

    train_dataset = LCVNDataset(
        args.train_manifest,
        processor,
        mode="head_b",
        max_poses=args.max_poses,
        image_size=args.image_size,
        source_stats=source_stats,
        limit=args.limit,
        mirror_prob=args.mirror_prob,
        depth_root=args.depth_root,
        depth_image_size=args.depth_image_size,
    )
    collator = make_collator(
        processor, mode="head_b", max_length=args.max_seq_len
    )

    if args.dry_run:
        sample_count = min(args.batch_size, len(train_dataset))
        batch = collator(
            [train_dataset[index] for index in range(sample_count)]
        )
        print(
            json.dumps(
                {key: list(value.shape) for key, value in batch.items()},
                indent=2,
            )
        )
        for key in ("poses", "valid", "stop"):
            batch.pop(key, None)
        model.eval()
        with torch.inference_mode():
            output = model(**batch)
        print(json.dumps({"output_shape": list(output.shape)}))
        return

    eval_dataset = None
    if args.val_manifest is not None:
        eval_dataset = LCVNDataset(
            args.val_manifest,
            processor,
            mode="head_b",
            max_poses=args.max_poses,
            image_size=args.image_size,
            source_stats=source_stats,
            limit=args.val_limit,
            mirror_prob=0.0,
            depth_root=args.depth_root,
            depth_image_size=args.depth_image_size,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    warmup_steps = _warmup_steps(args, len(train_dataset))
    strategy = _strategy_kwargs()
    strategy["save_strategy"] = "no"
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=not args.no_bf16,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=args.num_workers,
        log_level="info",
        **strategy,
    )
    trainer = HeadBTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        stop_weight=args.stop_weight,
        metric_loss=args.metric_loss,
        loss_kwargs={
            "step_weight": args.step_weight,
            "length_weight": args.length_weight,
            "heading_weight": args.heading_weight,
            "over_multiplier": args.over_multiplier,
        },
        action_loss=args.action_loss,
        action_weight=args.action_weight,
        action_kwargs={"endpoint_weight": args.endpoint_weight},
        frf_loss=args.frf_loss,
        frf_weight=args.frf_weight,
        frf_beta=args.frf_beta,
        skip_samples=args.skip_samples,
        callbacks=[
            HeadBSaveCallback(
                args.output_dir,
                args.save_steps,
                args,
                head,
                base_model,
                lora_config,
                hidden_size,
            )
        ],
    )
    trainer.train(resume_from_checkpoint=args.resume)
    processor.save_pretrained(str(args.output_dir))
    save_checkpoint(
        args.output_dir / "head_b.pt",
        args,
        head,
        base_model,
        lora_config,
        hidden_size,
    )
    print(json.dumps({"saved": str(args.output_dir)}))


if __name__ == "__main__":
    main()
