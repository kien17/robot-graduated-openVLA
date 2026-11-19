"""Inject a trainable LoRA into the Qwen LLM without wrapping the model.

``inject_adapter_in_model`` keeps the module tree unchanged, so ``HeadBModel``
(which calls ``base_model.model`` / ``get_input_embeddings``) keeps working.
The vision tower is excluded because its MLP also uses ``gate_proj`` names.
"""

from __future__ import annotations

LLM_TARGET_REGEX = (
    r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
)


def inject_head_b_lora(
    model, r: int = 16, alpha: int = 32, dropout: float = 0.0
) -> dict:
    """Inject LoRA in place; only ``lora_`` parameters stay trainable."""
    from peft import LoraConfig, inject_adapter_in_model

    config = LoraConfig(
        r=int(r),
        lora_alpha=int(alpha),
        lora_dropout=float(dropout),
        bias="none",
        target_modules=LLM_TARGET_REGEX,
    )
    inject_adapter_in_model(config, model)
    trainable = 0
    for name, parameter in model.named_parameters():
        is_lora = "lora_" in name
        parameter.requires_grad = is_lora
        if is_lora:
            trainable += parameter.numel()
    if trainable == 0:
        raise RuntimeError("LoRA injection matched no modules")
    return {"r": int(r), "alpha": int(alpha), "dropout": float(dropout)}


def lora_state_dict(model) -> dict:
    return {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
        if "lora_" in key
    }


def load_lora_state(model, state: dict) -> None:
    result = model.load_state_dict(state, strict=False)
    unexpected = [key for key in result.unexpected_keys if "lora_" in key]
    if unexpected:
        raise RuntimeError(f"unexpected LoRA keys: {unexpected[:5]}")
