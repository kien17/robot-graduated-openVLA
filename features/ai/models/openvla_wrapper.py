"""OpenVLA Wrapper - Simplified interface for robot control."""
import numpy as np
from PIL import Image
from typing import Optional, Dict, Any


class OpenVLAWrapper:
    """Wrapper for OpenVLA model with mock fallback."""

    def __init__(self, model_path: str = "openvla/openvla-7b", device: str = "cuda", use_flash_attention: bool = True):
        self.model_path = model_path
        self.device = device
        self.use_flash_attention = use_flash_attention
        self.model = None
        self.processor = None
        self.norm_stats = {}

    def load_model(self):
        """Load OpenVLA, auto-fallback to mock if deps missing."""
        try:
            import torch
            import torchvision
            from transformers import AutoModelForVision2Seq, AutoProcessor

            print(f"Loading OpenVLA from {self.model_path}...")

            self.processor = AutoProcessor.from_pretrained(
                self.model_path, trust_remote_code=True
            )

            attn_impl = "flash_attention_2" if self.use_flash_attention else "sdpa"
            self.model = AutoModelForVision2Seq.from_pretrained(
                self.model_path,
                attn_implementation=attn_impl,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
            ).to(self.device)

            print("OpenVLA loaded successfully!")
            return True

        except ImportError as e:
            print(f"transformers not installed ({e}). Using mock mode.")
            self._load_mock()
            return False
        except Exception as e:
            print(f"Error loading model: {e}")
            self._load_mock()
            return False

    def _load_mock(self):
        """Load mock model for testing."""
        print("Using MOCK model (no GPU required)")
        self.model = "mock"
        self.processor = "mock"

    def predict_action(
        self,
        image: Image.Image,
        instruction: str,
        unnorm_key: Optional[str] = None,
        do_sample: bool = False,
    ) -> np.ndarray:
        if self.model == "mock":
            return self._mock_predict()

        try:
            import torch
            prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
            inputs = self.processor(prompt, image).to(self.device, dtype=torch.bfloat16)
            with torch.inference_mode():
                action = self.model.predict_action(
                    **inputs, unnorm_key=unnorm_key, do_sample=do_sample,
                )
            return action
        except Exception as e:
            print(f"Prediction error: {e}")
            return self._mock_predict()

    def _mock_predict(self) -> np.ndarray:
        return np.random.uniform(-0.5, 0.5, size=17).astype(np.float32)

    def predict_action_chunk(
        self,
        image: Image.Image,
        instruction: str,
        horizon: int = 10,
        unnorm_key: Optional[str] = None,
    ) -> np.ndarray:
        """Predict N future actions (action chunking)."""
        if self.model == "mock":
            base = self._mock_predict()
            noise = np.random.uniform(-0.05, 0.05, size=(horizon, 17)).astype(np.float32)
            return np.tile(base, (horizon, 1)) + noise

        try:
            import torch
            prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
            inputs = self.processor(prompt, image).to(self.device, dtype=torch.bfloat16)
            with torch.inference_mode():
                actions = self.model.predict_action_chunk(
                    **inputs, horizon=horizon, unnorm_key=unnorm_key,
                )
            return actions
        except AttributeError:
            single = self.predict_action(image, instruction, unnorm_key)
            return np.tile(single, (horizon, 1))
        except Exception as e:
            print(f"Action chunking error: {e}")
            return np.tile(self._mock_predict(), (horizon, 1))

    def set_norm_stats(self, dataset_name: str, stats: Dict[str, np.ndarray]):
        self.norm_stats[dataset_name] = stats

    def get_info(self) -> Dict[str, Any]:
        return {
            "model_path": self.model_path,
            "device": self.device,
            "loaded": self.model is not None,
            "mock_mode": self.model == "mock",
            "action_dim": 17,
        }


_vla_instance = None

def get_vla(model_path: str = "openvla/openvla-7b") -> OpenVLAWrapper:
    global _vla_instance
    if _vla_instance is None:
        _vla_instance = OpenVLAWrapper(model_path)
        _vla_instance.load_model()
    return _vla_instance


if __name__ == "__main__":
    vla = OpenVLAWrapper()
    vla.load_model()
    test_image = Image.new("RGB", (224, 224), color="blue")
    action = vla.predict_action(test_image, "pick up the red cup")
    print(f"Action: {action}")
    chunk = vla.predict_action_chunk(test_image, "pick up the red cup", horizon=5)
    print(f"Action chunk shape: {chunk.shape}")
    print(f"Info: {vla.get_info()}")
