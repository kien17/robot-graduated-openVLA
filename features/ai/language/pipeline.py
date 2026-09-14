"""Language Pipeline - ASR (STT), LLM (Qwen2.5-1.5B-Instruct), TTS. All models FROZEN during RL."""
import time
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass


@dataclass
class LanguageConfig:
    asr_model: str = "whisper-small"
    llm_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    tts_model: str = "bark-small"
    device: str = "cuda"
    max_context_tokens: int = 2048
    response_max_tokens: int = 256


class ASREngine:
    """Speech-to-text engine (frozen pre-trained)."""

    def __init__(self, model_name: str = "whisper-small", device: str = "cuda"):
        self.model_name = model_name
        self.device = device
        self.model = None
        self.is_loaded = False

    def load(self) -> bool:
        try:
            import whisper
            self.model = whisper.load_model(self.model_name, device=self.device)
            self.is_loaded = True
            print(f"  ASR ({self.model_name}) loaded on {self.device}")
            return True
        except ImportError:
            print(f"  ASR: whisper not installed, using mock")
            return False
        except Exception as e:
            print(f"  ASR: {e}, using mock")
            return False

    def transcribe(self, audio_data) -> str:
        if self.model is None:
            return "[mock transcription]"
        try:
            result = self.model.transcribe(audio_data)
            return result.get("text", "")
        except Exception as e:
            print(f"ASR error: {e}")
            return ""


class LLMEngine:
    """LLM engine - Qwen2.5-1.5B-Instruct (frozen during RL, fine-tuned during sleep)."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-1.5B-Instruct", device: str = "cuda"):
        self.model_name = model_name
        self.device = device
        self.model = None
        self.tokenizer = None
        self.is_loaded = False
        self.system_prompt = (
            "You are Otto, a helpful humanoid robot assistant. "
            "Be concise and action-oriented. When asked to do something physical, "
            "respond with what action you will take."
        )

    def load(self) -> bool:
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            import torch

            print(f"  Loading LLM: {self.model_name}...")

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, trust_remote_code=True
            )

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                device_map="auto",
                torch_dtype=torch.float16,
                trust_remote_code=True,
            ).eval()

            self.is_loaded = True
            print(f"  LLM ({self.model_name}) loaded on {self.device}")
            return True

        except Exception as e:
            print(f"  LLM: {e}, using mock")
            self.is_loaded = False
            return False

    def generate(self, user_text: str, context: str = "", max_tokens: int = 256) -> str:
        if self.model is None:
            return self._mock_response(user_text)

        try:
            import torch

            messages = [
                {"role": "system", "content": self.system_prompt},
            ]

            if context:
                messages.append({"role": "system", "content": f"Current context:\n{context}"})

            # Add recent dialogue as history
            messages.append({"role": "user", "content": user_text})

            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True,
                )

            generated = outputs[0][inputs["input_ids"].shape[1]:]
            response = self.tokenizer.decode(generated, skip_special_tokens=True)
            return response.strip()

        except Exception as e:
            print(f"LLM error: {e}")
            return self._mock_response(user_text)

    def _mock_response(self, user_text: str) -> str:
        text = user_text.lower()
        if "hello" in text or "hi" in text:
            return "Hello! I'm Otto. How can I help you?"
        elif "pick" in text:
            return "I'll pick that up for you."
        elif "walk" in text:
            return "Walking forward now."
        elif "stop" in text:
            return "Stopping immediately."
        elif "name" in text:
            return "I'm Otto, your humanoid robot assistant."
        elif "what" in text and "you" in text:
            return "I'm a humanoid robot powered by OpenVLA and Qwen2.5."
        else:
            return f"I understand: '{user_text}'. Let me work on that."


class TTSEngine:
    """Text-to-speech engine (frozen)."""

    def __init__(self, model_name: str = "bark-small", device: str = "cuda"):
        self.model_name = model_name
        self.device = device
        self.model = None
        self.is_loaded = False

    def load(self) -> bool:
        try:
            from transformers import BarkModel
            self.model = BarkModel.from_pretrained("suno/bark-small").to(self.device)
            self.is_loaded = True
            print(f"  TTS ({self.model_name}) loaded")
            return True
        except Exception as e:
            print(f"  TTS: not available ({e}), using mock")
            return False

    def synthesize(self, text: str) -> Optional[Any]:
        if self.model is None:
            return None
        try:
            from transformers import BarkProcessor
            processor = BarkProcessor.from_pretrained("suno/bark-small")
            inputs = processor(text, return_tensors="pt").to(self.device)
            audio = self.model.generate(**inputs)
            return audio
        except Exception as e:
            print(f"TTS error: {e}")
            return None


class LanguagePipeline:
    """
    Complete language pipeline: ASR -> LLM (Qwen2.5-1.5B-Instruct) -> TTS.
    All models FROZEN during RL training.
    """

    def __init__(self, config: LanguageConfig = None):
        self.config = config or LanguageConfig()
        self.asr = ASREngine(self.config.asr_model, self.config.device)
        self.llm = LLMEngine(self.config.llm_model, self.config.device)
        self.tts = TTSEngine(self.config.tts_model, self.config.device)
        self.dialogue_history: List[Tuple[str, str]] = []

    def initialize(self) -> Dict[str, bool]:
        results = {
            "asr": self.asr.load(),
            "llm": self.llm.load(),
            "tts": self.tts.load(),
        }
        return results

    def process(self, audio_input=None, text_input: str = None, context: str = "") -> Dict[str, Any]:
        start = time.time()

        # ASR
        if audio_input is not None and text_input is None:
            text = self.asr.transcribe(audio_input)
        elif text_input is not None:
            text = text_input
        else:
            text = ""

        # LLM (Qwen2.5-1.5B-Instruct)
        response = self.llm.generate(text, context)

        # Store dialogue
        self.dialogue_history.append((text, response))
        if len(self.dialogue_history) > 50:
            self.dialogue_history = self.dialogue_history[-50:]

        # TTS
        audio_output = self.tts.synthesize(response)

        latency = time.time() - start

        return {
            "user_text": text,
            "response": response,
            "audio_output": audio_output,
            "latency_ms": latency * 1000,
        }

    def get_dialogue_history(self, n: int = 10) -> List[Tuple[str, str]]:
        return self.dialogue_history[-n:]

    def get_status(self) -> Dict[str, Any]:
        return {
            "asr_loaded": self.asr.is_loaded,
            "llm_loaded": self.llm.is_loaded,
            "llm_model": self.config.llm_model,
            "tts_loaded": self.tts.is_loaded,
            "dialogue_turns": len(self.dialogue_history),
        }


if __name__ == "__main__":
    pipe = LanguagePipeline()
    status = pipe.initialize()
    print(f"\nInit status: {status}")

    # Test conversations
    tests = [
        "Hello robot, what is your name?",
        "Pick up the red cup please",
        "Walk forward",
        "What are you?",
        "Stop!",
    ]

    for t in tests:
        result = pipe.process(text_input=t)
        print(f"\nYou: {result['user_text']}")
        print(f"Robot: {result['response']}")
        print(f"  Latency: {result['latency_ms']:.0f}ms")

    print(f"\nPipeline status: {pipe.get_status()}")
