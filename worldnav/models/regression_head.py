"""OFT-style regression head (Head B) and Qwen2.5-VL wrapper."""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - local CPU-only machine
    torch = None
    nn = None
    _HAS_TORCH = False


if _HAS_TORCH:

    class MLPResNetBlock(nn.Module):
        """Pre-LayerNorm MLP block with a residual connection."""

        def __init__(self, dim: int) -> None:
            super().__init__()
            self.ffn = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim),
                nn.ReLU(),
            )

        def forward(self, x):
            return x + self.ffn(x)

    class MLPResNet(nn.Module):
        """MLP with residual blocks, applied to the last dimension."""

        def __init__(
            self,
            num_blocks: int,
            input_dim: int,
            hidden_dim: int,
            output_dim: int,
        ) -> None:
            super().__init__()
            self.layer_norm1 = nn.LayerNorm(input_dim)
            self.fc1 = nn.Linear(input_dim, hidden_dim)
            self.relu = nn.ReLU()
            self.blocks = nn.ModuleList(
                [MLPResNetBlock(hidden_dim) for _ in range(num_blocks)]
            )
            self.layer_norm2 = nn.LayerNorm(hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, output_dim)

        def forward(self, x):
            x = self.layer_norm1(x)
            x = self.relu(self.fc1(x))
            for block in self.blocks:
                x = block(x)
            x = self.layer_norm2(x)
            return self.fc2(x)

    class TrajectoryRegressionHead(nn.Module):
        """Learnable query tokens followed by an MLP that predicts x, y, yaw, stop."""

        def __init__(
            self,
            hidden_size: int,
            num_queries: int = 32,
            hidden_dim: int | None = None,
            num_blocks: int = 2,
            dropout: float = 0.1,
            out_dim: int = 4,
            temporal_layers: int = 0,
            temporal_heads: int = 8,
        ) -> None:
            super().__init__()
            if hidden_size <= 0:
                raise ValueError("hidden_size must be positive")
            if num_queries <= 0:
                raise ValueError("num_queries must be positive")
            if temporal_layers < 0:
                raise ValueError("temporal_layers must be non-negative")
            if temporal_heads <= 0:
                raise ValueError("temporal_heads must be positive")
            if temporal_layers > 0 and hidden_size % temporal_heads:
                raise ValueError("hidden_size must be divisible by temporal_heads")
            self.hidden_size = int(hidden_size)
            self.num_queries = int(num_queries)
            self.out_dim = int(out_dim)
            self.query_tokens = nn.Parameter(
                torch.randn(num_queries, hidden_size) * 0.02
            )
            self.dropout = nn.Dropout(float(dropout))
            self.temporal_encoder = None
            if temporal_layers > 0:
                self.step_pos_embed = nn.Parameter(
                    torch.randn(1, num_queries, hidden_size) * 0.02
                )
                layer = nn.TransformerEncoderLayer(
                    d_model=hidden_size,
                    nhead=temporal_heads,
                    dim_feedforward=hidden_size * 2,
                    dropout=float(dropout),
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.temporal_encoder = nn.TransformerEncoder(
                    layer, num_layers=int(temporal_layers)
                )
            self.model = MLPResNet(
                num_blocks=num_blocks,
                input_dim=hidden_size,
                hidden_dim=hidden_dim or hidden_size,
                output_dim=out_dim,
            )

        def forward(self, hidden_states):
            """Map ``(B, Q, H)`` query hidden states to ``(B, Q, out_dim)``."""
            if self.temporal_encoder is not None:
                hidden_states = self.temporal_encoder(
                    hidden_states + self.step_pos_embed
                )
            return self.model(self.dropout(hidden_states))

        def split_outputs(self, outputs):
            """Split the head output into poses ``(B,Q,3)`` and stop logits."""
            return outputs[..., :3], outputs[..., 3]

    class HeadBModel(nn.Module):
        """Wrap a Qwen2.5-VL model and append learned queries to its input."""

        def __init__(
            self,
            base_model,
            head: TrajectoryRegressionHead,
            num_queries: int | None = None,
        ) -> None:
            super().__init__()
            self.base_model = base_model
            self.head = head
            self.num_queries = int(
                num_queries if num_queries is not None else head.num_queries
            )
            try:
                self.head.to(next(base_model.parameters()).device)
            except StopIteration:
                pass

        def train(self, mode: bool = True):
            super().train(mode)
            if mode and getattr(self.base_model, "is_gradient_checkpointing", False):
                self.base_model.train(True)
            else:
                self.base_model.eval()
            self.head.train(mode)
            return self

        def _image_token_id(self):
            config = self.base_model.config
            for source in (config, getattr(config, "text_config", None)):
                if source is not None and hasattr(source, "image_token_id"):
                    return int(source.image_token_id)
            return None

        def forward(
            self,
            input_ids=None,
            attention_mask=None,
            pixel_values=None,
            image_grid_thw=None,
            **kwargs,
        ):
            device = next(self.base_model.parameters()).device
            if input_ids is not None:
                input_ids = input_ids.to(device)
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            inputs_embeds = self.base_model.get_input_embeddings()(input_ids)

            # Merge visual features before appending query tokens.  Qwen's
            # multimodal model uses the image-token mask over ``input_ids``;
            # appending queries first would make that mask the wrong length.
            if pixel_values is not None:
                visual = getattr(self.base_model, "visual", None)
                if visual is None:
                    visual = self.base_model.model.visual
                pixel_values = pixel_values.to(
                    device=inputs_embeds.device,
                    dtype=inputs_embeds.dtype,
                )
                if image_grid_thw is not None:
                    image_grid_thw = image_grid_thw.to(inputs_embeds.device)
                image_output = visual(
                    pixel_values, grid_thw=image_grid_thw
                )
                if hasattr(image_output, "last_hidden_state"):
                    image_embeds = image_output.last_hidden_state
                elif isinstance(image_output, (tuple, list)):
                    image_embeds = image_output[0]
                else:
                    image_embeds = image_output
                image_token_id = self._image_token_id()
                if image_token_id is not None:
                    image_mask = (input_ids == image_token_id).unsqueeze(-1)
                    image_embeds = image_embeds.reshape(
                        -1, image_embeds.shape[-1]
                    )
                    image_embeds = image_embeds.to(
                        device=inputs_embeds.device,
                        dtype=inputs_embeds.dtype,
                    )
                    inputs_embeds = inputs_embeds.masked_scatter(
                        image_mask, image_embeds
                    )

            batch_size = inputs_embeds.shape[0]
            queries = self.head.query_tokens.unsqueeze(0).expand(
                batch_size, -1, -1
            )
            queries = queries.to(
                device=inputs_embeds.device, dtype=inputs_embeds.dtype
            )
            inputs_embeds = torch.cat([inputs_embeds, queries], dim=1)

            if attention_mask is not None:
                query_mask = torch.ones(
                    (batch_size, self.num_queries),
                    device=attention_mask.device,
                    dtype=attention_mask.dtype,
                )
                attention_mask = torch.cat(
                    [attention_mask, query_mask], dim=1
                )

            outputs = self.base_model.model(
                input_ids=None,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                pixel_values=None,
                image_grid_thw=None,
                output_hidden_states=True,
                use_cache=False,
                **kwargs,
            )
            hidden = outputs.last_hidden_state[:, -self.num_queries :, :]
            hidden = hidden.to(dtype=next(self.head.parameters()).dtype)
            return self.head(hidden)

else:  # pragma: no cover - local CPU-only machine

    class TrajectoryRegressionHead:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required for the Head B regression head")

    class HeadBModel:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required for the Head B model")
