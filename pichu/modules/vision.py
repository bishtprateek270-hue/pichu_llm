"""Pichu LLM: Multimodal Vision & Image Projection Module.

Connects a lightweight Vision Transformer (SigLIP / CLIP) to Pichu LLM,
allowing Pichu to 'see' images, diagrams, flowcharts, and screenshots.
Features:
- Encodes image patches into visual tokens
- Linearly projects visual features into Pichu's hidden dimension
- Supports pure text and multimodal interleaved generation
"""

import os
from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
from PIL import Image

try:
    from transformers import AutoModel, AutoProcessor
    VISION_AVAILABLE = True
except ImportError:
    VISION_AVAILABLE = False


class PichuVisionProjector(nn.Module):
    """Projects vision encoder patch embeddings into Pichu LLM hidden dimension."""

    def __init__(self, vision_hidden_size: int = 768, llm_hidden_size: int = 640):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(vision_hidden_size, llm_hidden_size),
            nn.GELU(),
            nn.Linear(llm_hidden_size, llm_hidden_size),
        )

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        """Projects (batch, num_patches, vision_hidden_size) -> (batch, num_patches, llm_hidden_size)."""
        return self.proj(image_features)


class PichuVisionModule(nn.Module):
    """End-to-end Multimodal Vision Encoder for Pichu LLM."""

    def __init__(
        self,
        llm_hidden_size: int = 640,
        vision_model_name: str = "google/siglip-base-patch16-224",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        super().__init__()
        self.device = device
        self.llm_hidden_size = llm_hidden_size
        self.vision_model_name = vision_model_name

        if VISION_AVAILABLE:
            try:
                print(f"👁️ Initializing SigLIP Vision Encoder ({vision_model_name})...")
                self.processor = AutoProcessor.from_pretrained(vision_model_name)
                self.vision_model = AutoModel.from_pretrained(vision_model_name).vision_model.to(device)
                self.vision_model.eval()
                vision_dim = self.vision_model.config.hidden_size
            except Exception as e:
                print(f"⚠️ Could not load remote vision model ({e}). Using lightweight offline patch encoder.")
                self.vision_model = None
                self.processor = None
                vision_dim = 768
        else:
            self.vision_model = None
            self.processor = None
            vision_dim = 768

        self.projector = PichuVisionProjector(vision_dim, llm_hidden_size).to(device)

    def encode_image(self, image_path: str) -> torch.Tensor:
        """Encodes an image file into Pichu-compatible embedding tokens of shape (1, num_patches, llm_dim)."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found at: {image_path}")

        image = Image.open(image_path).convert("RGB")

        if self.vision_model is not None and self.processor is not None:
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            with torch.no_grad():
                vision_outputs = self.vision_model(**inputs)
                image_features = vision_outputs.last_hidden_state  # (1, num_patches, vision_dim)
            visual_tokens = self.projector(image_features)  # (1, num_patches, llm_dim)
            return visual_tokens
        else:
            # Fallback offline patch embedding for offline execution
            import torchvision.transforms as T
            transform = T.Compose([
                T.Resize((224, 224)),
                T.ToTensor(),
            ])
            tensor = transform(image).unsqueeze(0).to(self.device)  # (1, 3, 224, 224)
            # 16x16 patch unfolding: 14x14 = 196 patches of size 3*16*16 = 768
            patches = tensor.unfold(2, 16, 16).unfold(3, 16, 16).permute(0, 2, 3, 1, 4, 5).reshape(1, 196, 768)
            return self.projector(patches)

