from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPVisionModel
from transformers.utils import logging as hf_logging


hf_logging.set_verbosity_error()


def _torch_ge_2_6() -> bool:
    version_str = torch.__version__.split("+")[0]
    parts = version_str.split(".")
    try:
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
    except ValueError:
        return False
    return (major, minor) >= (2, 6)


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FrequencyEncoder(nn.Module):
    def __init__(self, in_ch: int = 1, out_ch: int = 256) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            ConvBlock(in_ch, 32),
            nn.MaxPool2d(2),
            ConvBlock(32, 64),
            nn.MaxPool2d(2),
            ConvBlock(64, 128),
            nn.MaxPool2d(2),
            ConvBlock(128, out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class CLIPSemanticEncoder(nn.Module):
    def __init__(self, model_name: str = "openai/clip-vit-large-patch14", freeze: bool = True) -> None:
        super().__init__()
        # First try safetensors for safer loading and compatibility with transformers security checks.
        try:
            self.clip = CLIPVisionModel.from_pretrained(model_name, use_safetensors=True)
        except OSError as ex:
            missing_safetensors = "model.safetensors" in str(ex)
            if missing_safetensors and _torch_ge_2_6():
                self.clip = CLIPVisionModel.from_pretrained(model_name)
            elif missing_safetensors:
                raise RuntimeError(
                    "CLIP checkpoint only provides pytorch_model.bin, but current torch is <2.6. "
                    "Please upgrade torch to >=2.6 in your conda env, or provide a CLIP checkpoint "
                    "that includes model.safetensors."
                ) from ex
            else:
                raise

        self.out_channels = int(self.clip.config.hidden_size)

        if freeze:
            for p in self.clip.parameters():
                p.requires_grad = False

        self.register_buffer("clip_mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer("clip_std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        x = (rgb - self.clip_mean) / self.clip_std
        outputs = self.clip(pixel_values=x, interpolate_pos_encoding=True)
        tokens = outputs.last_hidden_state[:, 1:, :]

        bsz, num_tokens, channels = tokens.shape
        spatial = int(num_tokens ** 0.5)
        if spatial * spatial != num_tokens:
            raise RuntimeError(f"Unexpected token count from CLIP: {num_tokens}")

        feat = tokens.transpose(1, 2).reshape(bsz, channels, spatial, spatial)
        return feat


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.conv(x)


class DualStreamForgeryNet(nn.Module):
    def __init__(
        self,
        clip_model_name: str = "openai/clip-vit-large-patch14",
        image_size: int = 256,
        freq_out_channels: int = 256,
        decoder_channels: Tuple[int, int, int, int, int] = (512, 256, 128, 64, 32),
    ) -> None:
        super().__init__()
        self.image_size = image_size

        self.semantic_encoder = CLIPSemanticEncoder(model_name=clip_model_name, freeze=True)
        self.freq_encoder = FrequencyEncoder(in_ch=1, out_ch=freq_out_channels)

        self.fusion = ConvBlock(self.semantic_encoder.out_channels + freq_out_channels, decoder_channels[0])

        self.up1 = UpBlock(decoder_channels[0], decoder_channels[1])
        self.up2 = UpBlock(decoder_channels[1], decoder_channels[2])
        self.up3 = UpBlock(decoder_channels[2], decoder_channels[3])
        self.up4 = UpBlock(decoder_channels[3], decoder_channels[4])

        self.out_head = nn.Sequential(
            nn.Conv2d(decoder_channels[4], decoder_channels[4], kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(decoder_channels[4], 1, kernel_size=1),
        )

    def forward(self, rgb: torch.Tensor, dct: torch.Tensor) -> torch.Tensor:
        sem = self.semantic_encoder(rgb)
        freq = self.freq_encoder(dct)
        freq = F.adaptive_avg_pool2d(freq, output_size=sem.shape[-2:])

        x = torch.cat([sem, freq], dim=1)
        x = self.fusion(x)

        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)

        logits = self.out_head(x)
        logits = F.interpolate(logits, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        return logits


def count_frozen_clip_params(model: DualStreamForgeryNet) -> Tuple[int, int]:
    total = 0
    trainable = 0
    for p in model.semantic_encoder.clip.parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    return total, trainable
