"""Downstream wrapper for StripMoE-S multimodal pre-training packages."""

from pathlib import Path

import torch
import torch.nn as nn
from timm import create_model

from models.moe import ModalityInputAdapter


class StripMoEMultimodalBackbone(nn.Module):
    """Apply the modality adapter and return four StripNet feature maps.

    ``modality`` is a B-vector with RGB=0, SAR=1 and IR=2.  This small wrapper
    is intended for detector/segmenter integration; classification code may
    pool the final returned map.
    """

    def __init__(self, moe_stages=(3, 4), num_collaborative=4, top_k=2):
        super().__init__()
        self.input_adapter = ModalityInputAdapter()
        self.backbone = create_model(
            "stripmoe_s",
            moe_stages=moe_stages,
            num_collaborative=num_collaborative,
            moe_top_k=top_k,
        )

    def forward(self, image, modality):
        image = self.input_adapter(image, modality)
        return self.backbone(image, hierarchical=True, modality=modality)

    def load_multimodal_pretrained(self, checkpoint):
        checkpoint = Path(checkpoint)
        package = torch.load(checkpoint, map_location="cpu")
        # save_checkpoint_model_weights_only may store the payload directly or
        # below a conventional model/state_dict key, depending on caller.
        for key in ("model", "state_dict"):
            if key in package and isinstance(package[key], dict) and "backbone" in package[key]:
                package = package[key]
                break
        if "backbone" not in package or "input_adapter" not in package:
            raise KeyError(f"not a StripMoE multimodal package: {checkpoint}")
        self.backbone.load_state_dict(package["backbone"], strict=True)
        self.input_adapter.load_state_dict(package["input_adapter"], strict=True)
        return package
