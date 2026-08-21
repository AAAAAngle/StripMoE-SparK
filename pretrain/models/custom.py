"""StripNet-S adapter for SparK pre-training.

The detector keeps the authoritative StripNet implementation in the sibling
Strip-R-CNN repository.  This module only adds the small interface required by
SparK and changes stage LayerNorm calls from BLC to BHWC.  The latter is
numerically equivalent for dense inference and lets SparK normalize only active
spatial positions after converting the model to masked convolutions.
"""

import os
import sys
from pathlib import Path
from typing import List

import torch
from timm.models.registry import register_model

from models.moe import begin_moe_forward, finish_moe_forward, inject_grid_moe


def _import_stripnet():
    default_root = Path(__file__).resolve().parents[3] / "Strip-R-CNN"
    strip_root = Path(os.environ.get("STRIP_RCNN_ROOT", default_root)).resolve()
    if not (strip_root / "mmrotate/models/backbones/stripnet.py").is_file():
        raise FileNotFoundError(
            f"Strip-R-CNN not found at {strip_root}; set STRIP_RCNN_ROOT"
        )
    sys.path.insert(0, str(strip_root))
    from mmrotate.models.backbones.stripnet import StripNet as DetectorStripNet

    return DetectorStripNet


DetectorStripNet = _import_stripnet()


class StripNetS(DetectorStripNet):
    """Checkpoint-compatible StripNet-S with SparK's hierarchical interface."""

    def get_downsample_ratio(self) -> int:
        return 32

    def get_feature_map_channels(self) -> List[int]:
        return list(self._spark_embed_dims)

    def forward_features(self, x: torch.Tensor, modality=None):
        owns_moe_context = modality is not None
        if owns_moe_context:
            begin_moe_forward(modality, active_b1ff=None)
        batch_size = x.shape[0]
        outs = []
        for stage in range(self.num_stages):
            patch_embed = getattr(self, f"patch_embed{stage + 1}")
            blocks = getattr(self, f"block{stage + 1}")
            norm = getattr(self, f"norm{stage + 1}")
            x, height, width = patch_embed(x)
            for block in blocks:
                x = block(x)

            # LayerNorm operates on the final channel in both the original BLC
            # representation and this BHWC representation.  BHWC is required
            # by SparK's sparse LayerNorm replacement.
            x = norm(x.permute(0, 2, 3, 1))
            x = x.permute(0, 3, 1, 2).contiguous()
            assert x.shape == (batch_size, self._spark_embed_dims[stage], height, width)
            outs.append(x)
        if owns_moe_context:
            self.last_moe_aux_loss, self.last_moe_metrics = finish_moe_forward(outs[-1])
        return outs

    def forward(self, x: torch.Tensor, hierarchical=False, modality=None):
        features = self.forward_features(x, modality=modality)
        if hierarchical:
            return features
        return features[-1].mean(dim=(2, 3))


@register_model
def stripnet_s(pretrained=False, **kwargs):
    # num_classes/global_pool are SparK factory arguments and do not belong to
    # the detector backbone constructor.
    kwargs.pop("num_classes", None)
    kwargs.pop("global_pool", None)
    kwargs.pop("pretrained_cfg", None)
    kwargs.pop("pretrained_cfg_overlay", None)
    if pretrained:
        raise ValueError("Use --init_backbone with the local StripNet-S checkpoint")

    embed_dims = [64, 128, 320, 512]
    model = StripNetS(
        embed_dims=embed_dims,
        k1s=[1, 1, 1, 1],
        k2s=[19, 19, 19, 19],
        depths=[2, 2, 4, 2],
        drop_rate=0.1,
        drop_path_rate=kwargs.pop("drop_path_rate", 0.1),
        norm_cfg=None,
        init_cfg=None,
        **kwargs,
    )
    model._spark_embed_dims = embed_dims
    return model


@register_model
def stripmoe_s(pretrained=False, **kwargs):
    """StripNet-S with grid MoE residual experts in stages 3 and 4."""
    kwargs.pop("num_classes", None)
    kwargs.pop("global_pool", None)
    kwargs.pop("pretrained_cfg", None)
    kwargs.pop("pretrained_cfg_overlay", None)
    if pretrained:
        raise ValueError("Use --init_backbone with a local RGB checkpoint")
    moe_stages = kwargs.pop("moe_stages", (3, 4))
    if isinstance(moe_stages, str):
        moe_stages = tuple(int(value) for value in moe_stages.split(",") if value)
    num_collaborative = int(kwargs.pop("num_collaborative", 4))
    top_k = int(kwargs.pop("moe_top_k", 2))
    specialist_scale = float(kwargs.pop("specialist_scale", 1.0))
    collaborative_scale = float(kwargs.pop("collaborative_scale", 1.0))

    embed_dims = [64, 128, 320, 512]
    model = StripNetS(
        embed_dims=embed_dims,
        k1s=[1, 1, 1, 1],
        k2s=[19, 19, 19, 19],
        depths=[2, 2, 4, 2],
        drop_rate=0.1,
        drop_path_rate=kwargs.pop("drop_path_rate", 0.1),
        norm_cfg=None,
        init_cfg=None,
        **kwargs,
    )
    model._spark_embed_dims = embed_dims
    injected = inject_grid_moe(
        model,
        stages=moe_stages,
        num_collaborative=num_collaborative,
        top_k=top_k,
        specialist_scale=specialist_scale,
        collaborative_scale=collaborative_scale,
    )
    model._moe_stages = tuple(moe_stages)
    model._moe_injected = tuple(injected)
    return model


@torch.no_grad()
def convnet_test():
    from timm import create_model

    model = create_model("stripnet_s", drop_path_rate=0.0)
    image = torch.rand(2, 3, 224, 224)
    feats = model(image, hierarchical=True)
    assert [tuple(x.shape) for x in feats] == [
        (2, 64, 56, 56),
        (2, 128, 28, 28),
        (2, 320, 14, 14),
        (2, 512, 7, 7),
    ]
    print("StripNet-S adapter OK:", [tuple(x.shape) for x in feats])


if __name__ == "__main__":
    convnet_test()
