# StripMoE-SparK

完整运行命令见 [RUN_COMMANDS.md](RUN_COMMANDS.md)。

StripMoE-SparK extends the existing RGB StripNet-S SparK checkpoint without
replacing Strip Attention or the shared backbone. It supports unpaired RGB,
SAR and infrared masked-image pre-training.

## V1 architecture

- Shared StripNet-S backbone: dimensions `[64, 128, 320, 512]`, depths
  `[2, 2, 4, 2]`.
- Learnable scalar-to-RGB adapters for SAR and IR; RGB is identity.
- Stage 3/4 `MLP.fc2` contains the original shared projection, one specialist
  per modality and four collaborative experts.
- Every spatial grid uses feature-conditioned Top-2 collaborative routing;
  modality embedding is only a router bias.
- New experts are zero initialized, so step zero exactly preserves the loaded
  RGB StripNet function.
- All experts execute and are gated afterward, keeping DDP with
  `find_unused_parameters=False` stable.
- Router balance is computed only on active, unmasked SparK grids.
- Decoder body is shared, with RGB/SAR/IR reconstruction heads. Scalar
  modalities reconstruct channel zero only.

## Data

Generate the read-only manifest index (source images are never copied):

```bash
cd /mnt/data/jfu/workspace/StripMoE-SparK
bash run_multimodal_pretrain.sh manifest
```

The JSON index composes the existing RGB manifest and a generated infrared TSV
without duplicating the large RGB manifest. Dataset-specific IR allow rules
exclude visible images, labels, masks and official val/test splits. Two percent
of eligible IR images are deterministically held out.

- RGB: `/mnt/data/jfu/workspace/StripNet-SparK/manifests/mixed_rgb_train.final.tsv`
- IR: `/mnt/data/jfu/workspace/data/红外`
- SAR: implementation and sampler ID are reserved; V1 does not synthesize or
  mislabel SAR data.

The current RGB source manifest includes 13,235 FAIR1M1.0 images. This is valid
for all-data self-supervision, but must be filtered before claiming strictly
held-out FAIR1M evaluation.

## Training

Short finite-value/DDP test:

```bash
cd /mnt/data/jfu/workspace/StripMoE-SparK
CUDA_VISIBLE_DEVICES=0,1 bash run_multimodal_pretrain.sh smoke
```

Formal 200M-view run with automatic resume:

```bash
cd /mnt/data/jfu/workspace/StripMoE-SparK
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  bash run_multimodal_pretrain.sh train 2>&1 | tee -a stripmoe_pretrain.log
```

The eight-GPU default uses global batch 128 (16 images per GPU). This is the
largest configuration verified to keep iteration latency stable with all MoE
experts executing under DDP.

Default sampling is RGB 50% / IR 50%, followed by domain/dataset square-root
temperature sampling. Training phases are:

1. epochs 0-4: adapters, experts, routers and decoder;
2. epochs 5-24: additionally train StripNet stages 3/4;
3. epochs 25-199: joint training, shared backbone at 0.1x LR.

The run stops on non-finite loss, gradient, model or optimizer state. The full
latest state includes optimizer state and supports resume.

## Checkpoints and downstream use

`experiments/stripmoe_s_rgb_ir_200m/` contains:

- `stripmoe_s_multimodal_withdecoder_latest.pth`: resumable pre-training state;
- `stripmoe_s_multimodal_pretrained.pth`: backbone + adapter package;
- `stripnet_s_rgb_compatible_pretrained.pth`: plain 336-key StripNet backbone;
- equivalent `5m/25m/50m/100m/150m/200m` milestones.

For IR/SAR downstream tasks, use
`models.multimodal_backbone.StripMoEMultimodalBackbone`, load the multimodal
package and pass a B-vector modality (`RGB=0`, `SAR=1`, `IR=2`). It returns four
hierarchical feature maps. Existing RGB Strip R-CNN uses the RGB-compatible
checkpoint without architecture changes.

Select checkpoints using held-out downstream metrics under identical seeds and
fine-tuning schedules. Reconstruction loss alone is not a selection metric.
