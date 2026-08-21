# StripMoE-SparK 运行命令

项目目录：

```bash
cd /mnt/data/jfu/workspace/StripMoE-SparK
```

脚本会自动激活 `striprcnn` Conda 环境，不需要提前手动激活。

## 1. 生成 RGB + 红外清单

只生成路径清单，不复制原始图像：

```bash
bash run_multimodal_pretrain.sh manifest
```

训练索引为：

```text
/mnt/data/jfu/workspace/StripMoE-SparK/manifests/mixed_rgb_ir_train.json
```

## 2. 八卡冒烟测试

正式训练前运行 64 个样本、2 个 optimizer step：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  bash run_multimodal_pretrain.sh smoke 2>&1 | tee stripmoe_smoke_8gpu.log
```

## 3. 八卡正式训练

GPU 已空闲时直接启动：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  bash run_multimodal_pretrain.sh train 2>&1 | tee -a stripmoe_pretrain.log
```

正式配置为：

- RGB/红外采样概率：`0.50/0.50`；
- StripMoE-S，MoE 位于 Stage 3/4；
- 4 个 collaborative experts，grid-level Top-2；
- 8 卡，global batch 128，每卡 batch 16；
- 每个虚拟 epoch 约 100 万样本，共 200 epoch，约 200M 视图；
- 自动保存 5M、25M、50M、100M、150M、200M 里程碑；
- PyTorch DDP 使用 `static_graph=True`；
- loss、梯度、模型或优化器出现 NaN/Inf 时立即停止。

## 4. 等其他任务释放 GPU 后自动训练

机器上有其他大型 GPU 任务时使用：

```bash
bash wait_for_gpus_and_train.sh 2>&1 | tee -a stripmoe_pretrain.log
```

该脚本每 60 秒检查一次 GPU。单进程显存占用低于 2GB 的常驻服务不阻止启动；大型任务退出后自动执行正式训练。

## 5. 放入 tmux 后台

创建独立会话并进入自动等待模式：

```bash
tmux new-session -d -s stripmoe_rgb_ir \
  -c /mnt/data/jfu/workspace/StripMoE-SparK \
  'bash wait_for_gpus_and_train.sh 2>&1 | tee -a stripmoe_pretrain.log'
```

查看：

```bash
tmux attach -t stripmoe_rgb_ir
```

当前已经放在原会话时，查看命令为：

```bash
tmux attach -t striprcnn_fair1m
```

进入窗口 `stripmoe-200m`。不要同时再启动第二份正式训练。

## 6. 日志与 GPU 状态

```bash
cd /mnt/data/jfu/workspace/StripMoE-SparK
tail -f stripmoe_pretrain.log
```

```bash
nvidia-smi
```

## 7. 断点续训

重复执行正式训练命令即可。脚本检测到下面的完整断点后会自动使用 `--resume_from`：

```text
/mnt/data/jfu/workspace/StripMoE-SparK/experiments/stripmoe_s_rgb_ir_200m/stripmoe_s_multimodal_withdecoder_latest.pth
```

不需要手动填写 checkpoint 路径。

## 8. 输出权重

结果目录：

```text
/mnt/data/jfu/workspace/StripMoE-SparK/experiments/stripmoe_s_rgb_ir_200m
```

主要文件：

```text
stripmoe_s_multimodal_withdecoder_latest.pth
stripmoe_s_multimodal_pretrained.pth
stripnet_s_rgb_compatible_pretrained.pth
stripmoe_s_multimodal_5m.pth
stripmoe_s_multimodal_25m.pth
stripmoe_s_multimodal_50m.pth
stripmoe_s_multimodal_100m.pth
stripmoe_s_multimodal_150m.pth
stripmoe_s_multimodal_200m.pth
```

其中：

- `multimodal_pretrained` 用于保留 Adapter + MoE 的红外/SAR/RGB 下游任务；
- `rgb_compatible_pretrained` 是普通 StripNet 兼容权重，可直接接现有 RGB Strip R-CNN。

## 9. 检出本版本

```bash
cd /mnt/data/jfu/workspace/StripMoE-SparK
git checkout StripMoE-RGBIR-1to1-200M
```

