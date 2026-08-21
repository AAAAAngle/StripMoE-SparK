# Copyright (c) ByteDance, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import datetime
import math
import sys
import time
from functools import partial
from typing import List

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

import dist
import encoder
from decoder import MultiModalLightDecoder
from models import build_sparse_encoder
from sampler import (DistInfiniteBatchSampler,
                     DomainBalancedInfiniteBatchSampler,
                     ModalityDomainBalancedInfiniteBatchSampler,
                     worker_init_fn)
from spark import SparK
from utils import arg_util, misc, lamb
from utils.imagenet import build_dataset_to_pretrain
from utils.lr_control import lr_wd_annealing, get_param_groups


class LocalDDP(torch.nn.Module):
    def __init__(self, module):
        super(LocalDDP, self).__init__()
        self.module = module
    
    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


def _parameter_category(name):
    new_markers = (
        'input_adapter.', 'dense_decoder.', 'densify_norms.',
        'densify_projs.', 'mask_tokens.', '.modality_experts.',
        '.collaborative_experts.', '.router.', '.modality_bias.',
    )
    if any(marker in name for marker in new_markers):
        return 'new'
    high_markers = tuple(
        f'sparse_encoder.sp_cnn.{component}{stage}'
        for stage in (3, 4)
        for component in ('patch_embed', 'block', 'norm')
    )
    if any(marker in name for marker in high_markers):
        return 'high'
    return 'shared'


def _stripmoe_param_groups(model):
    groups = {}
    counts = {}
    for name, parameter in model.named_parameters():
        category = _parameter_category(name)
        no_decay = (
            len(parameter.shape) == 1
            or name.endswith('.bias')
            or any(marker in name for marker in ('cls_token', 'pos_embed', 'mask_token', 'gamma'))
        )
        key = (category, no_decay)
        if key not in groups:
            groups[key] = {
                'params': [],
                'weight_decay_scale': 0.0 if no_decay else 1.0,
                'lr_scale': 1.0,
                'phase_category': category,
            }
            counts[key] = 0
        groups[key]['params'].append(parameter)
        counts[key] += parameter.numel()
    print('[stripmoe param groups] ' + ', '.join(
        f'{category}/{"no_decay" if no_decay else "decay"}={counts[(category, no_decay)]:,}'
        for category, no_decay in sorted(counts)
    ))
    return list(groups.values())


def _set_training_phase(optimizer, epoch, args):
    if epoch < args.phase_a_epochs:
        phase = 'A-adapters-moe'
        scales = {'new': 1.0, 'high': 0.0, 'shared': 0.0}
    elif epoch < args.phase_b_epochs:
        phase = 'B-stage3-stage4'
        scales = {'new': 1.0, 'high': 1.0, 'shared': 0.0}
    else:
        phase = 'C-joint'
        scales = {'new': 1.0, 'high': 1.0, 'shared': args.shared_lr_scale}
    for group in optimizer.param_groups:
        group['lr_scale'] = scales[group['phase_category']]
    print(f'[training phase] epoch={epoch} phase={phase} lr_scales={scales}')
    return phase


def _all_ranks_finite(value: float, device) -> bool:
    """Return True only when every rank reports a finite scalar."""
    finite_count = torch.tensor(
        int(math.isfinite(value)), dtype=torch.int32, device=device
    )
    dist.allreduce(finite_count)
    return int(finite_count.item()) == dist.get_world_size()


def _iter_named_tensors(value, prefix=''):
    if torch.is_tensor(value):
        yield prefix, value
    elif isinstance(value, dict):
        for key, child in value.items():
            name = f'{prefix}.{key}' if prefix else str(key)
            yield from _iter_named_tensors(child, name)
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from _iter_named_tensors(child, f'{prefix}[{index}]')


@torch.no_grad()
def _assert_finite_state(value, label: str, epoch: int):
    """Refuse to save a model or optimizer containing NaN/Inf tensors."""
    bad = []
    checked = 0
    for name, tensor in _iter_named_tensors(value):
        if not (tensor.is_floating_point() or tensor.is_complex()):
            continue
        checked += tensor.numel()
        if not bool(torch.isfinite(tensor).all()):
            bad.append(name)
            if len(bad) >= 20:
                break
    if bad:
        raise FloatingPointError(
            f'non-finite {label} tensors after epoch {epoch}: {bad}'
        )
    print(f'[finite-check] epoch={epoch} {label} floating_elements={checked} OK')


def main_pt():
    args: arg_util.Args = arg_util.init_dist_and_get_args()
    print(f'initial args:\n{str(args)}')
    args.log_epoch()
    
    # build data
    print(f'[build data for pre-training] ...\n')
    dataset_train = build_dataset_to_pretrain(args.data_path, args.input_size)
    if hasattr(dataset_train, 'modalities'):
        batch_sampler = ModalityDomainBalancedInfiniteBatchSampler(
            dataset=dataset_train,
            world_size=dist.get_world_size(), rank=dist.get_rank(),
            glb_batch_size=args.glb_batch_size,
            samples_per_epoch=args.samples_per_epoch or len(dataset_train),
            modality_weights=args.modality_weights,
            domain_weights=args.domain_weights,
        )
    elif hasattr(dataset_train, 'domains'):
        batch_sampler = DomainBalancedInfiniteBatchSampler(
            dataset=dataset_train,
            world_size=dist.get_world_size(), rank=dist.get_rank(),
            glb_batch_size=args.glb_batch_size,
            samples_per_epoch=args.samples_per_epoch or len(dataset_train),
            domain_weights=args.domain_weights,
        )
    else:
        batch_sampler = DistInfiniteBatchSampler(
            dataset_len=len(dataset_train), glb_batch_size=args.glb_batch_size,
            shuffle=True, filling=True, rank=dist.get_rank(), world_size=dist.get_world_size(),
        )
    data_loader_train = DataLoader(
        dataset=dataset_train, num_workers=args.dataloader_workers, pin_memory=True,
        batch_sampler=batch_sampler, worker_init_fn=worker_init_fn
    )
    itrt_train, iters_train = iter(data_loader_train), len(data_loader_train)
    print(f'[dataloader] gbs={args.glb_batch_size}, lbs={args.batch_size_per_gpu}, iters_train={iters_train}')
    
    # build encoder and decoder
    enc: encoder.SparseEncoder = build_sparse_encoder(
        args.model, input_size=args.input_size, sbn=args.sbn,
        drop_path_rate=args.dp, verbose=False,
        moe_stages=args.moe_stages,
        num_collaborative=args.num_collaborative,
        moe_top_k=args.moe_top_k,
        specialist_scale=args.specialist_scale,
        collaborative_scale=args.collaborative_scale,
    )
    dec = MultiModalLightDecoder(enc.downsample_raito, sbn=args.sbn)
    model_without_ddp = SparK(
        sparse_encoder=enc, dense_decoder=dec, mask_ratio=args.mask,
        densify_norm=args.densify_norm, sbn=args.sbn,
        balance_loss_weight=args.balance_loss_weight,
    ).to(args.device)
    print(f'[PT model] model = {model_without_ddp}\n')
    
    # the model has been randomly initialized in their construction time
    # now try to load some checkpoint as model weight initialization; this ONLY loads the model weights
    misc.initialize_weight(args.init_weight, model_without_ddp)
    misc.initialize_backbone(args.init_backbone, model_without_ddp.sparse_encoder.sp_cnn)
    _assert_finite_state(model_without_ddp.state_dict(), 'initial model', -1)
    
    if dist.initialized():
        # Every expert is evaluated and only its gate is sparse, so the
        # autograd graph is identical across modalities and iterations.
        # Declaring it static prevents PyTorch 1.12 from rebuilding the large
        # MoE gradient buckets after iteration zero (an eight-rank run can
        # otherwise spend minutes in the second forward).
        model: DistributedDataParallel = DistributedDataParallel(
            model_without_ddp,
            device_ids=[dist.get_local_rank()],
            find_unused_parameters=False,
            broadcast_buffers=False,
            static_graph=True,
        )
    else:
        model = LocalDDP(model_without_ddp)
    
    # build optimizer and lr_scheduler
    param_groups: List[dict] = _stripmoe_param_groups(model_without_ddp)
    opt_clz = {
        'sgd': partial(torch.optim.SGD, momentum=0.9, nesterov=True),
        'adamw': partial(torch.optim.AdamW, betas=(0.9, args.ada)),
        'lamb': partial(lamb.TheSameAsTimmLAMB, betas=(0.9, args.ada), max_grad_norm=5.0),
    }[args.opt]
    optimizer = opt_clz(params=param_groups, lr=args.lr, weight_decay=0.0)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and torch.cuda.is_available())
    print(f'[optimizer] optimizer({opt_clz}) ={optimizer}\n')
    print(f'[amp] enabled={scaler.is_enabled()}\n')
    
    # try to resume the experiment from some checkpoint.pth; this will load model weights, optimizer states, and last epoch (ep_start)
    # if loaded, ep_start will be greater than 0
    ep_start, performance_desc = misc.load_checkpoint(args.resume_from, model_without_ddp, optimizer)
    if ep_start >= args.ep: # load from a complete checkpoint file
        print(f'  [*] [PT already done]    Min/Last Recon Loss: {performance_desc}')
    else:   # perform pre-training
        tb_lg = misc.TensorboardLogger(args.tb_lg_dir, is_master=dist.is_master(), prefix='pt')
        min_loss = 1e9
        print(f'[PT start] from ep{ep_start}')
        
        pt_start_time = time.time()
        for ep in range(ep_start, args.ep):
            ep_start_time = time.time()
            _set_training_phase(optimizer, ep, args)
            tb_lg.set_step(ep * iters_train)
            if hasattr(itrt_train, 'set_epoch'):
                itrt_train.set_epoch(ep)
            
            stats = pre_train_one_ep(ep, args, tb_lg, itrt_train, iters_train, model, optimizer, scaler)
            last_loss = stats['last_loss']
            min_loss = min(min_loss, last_loss)
            performance_desc = f'{min_loss:.4f} {last_loss:.4f}'
            full_state = model_without_ddp.state_dict(with_config=True)
            optimizer_state = optimizer.state_dict()
            _assert_finite_state(full_state, 'model', ep)
            _assert_finite_state(optimizer_state, 'optimizer', ep)
            misc.save_checkpoint_with_meta_info_and_opt_state(f'{args.model}_multimodal_withdecoder_latest.pth', args, ep, performance_desc, full_state, optimizer_state)
            backbone_state = model_without_ddp.sparse_encoder.sp_cnn.state_dict()
            inference_package = {
                'arch': args.model,
                'modalities': {'rgb': 0, 'sar': 1, 'ir': 2},
                'backbone': backbone_state,
                'input_adapter': model_without_ddp.input_adapter.state_dict(),
                'moe_stages': args.moe_stages,
                'num_collaborative': args.num_collaborative,
                'moe_top_k': args.moe_top_k,
            }
            misc.save_checkpoint_model_weights_only(
                f'{args.model}_multimodal_pretrained.pth', args, inference_package
            )
            rgb_state = misc.rgb_compatible_backbone_state(backbone_state)
            misc.save_checkpoint_model_weights_only(
                'stripnet_s_rgb_compatible_pretrained.pth', args, rgb_state
            )
            samples_seen = (ep + 1) * iters_train * args.glb_batch_size
            milestones = [int(value) for value in args.milestone_samples.split(',') if value.strip()]
            previous_samples = ep * iters_train * args.glb_batch_size
            for milestone in milestones:
                if previous_samples < milestone <= samples_seen:
                    suffix = milestone // 1000000
                    misc.save_checkpoint_model_weights_only(
                        f'{args.model}_multimodal_{suffix}m.pth', args, inference_package
                    )
                    misc.save_checkpoint_model_weights_only(
                        f'stripnet_s_rgb_compatible_{suffix}m.pth', args, rgb_state
                    )
            
            ep_cost = round(time.time() - ep_start_time, 2) + 1    # +1s: approximate the following logging cost
            remain_secs = (args.ep-1 - ep) * ep_cost
            remain_time = datetime.timedelta(seconds=round(remain_secs))
            finish_time = time.strftime("%m-%d %H:%M", time.localtime(time.time() + remain_secs))
            print(f'  [*] [ep{ep}/{args.ep}]    Min/Last Recon Loss: {performance_desc},    Cost: {ep_cost}s,    Remain: {remain_time},    Finish @ {finish_time}')
            
            args.cur_ep = f'{ep + 1}/{args.ep}'
            args.remain_time, args.finish_time = str(remain_time), str(finish_time)
            args.last_loss = last_loss
            args.log_epoch()
            
            tb_lg.update(min_loss=min_loss, head='train', step=ep)
            tb_lg.update(rest_hours=round(remain_secs/60/60, 2), head='z_burnout', step=ep)
            tb_lg.flush()
        
        # finish pre-training
        tb_lg.update(min_loss=min_loss, head='result', step=ep_start)
        tb_lg.update(min_loss=min_loss, head='result', step=args.ep)
        tb_lg.flush()
        print(f'final args:\n{str(args)}')
        print('\n\n')
        print(f'  [*] [PT finished]    Min/Last Recon Loss: {performance_desc},    Total Cost: {(time.time() - pt_start_time) / 60 / 60:.1f}h\n')
        print('\n\n')
        tb_lg.close()
        time.sleep(10)
    
    args.remain_time, args.finish_time = '-', time.strftime("%m-%d %H:%M", time.localtime(time.time()))
    args.log_epoch()


def pre_train_one_ep(ep, args: arg_util.Args, tb_lg: misc.TensorboardLogger, itrt_train, iters_train, model: DistributedDataParallel, optimizer, scaler):
    model.train()
    me = misc.MetricLogger(delimiter='  ')
    me.add_meter('max_lr', misc.SmoothedValue(window_size=1, fmt='{value:.5f}'))
    header = f'[PT] Epoch {ep}:'
    
    optimizer.zero_grad()
    early_clipping = args.clip > 0 and not hasattr(optimizer, 'global_grad_norm')
    late_clipping = hasattr(optimizer, 'global_grad_norm')
    if early_clipping:
        params_req_grad = [p for p in model.parameters() if p.requires_grad]
    
    for it, batch in enumerate(me.log_every(iters_train, itrt_train, 3, header)):
        # adjust lr and wd
        min_lr, max_lr, min_wd, max_wd = lr_wd_annealing(optimizer, args.lr, args.wd, args.wde, it + ep * iters_train, args.wp_ep * iters_train, args.ep * iters_train)
        
        # forward and backward
        if isinstance(batch, (tuple, list)) and len(batch) == 2:
            inp, modality = batch
            modality = modality.to(args.device, non_blocking=True)
        else:
            inp = batch
            modality = torch.zeros(inp.shape[0], dtype=torch.long)
            modality = modality.to(args.device, non_blocking=True)
        inp = inp.to(args.device, non_blocking=True)
        SparK.forward
        with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
            loss = model(inp, modality=modality, active_b1ff=None, vis=False)
        loss_value = loss.item()
        if not _all_ranks_finite(loss_value, args.device):
            raise FloatingPointError(
                f'non-finite loss at epoch={ep}, iter={it}, '
                f'rank={dist.get_rank()}, local_loss={loss_value}'
            )
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        
        # optimize
        grad_norm = None
        if early_clipping:
            scaler.unscale_(optimizer)
            try:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    params_req_grad,
                    args.clip,
                    error_if_nonfinite=True,
                ).item()
            except RuntimeError as error:
                raise FloatingPointError(
                    f'non-finite gradient at epoch={ep}, iter={it}, '
                    f'rank={dist.get_rank()}'
                ) from error
        scaler.step(optimizer)
        scaler.update()
        if late_clipping: grad_norm = optimizer.global_grad_norm
        if grad_norm is not None and not _all_ranks_finite(float(grad_norm), args.device):
            raise FloatingPointError(
                f'non-finite gradient norm at epoch={ep}, iter={it}, '
                f'rank={dist.get_rank()}, local_norm={grad_norm}'
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        # log
        me.update(last_loss=loss_value)
        components = model.module.last_loss_components
        if components:
            recon_value = float(components['reconstruction'])
            balance_value = float(components['moe_balance'])
            me.update(recon_loss=recon_value)
            me.update(moe_balance=balance_value)
            tb_lg.update(recon_loss=recon_value, head='train_loss')
            tb_lg.update(moe_balance=balance_value, head='train_loss')
        router_metrics = model.module.last_router_metrics
        if router_metrics:
            assignment = torch.stack([
                metric['assignment'] for metric in router_metrics
            ]).mean(dim=0)
            for expert_index, usage in enumerate(assignment):
                tb_lg.update(
                    **{f'expert_{expert_index}': float(usage)},
                    head='router_usage',
                )
        me.update(max_lr=max_lr)
        tb_lg.update(loss=me.meters['last_loss'].global_avg, head='train_loss')
        tb_lg.update(sche_lr=max_lr, head='train_hp/lr_max')
        tb_lg.update(sche_lr=min_lr, head='train_hp/lr_min')
        tb_lg.update(sche_wd=max_wd, head='train_hp/wd_max')
        tb_lg.update(sche_wd=min_wd, head='train_hp/wd_min')
        
        if grad_norm is not None:
            me.update(orig_norm=grad_norm)
            tb_lg.update(orig_norm=grad_norm, head='train_hp')
        tb_lg.set_step()
    
    me.synchronize_between_processes()
    return {k: meter.global_avg for k, meter in me.meters.items()}


if __name__ == '__main__':
    main_pt()
