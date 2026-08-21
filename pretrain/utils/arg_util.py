# Copyright (c) ByteDance, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
import sys
import argparse
from dataclasses import dataclass

import dist


@dataclass
class Args:
    # environment
    exp_name: str = 'your_exp_name'
    exp_dir: str = 'your_exp_dir'   # will be created if not exists
    data_path: str = 'imagenet_data_path'
    init_weight: str = ''   # use some checkpoint as model weight initialization; ONLY load model weights
    init_backbone: str = ''  # initialize only sparse_encoder.sp_cnn
    resume_from: str = ''   # resume the experiment from some checkpoint.pth; load model weights, optimizer states, and last epoch
    
    # SparK hyperparameters
    mask: float = 0.6   # mask ratio, should be in (0, 1)
    
    # encoder hyperparameters
    model: str = 'resnet50'
    input_size: int = 224
    sbn: bool = True
    
    # data hyperparameters
    bs: int = 4096
    dataloader_workers: int = 8
    samples_per_epoch: int = 0  # virtual epoch size; 0 means dataset length
    modality_weights: str = 'rgb=0.50,ir=0.50,sar=0.0'
    domain_weights: str = 'target_remote=0.35,static_remote=0.30,aerial_video=0.15,road=0.10,general=0.10,infrared=1.0'

    # StripMoE hyperparameters
    moe_stages: str = '3,4'
    num_collaborative: int = 4
    moe_top_k: int = 2
    balance_loss_weight: float = 0.01
    specialist_scale: float = 1.0
    collaborative_scale: float = 1.0
    phase_a_epochs: int = 5
    phase_b_epochs: int = 25
    shared_lr_scale: float = 0.10
    
    # pre-training hyperparameters
    dp: float = 0.0
    base_lr: float = 2e-4
    wd: float = 0.04
    wde: float = 0.2
    ep: int = 1600
    wp_ep: int = 40
    clip: int = 5.
    opt: str = 'lamb'
    ada: float = 0.
    amp: bool = True
    milestone_samples: str = '25000000,50000000,100000000,150000000,200000000'
    
    # NO NEED TO SPECIFIED; each of these args would be updated in runtime automatically
    lr: float = None
    batch_size_per_gpu: int = 0
    glb_batch_size: int = 0
    densify_norm: str = ''
    device: str = 'cpu'
    local_rank: int = 0
    cmd: str = ' '.join(sys.argv[1:])
    commit_id: str = os.popen(f'git rev-parse HEAD').read().strip() or '[unknown]'
    commit_msg: str = (os.popen(f'git log -1').read().strip().splitlines() or ['[unknown]'])[-1].strip()
    last_loss: float = 0.
    cur_ep: str = ''
    remain_time: str = ''
    finish_time: str = ''
    first_logging: bool = True
    log_txt_name: str = '{args.exp_dir}/pretrain_log.txt'
    tb_lg_dir: str = ''     # tensorboard log directory
    
    @property
    def is_convnext(self):
        return 'convnext' in self.model or 'cnx' in self.model
    
    @property
    def is_resnet(self):
        return 'resnet' in self.model

    @property
    def is_stripnet(self):
        return 'stripnet' in self.model or 'stripmoe' in self.model
    
    def log_epoch(self):
        if not dist.is_local_master():
            return
        
        if self.first_logging:
            self.first_logging = False
            with open(self.log_txt_name, 'w') as fp:
                json.dump({
                    'name': self.exp_name, 'cmd': self.cmd, 'git_commit_id': self.commit_id, 'git_commit_msg': self.commit_msg,
                    'model': self.model,
                }, fp)
                fp.write('\n\n')
        
        with open(self.log_txt_name, 'a') as fp:
            json.dump({
                'cur_ep': self.cur_ep,
                'last_L': self.last_loss,
                'rema': self.remain_time, 'fini': self.finish_time,
            }, fp)
            fp.write('\n')


def init_dist_and_get_args():
    from utils import misc
    
    # initialize
    defaults = Args()
    parser = argparse.ArgumentParser()
    cli_fields = (
        'exp_name', 'exp_dir', 'data_path', 'init_weight', 'init_backbone',
        'resume_from', 'mask', 'model', 'input_size', 'sbn', 'bs',
        'dataloader_workers', 'samples_per_epoch', 'modality_weights',
        'domain_weights', 'moe_stages', 'num_collaborative', 'moe_top_k',
        'balance_loss_weight', 'specialist_scale', 'collaborative_scale',
        'phase_a_epochs', 'phase_b_epochs', 'shared_lr_scale', 'dp',
        'base_lr', 'wd', 'wde', 'ep', 'wp_ep', 'clip', 'opt', 'ada',
        'amp', 'milestone_samples',
    )
    for name in cli_fields:
        default = getattr(defaults, name)
        if isinstance(default, bool):
            parser.add_argument(
                f'--{name}', action=argparse.BooleanOptionalAction, default=default
            )
        else:
            parser.add_argument(f'--{name}', type=type(default), default=default)
    parsed = parser.parse_args()
    args = Args()
    for name in cli_fields:
        setattr(args, name, getattr(parsed, name))
    e = os.path.abspath(args.exp_dir)
    d, e = os.path.dirname(e), os.path.basename(e)
    e = ''.join(ch if (ch.isalnum() or ch == '-') else '_' for ch in e)
    args.exp_dir = os.path.join(d, e)
    
    os.makedirs(args.exp_dir, exist_ok=True)
    args.log_txt_name = os.path.join(args.exp_dir, 'pretrain_log.txt')
    args.tb_lg_dir = args.tb_lg_dir or os.path.join(args.exp_dir, 'tensorboard_log')
    try:
        os.makedirs(args.tb_lg_dir, exist_ok=True)
    except:
        pass
    
    misc.init_distributed_environ(exp_dir=args.exp_dir)
    
    # update args
    if not dist.initialized():
        args.sbn = False
    args.first_logging = True
    args.device = dist.get_device()
    args.batch_size_per_gpu = args.bs // dist.get_world_size()
    args.glb_batch_size = args.batch_size_per_gpu * dist.get_world_size()
    
    if args.is_resnet:
        args.ada = args.ada or 0.95
        args.densify_norm = 'bn'

    if args.is_stripnet:
        args.ada = args.ada or 0.95
        args.densify_norm = 'bn'
    
    if args.is_convnext:
        args.ada = args.ada or 0.999
        args.densify_norm = 'ln'
    
    args.opt = args.opt.lower()
    args.lr = args.base_lr * args.glb_batch_size / 256
    args.wde = args.wde or args.wd
    
    return args
