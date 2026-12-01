# Copyright (c) OpenMMLab. All rights reserved.
import random
import warnings

import numpy as np
import torch
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import (HOOKS, DistSamplerSeedHook, EpochBasedRunner,
                         Fp16OptimizerHook, OptimizerHook, build_optimizer,
                         build_runner, get_dist_info)
from mmcv.utils import build_from_cfg
from torch import distributed as dist

from mmdet3d.datasets import build_dataset
from mmdet3d.utils import find_latest_checkpoint
from mmdet.core import DistEvalHook as MMDET_DistEvalHook
from mmdet.core import EvalHook as MMDET_EvalHook
from mmdet.datasets import build_dataloader as build_mmdet_dataloader
from mmdet.datasets import replace_ImageToTensor
from mmdet.utils import get_root_logger as get_mmdet_root_logger
from mmseg.core import DistEvalHook as MMSEG_DistEvalHook
from mmseg.core import EvalHook as MMSEG_EvalHook
from mmseg.datasets import build_dataloader as build_mmseg_dataloader
from mmseg.utils import get_root_logger as get_mmseg_root_logger


def init_random_seed(seed=None, device='cuda'):
    """Initialize random seed.

    If the seed is not set, the seed will be automatically randomized,
    and then broadcast to all processes to prevent some potential bugs.
    Args:
        seed (int, optional): The seed. Default to None.
        device (str, optional): The device where the seed will be put on.
            Default to 'cuda'.
    Returns:
        int: Seed to be used.
    """
    if seed is not None:
        return seed

    # Make sure all ranks share the same random seed to prevent
    # some potential bugs. Please refer to
    # https://github.com/open-mmlab/mmdetection/issues/6339
    rank, world_size = get_dist_info()
    seed = np.random.randint(2**31)
    if world_size == 1:
        return seed

    if rank == 0:
        random_num = torch.tensor(seed, dtype=torch.int32, device=device)
    else:
        random_num = torch.tensor(0, dtype=torch.int32, device=device)
    dist.broadcast(random_num, src=0)
    return random_num.item()


def set_random_seed(seed, deterministic=False):
    """Set random seed.

    Args:
        seed (int): Seed to be used.
        deterministic (bool): Whether to set the deterministic option for
            CUDNN backend, i.e., set `torch.backends.cudnn.deterministic`
            to True and `torch.backends.cudnn.benchmark` to False.
            Default: False.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_segmentor(model,
                    dataset,
                    cfg,
                    distributed=False,
                    validate=False,
                    timestamp=None,
                    meta=None):
    """Launch segmentor training."""
    logger = get_mmseg_root_logger(cfg.log_level)

    # prepare data loaders
    dataset = dataset if isinstance(dataset, (list, tuple)) else [dataset]
    data_loaders = [
        build_mmseg_dataloader(
            ds,
            cfg.data.samples_per_gpu,
            cfg.data.workers_per_gpu,
            # cfg.gpus will be ignored if distributed
            len(cfg.gpu_ids),
            dist=distributed,
            seed=cfg.seed,
            drop_last=True) for ds in dataset
    ]

    # put model on gpus
    if distributed:
        find_unused_parameters = cfg.get('find_unused_parameters', False)
        # Sets the `find_unused_parameters` parameter in
        # torch.nn.parallel.DistributedDataParallel
        model = MMDistributedDataParallel(
            model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False,
            find_unused_parameters=find_unused_parameters)
    else:
        model = MMDataParallel(
            model.cuda(cfg.gpu_ids[0]), device_ids=cfg.gpu_ids)

    # build runner
    optimizer = build_optimizer(model, cfg.optimizer)

    if cfg.get('runner') is None:
        cfg.runner = {'type': 'IterBasedRunner', 'max_iters': cfg.total_iters}
        warnings.warn(
            'config is now expected to have a `runner` section, '
            'please set `runner` in your config.', UserWarning)

    runner = build_runner(
        cfg.runner,
        default_args=dict(
            model=model,
            batch_processor=None,
            optimizer=optimizer,
            work_dir=cfg.work_dir,
            logger=logger,
            meta=meta))

    # register hooks
    runner.register_training_hooks(cfg.lr_config, cfg.optimizer_config,
                                   cfg.checkpoint_config, cfg.log_config,
                                   cfg.get('momentum_config', None))

    # an ugly walkaround to make the .log and .log.json filenames the same
    runner.timestamp = timestamp

    # register eval hooks
    if validate:
        val_dataset = build_dataset(cfg.data.val, dict(test_mode=True))
        val_dataloader = build_mmseg_dataloader(
            val_dataset,
            samples_per_gpu=1,
            workers_per_gpu=cfg.data.workers_per_gpu,
            dist=distributed,
            shuffle=False)
        eval_cfg = cfg.get('evaluation', {})
        eval_cfg['by_epoch'] = cfg.runner['type'] != 'IterBasedRunner'
        eval_hook = MMSEG_DistEvalHook if distributed else MMSEG_EvalHook
        # In this PR (https://github.com/open-mmlab/mmcv/pull/1193), the
        # priority of IterTimerHook has been modified from 'NORMAL' to 'LOW'.
        runner.register_hook(
            eval_hook(val_dataloader, **eval_cfg), priority='LOW')

    # user-defined hooks
    if cfg.get('custom_hooks', None):
        custom_hooks = cfg.custom_hooks
        assert isinstance(custom_hooks, list), \
            f'custom_hooks expect list type, but got {type(custom_hooks)}'
        for hook_cfg in cfg.custom_hooks:
            assert isinstance(hook_cfg, dict), \
                'Each item in custom_hooks expects dict type, but got ' \
                f'{type(hook_cfg)}'
            hook_cfg = hook_cfg.copy()
            priority = hook_cfg.pop('priority', 'NORMAL')
            hook = build_from_cfg(hook_cfg, HOOKS)
            runner.register_hook(hook, priority=priority)

    if cfg.resume_from:
        runner.resume(cfg.resume_from)
    elif cfg.load_from:
        runner.load_checkpoint(cfg.load_from)
    runner.run(data_loaders, cfg.workflow)


def build_distributed_model(model, **kwargs):
    wrapped = MMDistributedDataParallel(model, **kwargs)
    # MMCV 1.7 reads this legacy PyTorch flag in _run_ddp_forward.
    if not hasattr(wrapped, '_use_replicated_tensor_module'):
        wrapped._use_replicated_tensor_module = False
    return wrapped


def train_detector(model,
                   dataset,
                   cfg,
                   distributed=False,
                   validate=False,
                   timestamp=None,
                   meta=None):
    logger = get_mmdet_root_logger(log_level=cfg.log_level)

    # prepare data loaders
    dataset = dataset if isinstance(dataset, (list, tuple)) else [dataset]
    if 'imgs_per_gpu' in cfg.data:
        logger.warning('"imgs_per_gpu" is deprecated in MMDet V2.0. '
                       'Please use "samples_per_gpu" instead')
        if 'samples_per_gpu' in cfg.data:
            logger.warning(
                f'Got "imgs_per_gpu"={cfg.data.imgs_per_gpu} and '
                f'"samples_per_gpu"={cfg.data.samples_per_gpu}, "imgs_per_gpu"'
                f'={cfg.data.imgs_per_gpu} is used in this experiments')
        else:
            logger.warning(
                'Automatically set "samples_per_gpu"="imgs_per_gpu"='
                f'{cfg.data.imgs_per_gpu} in this experiments')
        cfg.data.samples_per_gpu = cfg.data.imgs_per_gpu

    runner_type = 'EpochBasedRunner' if 'runner' not in cfg else cfg.runner[
        'type']
    data_loaders = [
        build_mmdet_dataloader(
            ds,
            cfg.data.samples_per_gpu,
            cfg.data.workers_per_gpu,
            # `num_gpus` will be ignored if distributed
            num_gpus=len(cfg.gpu_ids),
            dist=distributed,
            seed=cfg.seed,
            runner_type=runner_type,
            persistent_workers=cfg.data.get('persistent_workers', False))
        for ds in dataset
    ]

    # put model on gpus
    if distributed:
        find_unused_parameters = cfg.get('find_unused_parameters', False)
        # Sets the `find_unused_parameters` parameter in
        # torch.nn.parallel.DistributedDataParallel
        model = build_distributed_model(
            model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False,
            find_unused_parameters=find_unused_parameters)
    else:
        model = MMDataParallel(
            model.cuda(cfg.gpu_ids[0]), device_ids=cfg.gpu_ids)

    # build runner
    optimizer = build_optimizer(model, cfg.optimizer)
    # optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4,
    #                               weight_decay=1e-2)

    if 'runner' not in cfg:
        cfg.runner = {
            'type': 'EpochBasedRunner',
            'max_epochs': cfg.total_epochs
        }
        warnings.warn(
            'config is now expected to have a `runner` section, '
            'please set `runner` in your config.', UserWarning)
    else:
        if 'total_epochs' in cfg:
            assert cfg.total_epochs == cfg.runner.max_epochs

    runner = build_runner(
        cfg.runner,
        default_args=dict(
            model=model,
            optimizer=optimizer,
            work_dir=cfg.work_dir,
            logger=logger,
            meta=meta))

    # an ugly workaround to make .log and .log.json filenames the same
    runner.timestamp = timestamp

    # fp16 setting
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        optimizer_config = Fp16OptimizerHook(
            **cfg.optimizer_config, **fp16_cfg, distributed=distributed)
    elif distributed and 'type' not in cfg.optimizer_config:
        optimizer_config = OptimizerHook(**cfg.optimizer_config)
    else:
        optimizer_config = cfg.optimizer_config

    # register hooks
    runner.register_training_hooks(
        cfg.lr_config,
        optimizer_config,
        cfg.checkpoint_config,
        cfg.log_config,
        cfg.get('momentum_config', None),
        custom_hooks_config=cfg.get('custom_hooks', None))

    if distributed:
        if isinstance(runner, EpochBasedRunner):
            runner.register_hook(DistSamplerSeedHook())

    # register eval hooks
    if validate:
        # Support batch_size > 1 in validation
        val_samples_per_gpu = cfg.data.val.pop('samples_per_gpu', 1)
        if val_samples_per_gpu > 1:
            # Replace 'ImageToTensor' to 'DefaultFormatBundle'
            cfg.data.val.pipeline = replace_ImageToTensor(
                cfg.data.val.pipeline)
        val_dataset = build_dataset(cfg.data.val, dict(test_mode=True))
        val_dataloader = build_mmdet_dataloader(
            val_dataset,
            samples_per_gpu=val_samples_per_gpu,
            workers_per_gpu=cfg.data.workers_per_gpu,
            dist=distributed,
            shuffle=False)
        eval_cfg = cfg.get('evaluation', {})
        eval_cfg['by_epoch'] = cfg.runner['type'] != 'IterBasedRunner'
        eval_hook = MMDET_DistEvalHook if distributed else MMDET_EvalHook
        # In this PR (https://github.com/open-mmlab/mmcv/pull/1193), the
        # priority of IterTimerHook has been modified from 'NORMAL' to 'LOW'.
        runner.register_hook(
            eval_hook(val_dataloader, **eval_cfg), priority='LOW')

    resume_from = None
    if cfg.resume_from is None and cfg.get('auto_resume'):
        resume_from = find_latest_checkpoint(cfg.work_dir)

    if resume_from is not None:
        cfg.resume_from = resume_from
    if cfg.resume_from:
        runner.resume(cfg.resume_from)
    else:
        # A resumed checkpoint already contains the trained depth network and
        # matching optimizer state. Pretrained weights only initialize new runs.
        if cfg.load_from:
            rk = cfg.revise_keys if 'revise_keys' in cfg else []
            runner.load_checkpoint(cfg.load_from, revise_keys=rk)
        if cfg.get('depth_load_from') and (
                cfg.get('model', {}).get('type') != 'VeonTemporal' or
                runner.model.module.depth_estimator is not None):
            rk = cfg.depth_revise_keys if 'depth_revise_keys' in cfg else []
            runner.load_checkpoint(cfg.depth_load_from, revise_keys=rk)
    runner.run(data_loaders, cfg.workflow)


@torch.no_grad()
def generate_depth_cache(model, dataset, cfg, distributed):
    from mmcv.runner import Hook
    from torch.utils.data import Subset

    class CacheProgressHook(Hook):
        def after_train_iter(self, runner):
            if self.every_n_iters(runner, cfg.log_config.interval):
                runner.logger.info(f'Depth cache [{runner.iter + 1}/{runner.max_iters}]')

    logger = get_mmdet_root_logger(log_level=cfg.log_level)
    model.load_depth_checkpoint(cfg.depth_load_from)
    rank, world_size = get_dist_info()
    # Shard without padding so each training sample has a single writer.
    shard = Subset(dataset, range(rank, len(dataset), world_size))
    loader = build_mmdet_dataloader(
        shard, cfg.data.samples_per_gpu, cfg.data.workers_per_gpu,
        num_gpus=1, dist=False, shuffle=False, drop_last=False)
    if torch.cuda.is_available():
        device = torch.cuda.current_device() if distributed else cfg.gpu_ids[0]
        model = MMDataParallel(model.cuda(device), device_ids=[device])
    else:
        model = MMDataParallel(model, device_ids=[])
    runner = build_runner(
        cfg.runner, default_args=dict(model=model, work_dir=cfg.work_dir, logger=logger))
    if rank == 0:
        runner.register_hook(CacheProgressHook())
    runner.run([loader], cfg.workflow)

    cache = model.module
    stats = torch.tensor([cache.written, cache.depth_error_sum, cache.valid_samples],
                         dtype=torch.float64, device=next(cache.parameters()).device)
    if distributed:
        dist.all_reduce(stats)
    written, error_sum, valid_samples = stats.tolist()
    if valid_samples:
        logger.info(f'Mean absolute depth error {error_sum / valid_samples:.4f}')
    logger.info(f'Depth cache complete. Wrote {int(written)} new maps to '
                f'{cache.depth_pred_home}')


def _exclude_nonpersistent_buffers(module, state_dict, prefix, local_metadata):
    # MMCV 1.x saves buffers even when registered with persistent=False.
    for name in module._non_persistent_buffers_set:
        state_dict.pop(prefix + name, None)


def train_model(model,
                dataset,
                cfg,
                distributed=False,
                validate=False,
                timestamp=None,
                meta=None):
    """A function wrapper for launching model training according to cfg.

    Because we need different eval_hook in runner. Should be deprecated in the
    future.
    """
    if cfg.model.type == 'VeonDepthCache':
        if isinstance(dataset, (list, tuple)):
            dataset = dataset[0]
        return generate_depth_cache(model, dataset, cfg, distributed)
    if cfg.model.type in ('VeonDepthPretrain', 'VeonTemporal'):
        for module in model.modules():
            if module._non_persistent_buffers_set:
                module._register_state_dict_hook(_exclude_nonpersistent_buffers)
    if cfg.model.type in ['EncoderDecoder3D']:
        train_segmentor(
            model,
            dataset,
            cfg,
            distributed=distributed,
            validate=validate,
            timestamp=timestamp,
            meta=meta)
    else:
        train_detector(
            model,
            dataset,
            cfg,
            distributed=distributed,
            validate=validate,
            timestamp=timestamp,
            meta=meta)


def count_parameters(model):
    from prettytable import PrettyTable
    table = PrettyTable(["Modules", "Parameters"])
    trainable_params, total_params = 0, 0
    for name, parameter in model.named_parameters():
        # Note: ov_classifier is not inside the main network
        if 'ov_classifier' not in name:
            # print(name)
            total_params += parameter.numel()
        else:
            # print(name)
            continue
        # total_params += parameter.numel()
        if not parameter.requires_grad:
            continue
        params = parameter.numel()
        table.add_row([name, params])
        trainable_params += params
    print(table)
    print(f"Total Params: {total_params}, Trainable Params: {trainable_params}, Percentage: {trainable_params / total_params}")
    return trainable_params


def count_parameters_depth(model):
    from prettytable import PrettyTable
    table = PrettyTable(["Modules", "Parameters"])
    trainable_params, total_params = 0, 0
    params_lora, params_zoedepth, params_pretrain, params_trainable_zoe = 0, 0, 0, 0
    for name, parameter in model.named_parameters():
        # Ov classifier is not inside the main network
        if 'ov_classifier' in name:
            continue

        if 'pretrain' in name:
            params_pretrain += parameter.numel()
            if 'lora' in name:
                params_lora += parameter.numel()
        else:
            params_zoedepth += parameter.numel()
            if 'lora' in name:
                # print("================== LoRA ERROR ====================")
                assert False, "LoRA counting error"
            if parameter.requires_grad:
                params_trainable_zoe += parameter.numel()
            else:
                print(name, parameter.requires_grad)
                continue

        total_params += parameter.numel()
        params = parameter.numel()
        table.add_row([name, params])
        if parameter.requires_grad:
            trainable_params += params
    print(table)
    print(f"Total Params: {total_params}, Trainable Params: {trainable_params}, Percentage: {trainable_params / total_params}")
    print(f"LoRA Params: {params_lora}, D-Backbone (e.g. MiDaS) Params: {params_pretrain}, "
          f"D-Head (e.g. ZoeDepth) Params: {params_zoedepth}, Trainable Params in D-Head: {params_trainable_zoe}.")
    return trainable_params


def count_parameters_full(model):
    from prettytable import PrettyTable
    table = PrettyTable(["Modules", "Parameters"])
    trainable_params, total_params = 0, 0
    params_depth, params_3d_base, params_hsa, params_clip, params_temporal = 0, 0, 0, 0, 0
    for name, parameter in model.named_parameters():
        # Ov classifier is not inside the main network
        if 'ov_classifier' in name:
            continue
        if 'depth' in name:
            params_depth += parameter.numel()
        elif 'clip_visual_extractor' in name or 'clip_rec_head' in name:
            params_clip += parameter.numel()
        elif '3d' in name or 'occ_decoder' in name:
            if 'temporal' in name:
                params_temporal += parameter.numel()
            else:
                params_3d_base += parameter.numel()
        elif 'highres_side_adaptor' in name:
            params_hsa += parameter.numel()
        else:
            print(name, parameter.requires_grad)
            continue

        total_params += parameter.numel()
        params = parameter.numel()
        table.add_row([name, params])
        if parameter.requires_grad:
            trainable_params += params
    print(table)
    print(f"Total Params: {total_params}, Trainable Params: {trainable_params}, Percentage: {trainable_params / total_params}")
    print(f"Depth Params: {params_depth}, 3D Decoder Params: {params_3d_base}, HSA Params: {params_hsa}, Temporal Params: {params_temporal}, "
          f"CLIP ViT-B/L Params: {params_clip}")
    return trainable_params

