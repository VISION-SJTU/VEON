# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import os

import torch
from mmcv.runner import BaseModule
from mmdet.models import DETECTORS
from torch.nn import functional as F

from .. import builder


@DETECTORS.register_module()
class VeonDepthCache(BaseModule):
    def __init__(self, depth_estimator, depth_pred_home, depth_size,
                 img_view_transformer=None, train_cfg=None, test_cfg=None):
        super().__init__()
        self.depth_estimator = builder.build_neck(depth_estimator)
        self.depth_pred_home = depth_pred_home
        self.depth_size = tuple(depth_size)
        self.img_view_transformer = (builder.build_neck(img_view_transformer)
                                     if img_view_transformer else None)
        self.reset_stats()
        for module in self.depth_estimator.modules():
            if hasattr(module, 'lora_A') and hasattr(module, 'merge_weights'):
                if getattr(module, 'merged', False):
                    raise RuntimeError('LoRA weights were merged before freezing.')
                module.merge_weights = False
        self.depth_estimator.requires_grad_(False)
        self.eval()

    def reset_stats(self):
        self.written = 0
        self.depth_error_sum = 0.
        self.valid_samples = 0

    def train(self, mode=True):
        super().train(mode)
        self.depth_estimator.eval()
        return self

    def train_step(self, data, optimizer=None):
        written = self(**data)
        self.written += written
        return dict(num_samples=len(data['img_metas']), written=written)

    def load_depth_checkpoint(self, filename):
        from mmcv.runner import _load_checkpoint
        checkpoint = _load_checkpoint(filename, map_location='cpu')
        weights = checkpoint.get('state_dict', checkpoint)
        depth = {}
        for name, value in weights.items():
            if name.startswith('module.'):
                name = name[len('module.'):]
            if name.startswith('depth_estimator.'):
                depth[name[len('depth_estimator.'):]] = value
        self.depth_estimator.load_state_dict(depth, strict=True)
        self.reset_stats()

    def _cache_path(self, token):
        key = token.split('-', 1)[0]
        return os.path.join(self.depth_pred_home, key[:2], key, token + '.tensor')

    @torch.no_grad()
    def forward(self, depth_img_inputs, img_metas, gt_depth=None):
        batch, cameras = depth_img_inputs.shape[:2]
        if len(img_metas) != batch or any(
                len(meta['unique_tokens']) != cameras for meta in img_metas):
            raise ValueError('Expected one cache token per input camera')

        pending = [i for i, meta in enumerate(img_metas)
                   if any(not os.path.isfile(self._cache_path(token))
                          for token in meta['unique_tokens'])]
        if not pending:
            return 0
        images = depth_img_inputs if len(pending) == batch else depth_img_inputs[pending]
        depth = self.estimate_depth(images, self.depth_size)['metric_depth']
        if gt_depth is not None:
            downsample = self.img_view_transformer.downsample_depth
            target = downsample(gt_depth[pending], downsample=16)
            pred = downsample(depth, downsample=8)
            valid = target < 9225
            counts = valid.flatten(1).sum(1)
            errors = (pred - target).abs().masked_fill(~valid, 0).flatten(1).sum(1)
            self.depth_error_sum += (errors / counts.clamp_min(1)).sum().item()
            self.valid_samples += (counts > 0).sum().item()
        return self.save_depth_batch(depth, [img_metas[i] for i in pending])

    def save_depth_batch(self, depth, img_metas):
        if depth.ndim != 4 or len(img_metas) != depth.shape[0]:
            raise ValueError('Depth [B,N,H,W] and metadata batch must agree')
        if any(len(meta['unique_tokens']) != depth.shape[1] for meta in img_metas):
            raise ValueError('Camera tokens and predicted depth must agree')
        depth = depth.detach().float().cpu()
        if not torch.isfinite(depth).all() or not (depth > 0).all():
            raise ValueError('Refusing to cache nonfinite or nonpositive depth')

        written = 0
        for sample, meta in zip(depth, img_metas):
            for image, token in zip(sample, meta['unique_tokens']):
                filename = self._cache_path(token)
                if os.path.isfile(filename):
                    continue
                os.makedirs(os.path.dirname(filename), exist_ok=True)
                temporary = filename + f'.{os.getpid()}.tmp'
                try:
                    torch.save(image.clone(), temporary)
                    os.replace(temporary, filename)
                    written += 1
                finally:
                    if os.path.exists(temporary):
                        os.unlink(temporary)
        return written

    def estimate_depth(self, depth_input, depth_size):
        B, N, C, H, W = depth_input.shape
        din = depth_input.view(-1, C, H, W)
        dout = self.depth_estimator(din)
        depth = dout['metric_depth']
        if depth.ndim == 3:
            depth = depth.unsqueeze(1)
        if depth.ndim != 4 or depth.shape[:2] != (B * N, 1):
            raise ValueError(f'Expected depth [{B * N},1,H,W], got {depth.shape}')
        if depth.shape[-2:] != depth_size:
            depth = F.interpolate(depth, depth_size, mode="bilinear", align_corners=True)
        dout['metric_depth'] = depth.reshape(B, N, *depth_size)
        return dout
