# Copyright (c) Phigent Robotics. All rights reserved.
_base_ = ['../_base_/default_runtime.py']

depth_load_from = 'ckpts/depth_pretrain/zoedepth_pretrain.pth'
depth_pred_home = 'data/nuscenes/depth_cache/depth'
runner = dict(type='EpochBasedRunner', max_epochs=1)
checkpoint_config = None

data_config = dict(
    cams=[
        'CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT',
        'CAM_BACK', 'CAM_BACK_RIGHT'
    ],
    Ncams=6,
    input_size=(512, 1408),
    depth_input_size=(256, 704),
    resize=(0., 0.),
    rot=(0., 0.),
    flip=False,
    crop_h=(0., 0.),
    resize_test=0.,
)

grid_config = {
    'x': [-40, 40, 0.4],
    'y': [-40, 40, 0.4],
    'z': [-1, 5.4, 0.4],
    'depth': [1.0, 45.0, 0.5],
}

model = dict(
    type='VeonDepthCache',
    depth_pred_home=depth_pred_home,
    depth_size=tuple(size // 2 for size in data_config['input_size']),
    img_view_transformer=dict(
        type='LSSViewTransformerRaw',
        grid_config=grid_config,
        input_size=data_config['input_size']),
    depth_estimator=dict(
        type='ZoeDepthNKAdaptor',
        midas_model_type='DPT_BEiT_L_384',
        backbone='beitl16_384',
        non_negative=True,
        bin_embedding_dim=128,
        bin_centers_type='softplus',
        n_attractors=[16, 8, 4, 1],
        attractor_alpha=1000,
        attractor_gamma=2,
        attractor_kind='mean',
        attractor_type='inv',
        min_temp=0.0212,
        max_temp=50.0,
        memory_efficient=True,
        use_lora=True,
        lora_r=8,
    ),
)

data_root = 'data/nuscenes/'
train_pipeline = [
    dict(
        type='PrepareImageInputs',
        data_config=data_config,
        is_train=True,
        sequential=False,
        use_depth_input=True,
        depth_img_norm_method='midas'),
    dict(
        type='LoadAnnotationsBEVDepth',
        bda_aug_conf=dict(rot_lim=(0., 0.), scale_lim=(1., 1.),
                          flip_dx_ratio=0., flip_dy_ratio=0.),
        classes=[],
        is_train=True),
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=5, use_dim=5),
    dict(type='PointToMultiViewDepth', downsample=1, grid_config=grid_config),
    dict(type='Collect3D', keys=['depth_img_inputs', 'gt_depth'],
         meta_keys=['unique_tokens'])
]

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=2,
    train=dict(
        type='NuScenesDatasetOccpancy',
        data_root=data_root,
        ann_file=data_root + 'bevdetv2-nuscenes_infos_train.pkl',
        pipeline=train_pipeline,
        modality=dict(use_camera=True, use_lidar=False),
        img_info_prototype='bevdet',
        filter_empty_gt=False,
        test_mode=False))
