auto_scale_lr = dict(base_batch_size=48, enable=False)
backend_args = None
class_names = [
    'Pedestrian',
    'Cyclist',
    'Car',
]
data_root = 'data/talk2radar/lidar/'
dataset_type = 'Talk2RadarDataset'
default_hooks = dict(
    checkpoint=dict(interval=5, type='CheckpointHook'),
    logger=dict(interval=50, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(type='Det3DVisualizationHook'))
default_scope = 'mmdet3d'
env_cfg = dict(
    cudnn_benchmark=False,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))
eval_pipeline = [
    dict(
        backend_args=None,
        coord_type='LIDAR',
        load_dim=7,
        type='LoadPointsFromFile',
        use_dim=7),
    dict(keys=[
        'points',
    ], type='Pack3DDetInputs'),
]
find_unused_parameters = True
input_modality = dict(use_camera=True, use_lidar=True, use_radar=True)
launcher = 'none'
load_from = None
log_level = 'INFO'
log_processor = dict(by_epoch=True, type='LogProcessor', window_size=50)
metainfo = dict(classes=[
    'Pedestrian',
    'Cyclist',
    'Car',
])
model = dict(
    data_preprocessor=dict(
        type='Det3DDataPreprocessor',
        voxel=True,
        voxel_layer=dict(
            max_num_points=32,
            max_voxels=(
                16000,
                40000,
            ),
            point_cloud_range=[
                0,
                -25.6,
                -3,
                51.2,
                25.6,
                2,
            ],
            voxel_size=[
                0.16,
                0.16,
                5,
            ])),
    fusion_ops=dict(
        feature_dim_list=[
            64,
            128,
            256,
        ], text_dim=768, type='ThreeStageDGGF'),
    pts_backbone=dict(
        conv_cfg=dict(bias=False, type='Conv2d'),
        in_channels=64,
        layer_nums=[
            3,
            5,
            5,
        ],
        layer_strides=[
            2,
            2,
            2,
        ],
        norm_cfg=dict(eps=0.001, momentum=0.01, type='BN'),
        out_channels=[
            64,
            128,
            256,
        ],
        type='SECOND'),
    pts_bbox_head=dict(
        bbox_coder=dict(
            code_size=7,
            max_num=500,
            out_size_factor=4,
            pc_range=[
                0,
                -25.6,
            ],
            post_center_range=[
                0,
                -25.6,
                -3,
                51.2,
                25.6,
                2,
            ],
            score_threshold=0.1,
            type='CenterPointBBoxCoder',
            voxel_size=[
                0.16,
                0.16,
            ]),
        common_heads=dict(
            dim=(
                3,
                2,
            ), height=(
                1,
                2,
            ), reg=(
                2,
                2,
            ), rot=(
                2,
                2,
            )),
        in_channels=384,
        loss_bbox=dict(
            loss_weight=0.25, reduction='mean', type='mmdet.L1Loss'),
        loss_cls=dict(reduction='mean', type='mmdet.GaussianFocalLoss'),
        norm_bbox=True,
        separate_head=dict(
            dcn_config=dict(
                bias=False,
                groups=4,
                in_channels=128,
                kernel_size=3,
                out_channels=128,
                padding=1,
                type='DCN'),
            final_kernel=3,
            init_bias=-2.19,
            type='DCNSeparateHead'),
        share_conv_channel=128,
        tasks=[
            dict(class_names=[
                'Car',
            ], num_class=1),
            dict(class_names=[
                'Cyclist',
            ], num_class=1),
            dict(class_names=[
                'Pedestrian',
            ], num_class=1),
        ],
        type='CenterHead'),
    pts_middle_encoder=dict(
        in_channels=64, output_shape=(
            320,
            320,
        ), type='PointPillarsScatter'),
    pts_neck=dict(
        in_channels=[
            64,
            128,
            256,
        ],
        norm_cfg=dict(eps=0.001, momentum=0.01, type='BN'),
        out_channels=[
            128,
            128,
            128,
        ],
        type='SECONDFPN',
        upsample_cfg=dict(bias=False, type='deconv'),
        upsample_strides=[
            0.5,
            1,
            2,
        ],
        use_conv_for_no_stride=True),
    pts_voxel_encoder=dict(
        feat_channels=[
            64,
        ],
        in_channels=4,
        point_cloud_range=[
            0,
            -25.6,
            -3,
            51.2,
            25.6,
            2,
        ],
        type='PillarFeatureNet',
        voxel_size=[
            0.16,
            0.16,
            5,
        ],
        with_distance=False),
    test_cfg=dict(
        pts=dict(
            max_per_img=500,
            max_pool_nms=False,
            min_radius=[
                4,
                0.85,
                0.175,
            ],
            nms_thr=0.2,
            nms_type='rotate',
            out_size_factor=4,
            pc_range=[
                0,
                -25.6,
            ],
            post_center_limit_range=[
                0,
                -25.6,
                -3,
                51.2,
                25.6,
                2,
            ],
            post_max_size=83,
            pre_max_size=1000,
            score_threshold=0.1,
            voxel_size=[
                0.16,
                0.16,
            ])),
    text_backbone=dict(
        pretrained_path=
        '/home/guanrunwei/workspace/talk2sensors-new/mmdet3d/models/pretrained_bert/albert-base-v2',
        type='TextEncoder'),
    train_cfg=dict(
        pts=dict(
            code_weights=[
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
            ],
            dense_reg=1,
            gaussian_overlap=0.1,
            grid_size=[
                320,
                320,
                1,
            ],
            max_objs=500,
            min_radius=2,
            out_size_factor=4,
            point_cloud_range=[
                0,
                -25.6,
                -3,
                51.2,
                25.6,
                2,
            ],
            voxel_size=[
                0.16,
                0.16,
                5,
            ])),
    type='CenterPoint')
optim_wrapper = dict(
    clip_grad=dict(max_norm=35, norm_type=2),
    optimizer=dict(
        betas=(
            0.95,
            0.99,
        ), lr=0.001, type='AdamW', weight_decay=0.0005),
    type='OptimWrapper')
param_scheduler = [
    dict(
        T_max=32.0,
        begin=0,
        by_epoch=True,
        convert_to_iter_based=True,
        end=32.0,
        eta_min=0.01,
        type='CosineAnnealingLR'),
    dict(
        T_max=48.0,
        begin=32.0,
        by_epoch=True,
        convert_to_iter_based=True,
        end=80,
        eta_min=1.0000000000000001e-07,
        type='CosineAnnealingLR'),
    dict(
        T_max=32.0,
        begin=0,
        by_epoch=True,
        convert_to_iter_based=True,
        end=32.0,
        eta_min=0.8947368421052632,
        type='CosineAnnealingMomentum'),
    dict(
        T_max=48.0,
        begin=32.0,
        convert_to_iter_based=True,
        end=80,
        eta_min=1,
        type='CosineAnnealingMomentum'),
]
point_cloud_range = [
    0,
    -25.6,
    -3,
    51.2,
    25.6,
    2,
]
resume = False
test_cfg = dict(type='TestLoop')
test_dataloader = dict(
    batch_size=1,
    dataset=dict(
        ann_file='talk2radar_infos_val.pkl',
        backend_args=None,
        box_type_3d='LiDAR',
        data_prefix=dict(img='testing/image_2', pts='training/velodyne'),
        data_root='data/talk2radar/lidar/',
        metainfo=dict(classes=[
            'Pedestrian',
            'Cyclist',
            'Car',
        ]),
        modality=dict(use_camera=True, use_lidar=True, use_radar=True),
        pipeline=[
            dict(
                backend_args=None,
                coord_type='LIDAR',
                load_dim=4,
                type='LoadPointsFromFile',
                use_dim=4),
            dict(type='RandomFlip3D'),
            dict(
                point_cloud_range=[
                    0,
                    -25.6,
                    -3,
                    51.2,
                    25.6,
                    2,
                ],
                type='PointsRangeFilter'),
            dict(
                keys=[
                    'points',
                    'gt_labels_3d',
                    'gt_bboxes_3d',
                    'radar_points',
                    'img',
                ],
                type='Pack3DDetInputs'),
        ],
        test_mode=True,
        type='Talk2RadarDataset'),
    drop_last=False,
    num_workers=1,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
test_evaluator = dict(
    ann_file='data/talk2radar/lidar/talk2radar_infos_val.pkl',
    format_only=True,
    metric='bbox',
    submission_prefix='results/kitti-3class/kitti_results',
    type='KittiMetric')
test_pipeline = [
    dict(
        backend_args=None,
        coord_type='LIDAR',
        load_dim=4,
        type='LoadPointsFromFile',
        use_dim=4),
    dict(type='RandomFlip3D'),
    dict(
        point_cloud_range=[
            0,
            -25.6,
            -3,
            51.2,
            25.6,
            2,
        ],
        type='PointsRangeFilter'),
    dict(
        keys=[
            'points',
            'gt_labels_3d',
            'gt_bboxes_3d',
            'radar_points',
            'img',
        ],
        type='Pack3DDetInputs'),
]
train_cfg = dict(max_epochs=80, type='EpochBasedTrainLoop', val_interval=1)
train_dataloader = dict(
    batch_size=4,
    dataset=dict(
        dataset=dict(
            ann_file='talk2radar_infos_train.pkl',
            backend_args=None,
            box_type_3d='LiDAR',
            data_prefix=dict(img='training/image_2', pts='training/velodyne'),
            data_root='data/talk2radar/lidar/',
            metainfo=dict(classes=[
                'Pedestrian',
                'Cyclist',
                'Car',
            ]),
            modality=dict(use_camera=True, use_lidar=True, use_radar=True),
            pipeline=[
                dict(
                    backend_args=None,
                    coord_type='LIDAR',
                    load_dim=4,
                    load_dim_radar=7,
                    type='LoadLidarRadarPointsFromFile',
                    use_dim=4,
                    use_dim_radar=7),
                dict(backend_args=None, type='LoadImageFromFile'),
                dict(
                    type='LoadAnnotations3D',
                    with_bbox_3d=True,
                    with_label_3d=True),
                dict(flip_ratio_bev_horizontal=0.5, type='RandomFlip3D'),
                dict(
                    point_cloud_range=[
                        0,
                        -25.6,
                        -3,
                        51.2,
                        25.6,
                        2,
                    ],
                    type='PointsRangeFilter'),
                dict(
                    point_cloud_range=[
                        0,
                        -25.6,
                        -3,
                        51.2,
                        25.6,
                        2,
                    ],
                    type='ObjectRangeFilter'),
                dict(type='PointShuffle'),
                dict(
                    keys=[
                        'points',
                        'gt_labels_3d',
                        'gt_bboxes_3d',
                        'radar_points',
                        'img',
                    ],
                    type='Pack3DDetInputs'),
            ],
            test_mode=False,
            type='Talk2RadarDataset'),
        times=2,
        type='RepeatDataset'),
    num_workers=8,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='DefaultSampler'))
train_pipeline = [
    dict(
        backend_args=None,
        coord_type='LIDAR',
        load_dim=4,
        load_dim_radar=7,
        type='LoadLidarRadarPointsFromFile',
        use_dim=4,
        use_dim_radar=7),
    dict(backend_args=None, type='LoadImageFromFile'),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True),
    dict(flip_ratio_bev_horizontal=0.5, type='RandomFlip3D'),
    dict(
        point_cloud_range=[
            0,
            -25.6,
            -3,
            51.2,
            25.6,
            2,
        ],
        type='PointsRangeFilter'),
    dict(
        point_cloud_range=[
            0,
            -25.6,
            -3,
            51.2,
            25.6,
            2,
        ],
        type='ObjectRangeFilter'),
    dict(type='PointShuffle'),
    dict(
        keys=[
            'points',
            'gt_labels_3d',
            'gt_bboxes_3d',
            'radar_points',
            'img',
        ],
        type='Pack3DDetInputs'),
]
val_cfg = dict(type='ValLoop')
val_dataloader = dict(
    batch_size=1,
    dataset=dict(
        ann_file='talk2radar_infos_val.pkl',
        box_type_3d='LiDAR',
        data_prefix=dict(pts='training/velodyne'),
        data_root='data/talk2radar/lidar/',
        metainfo=dict(classes=[
            'Pedestrian',
            'Cyclist',
            'Car',
        ]),
        modality=dict(use_camera=True, use_lidar=True, use_radar=True),
        pipeline=[
            dict(
                backend_args=None,
                coord_type='LIDAR',
                load_dim=4,
                type='LoadPointsFromFile',
                use_dim=4),
            dict(type='RandomFlip3D'),
            dict(
                point_cloud_range=[
                    0,
                    -25.6,
                    -3,
                    51.2,
                    25.6,
                    2,
                ],
                type='PointsRangeFilter'),
            dict(
                keys=[
                    'points',
                    'gt_labels_3d',
                    'gt_bboxes_3d',
                    'radar_points',
                    'img',
                ],
                type='Pack3DDetInputs'),
        ],
        test_mode=True,
        type='Talk2RadarDataset'),
    drop_last=False,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
val_evaluator = dict(
    ann_file='data/talk2radar/lidar/talk2radar_infos_val.pkl',
    backend_args=None,
    metric='bbox',
    type='KittiMetric')
vis_backends = [
    dict(type='LocalVisBackend'),
]
visualizer = dict(
    name='visualizer',
    type='Det3DLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
    ])
voxel_size = [
    0.16,
    0.16,
    5,
]
work_dir = './work_dirs/centerpoint_pillar02_second_talk2radar_lidar_radar5'
