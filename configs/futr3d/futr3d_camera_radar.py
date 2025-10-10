auto_scale_lr = dict(base_batch_size=48, enable=False)
backend_args = None
class_names = [
    'Pedestrian', 'Cyclist', 'Car'
]
point_cloud_range = [0, -25.6, -3, 51.2, 25.6, 2]
voxel_size = [0.16, 0.16, 5]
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
input_modality = dict(use_camera=True, use_lidar=True, use_radar=True)
launcher = 'none'
load_from = None
log_level = 'INFO'
log_processor = dict(by_epoch=True, type='LogProcessor', window_size=50)
# lr = 0.001
metainfo = dict(classes=class_names)

radar_voxel_size = [0.2, 0.2, 4]
model = dict(
    type='FUTR3D',
    use_lidar=False,
    use_camera=True,
    use_radar=True,
    use_grid_mask=True,
    img_backbone=dict(
        type='ResNet',
        depth=101,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN2d', requires_grad=False),
        norm_eval=True,
        style='caffe',
        dcn=dict(type='DCNv2', deform_groups=1, fallback_on_stride=False),
        stage_with_dcn=(False, False, True, True)),
    img_neck=dict(
        type='FPN',
        in_channels=[256, 512, 1024, 2048],
        out_channels=256,
        start_level=1,
        add_extra_convs='on_output',
        num_outs=4,
        relu_before_extra_convs=True),
    radar_voxel_layer=dict(
        max_num_points=10, 
        voxel_size=radar_voxel_size, 
        max_voxels=(90000, 120000),
        point_cloud_range=point_cloud_range),
    radar_voxel_encoder=dict(
        type='RadarFeatureNet',
        in_channels=6,
        feat_channels=[32, 64],
        with_distance=False,
        point_cloud_range=point_cloud_range,
        voxel_size=radar_voxel_size,
        norm_cfg=dict(
            type='BN1d',
            eps=1.0e-3,
            momentum=0.01)
    ),
    radar_middle_encoder=dict(
        type='PointPillarsScatter',
        in_channels=64,
        output_shape=[128, 128],
    ),
    pts_bbox_head=dict(
        type='FUTR3DHead',
        num_query=900,
        num_classes=10,
        in_channels=256,
        use_dab=True,
        anchor_size=3,
        sync_cls_avg_factor=True,
        with_box_refine=True,
        as_two_stage=False,
        code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        pc_range=point_cloud_range,
        transformer=dict(
            type='FUTR3DTransformer', 
            use_dab=True,
            decoder=dict(
                type='FUTR3DTransformerDecoder',
                num_layers=6,
                return_intermediate=True,
                use_dab=True,
                anchor_size=3,
                transformerlayers=dict(
                    type='DetrTransformerDecoderLayer',
                    attn_cfgs=[
                        dict(
                            type='MultiheadAttention',
                            embed_dims=256,
                            num_heads=8,
                            dropout=0.1),
                        dict(
                            type='FUTR3DAttention',
                            use_lidar=False,
                            use_camera=True,
                            use_radar=True,
                            pc_range=point_cloud_range,
                            embed_dims=256)
                    ],
                    feedforward_channels=512,
                    ffn_dropout=0.1,
                    operation_order=('self_attn', 'norm', 'cross_attn', 'norm',
                                     'ffn', 'norm')))),
        positional_encoding=dict(
            type='SinePositionalEncoding',
            num_feats=128,
            normalize=True,
            offset=-0.5),
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=2.0),
        loss_bbox=dict(type='L1Loss', loss_weight=0.25),
        loss_iou=dict(type='GIoULoss', loss_weight=0.0)),
    # model training and testing settings
    train_cfg=dict(pts=dict(
        grid_size=[512, 512, 1],
        voxel_size=voxel_size,
        point_cloud_range=point_cloud_range,
        out_size_factor=4,
        assigner=dict(
            type='HungarianAssigner3D',
            cls_cost=dict(type='FocalLossCost', weight=2.0),
            reg_cost=dict(type='BBox3DL1Cost', weight=0.25),
            iou_cost=dict(type='IoUCost', weight=0.0), # Fake cost. This is just to make it compatible with DETR head. 
            pc_range=point_cloud_range))),
    test_cfg=dict(pts=dict(
        max_num=300,
        score_threshold=0,
        post_center_range=[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],
    )))

# model = dict(
#     type='CenterPoint',
#     data_preprocessor=dict(
#         type='Det3DDataPreprocessor',
#         voxel=True,
#         voxel_layer=dict(
#             max_num_points=32,
#             max_voxels=(16000, 40000),
#             point_cloud_range=point_cloud_range,
#             voxel_size=voxel_size)),
#     pts_voxel_encoder=dict(
#         feat_channels=[64],
#         in_channels=4,
#         point_cloud_range=point_cloud_range,
#         type='PillarFeatureNet',
#         # type='Radar7PillarFeatureNet',
#         voxel_size=voxel_size,
#         with_distance=False),
#     pts_middle_encoder=dict(
#         type='PointPillarsScatter', in_channels=64, output_shape=(320, 320)),
#     pts_backbone=dict(
#         type='SECOND',
#         in_channels=64,
#         out_channels=[64, 128, 256],
#         layer_nums=[3, 5, 5],
#         layer_strides=[2, 2, 2],
#         norm_cfg=dict(type='BN', eps=1e-3, momentum=0.01),
#         conv_cfg=dict(type='Conv2d', bias=False)),
#     text_backbone=dict(
#         type='TextEncoder',
#         pretrained_path="/home/guanrunwei/workspace/talk2sensors-new/mmdet3d/models/pretrained_bert/albert-base-v2",
#     ),
#     fusion_ops=dict(
#         type='ThreeStageDGGF',
#         text_dim=768,
#         feature_dim_list=[64, 128, 256], 
#     ),
#     pts_neck=dict(
#         type='SECONDFPN',
#         in_channels=[64, 128, 256],
#         out_channels=[128, 128, 128],
#         upsample_strides=[0.5, 1, 2],
#         norm_cfg=dict(type='BN', eps=1e-3, momentum=0.01),
#         upsample_cfg=dict(type='deconv', bias=False),
#         use_conv_for_no_stride=True),
#     pts_bbox_head=dict(
#         type='CenterHead',
#         in_channels=sum([128, 128, 128]),
#         tasks=[
#             dict(num_class=1, class_names=['Car']),
#             dict(num_class=1, class_names=['Cyclist']),
#             dict(num_class=1, class_names=['Pedestrian']),
#         ],
#         common_heads=dict(
#             # reg=(2, 2), height=(1, 2), dim=(3, 2), rot=(2, 2), vel=(2, 2)), # by zrx
#             reg=(2, 2), height=(1, 2), dim=(3, 2), rot=(2, 2)),
#         share_conv_channel=128,
#         bbox_coder=dict(
#             type='CenterPointBBoxCoder',
#             # post_center_range=[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],
#             post_center_range=[0, -25.6, -3, 51.2, 25.6, 2],
#             pc_range = [0, -25.6], # added by zrx
#             max_num=500,
#             score_threshold=0.1,
#             out_size_factor=4,
#             voxel_size=voxel_size[:2],
#             # code_size=9),
#             code_size=7), # by zrx
#         separate_head=dict(
#             type='DCNSeparateHead',
#             dcn_config=dict(
#             type='DCN',
#             in_channels=128,
#             out_channels=128,
#             kernel_size=3,
#             padding=1,
#             groups=4,
#             bias=False
#         ),
#             init_bias=-2.19, 
#             final_kernel=3),
#         # separate_head=dict(
#         #     type='SeparateHead', init_bias=-2.19, final_kernel=3),
#         loss_cls=dict(type='mmdet.GaussianFocalLoss', reduction='mean'),
#         loss_bbox=dict(
#             type='mmdet.L1Loss', reduction='mean', loss_weight=0.25),
#         norm_bbox=True),
#     # model training and testing settings
#     train_cfg=dict(
#         pts=dict(
#             point_cloud_range=point_cloud_range, #added by zrx
#             # grid_size=[512, 512, 1],
#             grid_size=[320, 320, 1], # by zrx
#             voxel_size=voxel_size,
#             out_size_factor=4,
#             dense_reg=1,
#             gaussian_overlap=0.1,
#             max_objs=500,
#             min_radius=2,
#             # code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2])),
#             code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])), # by zrx
#     test_cfg=dict(
#         pts=dict(
#             post_center_limit_range=[0, -25.6, -3, 51.2, 25.6, 2],
#             max_per_img=500,
#             max_pool_nms=False,
#             # min_radius=[4, 12, 10, 1, 0.85, 0.175],
#             min_radius=[4, 0.85, 0.175], # car, cyclist, pedestrian by zrx
#             score_threshold=0.1,
#             pc_range=[0, -25.6], # need to change
#             out_size_factor=4,
#             voxel_size=voxel_size[:2],
#             nms_type='rotate',
#             pre_max_size=1000,
#             post_max_size=83,
#             nms_thr=0.2)))
fp16 = dict(loss_scale='dynamic')
optim_wrapper = dict(
    clip_grad=dict(max_norm=35, norm_type=2),
    optimizer=dict(
        betas=(0.95,0.99), lr=0.001, type='AdamW', weight_decay=5e-4),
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

resume = False

train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=80,
    val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop') 
# test_cfg = dict()

# train_pipeline = [
#     dict(
#         backend_args=None,
#         coord_type='LIDAR',
#         load_dim=7,
#         type='LoadPointsFromFile',
#         use_dim=7),
#     dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True),
#     dict(flip_ratio_bev_horizontal=0.5, type='RandomFlip3D'),
#     dict(
#         point_cloud_range=point_cloud_range,
#         type='PointsRangeFilter'),
#     dict(
#         point_cloud_range=point_cloud_range,
#         type='ObjectRangeFilter'),
#     dict(type='PointShuffle'),
#     dict(
#         keys=['points', 'gt_labels_3d','gt_bboxes_3d'],
#         type='Pack3DDetInputs'),
# ]

train_pipeline = [
    dict(
        backend_args=None,
        coord_type='LIDAR',
        load_dim=4,
        load_dim_radar=7,
        type='LoadLidarRadarPointsFromFile',
        use_dim=4,
        use_dim_radar=7),
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True),
    dict(flip_ratio_bev_horizontal=0.5, type='RandomFlip3D'),
    dict(
        point_cloud_range=point_cloud_range,
        type='PointsRangeFilter'),
    dict(
        point_cloud_range=point_cloud_range,
        type='ObjectRangeFilter'),
    dict(type='PointShuffle'),
    dict(
        keys=['points', 'gt_labels_3d','gt_bboxes_3d', 'radar_points', 'img'], #zrx for lidar+radar
        type='Pack3DDetInputs'),
]

test_pipeline = [
    dict(
        backend_args=None,
        coord_type='LIDAR',
        load_dim=4,
        type='LoadPointsFromFile',
        use_dim=4),
    dict(type='RandomFlip3D'),
    dict(
        type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(keys=['points', 'gt_labels_3d','gt_bboxes_3d', 'radar_points', 'img'], 
         type='Pack3DDetInputs'),
]

train_dataloader = dict(
    batch_size=4,
    dataset=dict(
        dataset=dict(
            ann_file='talk2radar_infos_train.pkl',
            backend_args=None,
            box_type_3d='LiDAR',
            data_prefix=dict(pts='training/velodyne', img='training/image_2'),
            data_root=data_root,
            metainfo=metainfo,
            modality=input_modality,
            pipeline=train_pipeline,
            test_mode=False,
            type=dataset_type),
        times=2,
        type='RepeatDataset'),
    num_workers=8,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='DefaultSampler'))

test_dataloader = dict(
    batch_size=1,
    dataset=dict(
        # ann_file='kitti_infos_val.pkl',
        ann_file='talk2radar_infos_val.pkl',
        backend_args=None,
        box_type_3d='LiDAR',
        data_prefix=dict(pts='training/velodyne', img='testing/image_2'),
        data_root=data_root,
        metainfo=metainfo,
        modality=input_modality,
        pipeline=test_pipeline,
        test_mode=True,
        type=dataset_type),
    drop_last=False,
    num_workers=1,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))

# test_evaluator = dict(
#     ann_file='data/vod/radar_5frames/kitti_infos_val.pkl',
#     backend_args=None,
#     metric='bbox',
#     type='KittiMetric') # for eval locally
test_evaluator = dict(
    type='KittiMetric',
    ann_file='data/talk2radar/lidar/talk2radar_infos_val.pkl',
    metric='bbox',
    format_only=True,
    submission_prefix='results/kitti-3class/kitti_results') # for submission

val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(pts='training/velodyne'),
        ann_file='talk2radar_infos_val.pkl',
        pipeline=test_pipeline,
        modality=input_modality,
        test_mode=True,
        metainfo=metainfo,
        box_type_3d='LiDAR'))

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

find_unused_parameters = True 