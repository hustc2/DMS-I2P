from vision3d.datasets.registration import SevenScenes2D3DHardPairDataset
from vision3d.utils.collate import GraphPyramid2D3DRegistrationCollateFn
from vision3d.utils.dataloader import build_dataloader, calibrate_neighbors_pack_mode


def train_valid_data_loader(cfg):
    train_dataset = SevenScenes2D3DHardPairDataset(
        cfg.dataset_dir,
        "train",
        max_points=cfg.train_max_points,
        return_corr_indices=True,
        matching_radius_2d=cfg.matching_radius_2d,
        matching_radius_3d=cfg.matching_radius_3d,
        scene_name=None,
        overlap_threshold=cfg.overlap_threshold,
        use_augmentation=True,
    )

    neighbor_limits = calibrate_neighbors_pack_mode(
        train_dataset,
        GraphPyramid2D3DRegistrationCollateFn,
        cfg.num_stages,
        cfg.base_voxel_size,
        cfg.base_voxel_size * cfg.kpconv_radius,
    )

    collate_fn = GraphPyramid2D3DRegistrationCollateFn(
        cfg.num_stages,
        cfg.base_voxel_size,
        cfg.base_voxel_size * cfg.kpconv_radius,
        neighbor_limits,
    )

    train_loader = build_dataloader(
        train_dataset,
        batch_size=cfg.train_batch_size,
        num_workers=cfg.train_num_workers,
        shuffle=True,
        collate_fn=collate_fn,
    )

    valid_dataset = SevenScenes2D3DHardPairDataset(
        cfg.dataset_dir,
        "val",
        max_points=cfg.test_max_points,
        return_corr_indices=True,
        matching_radius_2d=cfg.matching_radius_2d,
        matching_radius_3d=cfg.matching_radius_3d,
        scene_name=None,
        overlap_threshold=cfg.overlap_threshold,
    )

    valid_loader = build_dataloader(
        valid_dataset,
        batch_size=cfg.test_batch_size,
        num_workers=cfg.test_num_workers,
        shuffle=False,
        collate_fn=collate_fn,
    )

    return train_loader, valid_loader, neighbor_limits


def test_data_loader(cfg):
    train_dataset = SevenScenes2D3DHardPairDataset(
        cfg.dataset_dir,
        "train",
        max_points=cfg.train_max_points,
        return_corr_indices=True,
        matching_radius_2d=cfg.matching_radius_2d,
        matching_radius_3d=cfg.matching_radius_3d,
        scene_name=None,
        overlap_threshold=cfg.overlap_threshold,
        use_augmentation=True,
    )

    neighbor_limits = calibrate_neighbors_pack_mode(
        train_dataset,
        GraphPyramid2D3DRegistrationCollateFn,
        cfg.num_stages,
        cfg.base_voxel_size,
        cfg.base_voxel_size * cfg.kpconv_radius,
    )

    collate_fn = GraphPyramid2D3DRegistrationCollateFn(
        cfg.num_stages,
        cfg.base_voxel_size,
        cfg.base_voxel_size * cfg.kpconv_radius,
        neighbor_limits,
    )

    test_dataset = SevenScenes2D3DHardPairDataset(
        cfg.dataset_dir,
        "test",
        max_points=cfg.test_max_points,
        return_corr_indices=True,
        matching_radius_2d=cfg.matching_radius_2d,
        matching_radius_3d=cfg.matching_radius_3d,
        scene_name=None,
        overlap_threshold=cfg.overlap_threshold,
    )

    test_loader = build_dataloader(
        test_dataset,
        batch_size=cfg.test_batch_size,
        num_workers=cfg.test_num_workers,
        shuffle=False,
        collate_fn=collate_fn,
    )

    return test_loader, neighbor_limits
