import torch
import torch.nn as nn
from tqdm import tqdm
import logging
import datetime
import random
import numpy as np
import os
from torch import Tensor
from collections import defaultdict

from load_data_rgbdscenes import test_data_loader
from models.model_rgbdscenes import I2PREG
from config_rgbdscenes import get_config

from vision3d.array_ops import (
    evaluate_correspondences,
    evaluate_sparse_correspondences,
    isotropic_registration_error,
    registration_rmse,
)
from vision3d.utils.opencv import registration_with_pnp_ransac
from vision3d.utils.tensor import tensor_to_array

def fix_random_seed(seed: int):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

def load_depth(cfg, data, mode):
    original_path = data["depth_file"]
    filename = os.path.splitext(original_path)[0] + ".npy"
    filename = os.path.join(cfg.output_root, "depth", mode, filename)
    depth = np.load(filename)
    depth = torch.from_numpy(depth).to(torch.float32).unsqueeze(0).unsqueeze(0).cuda()
    return depth

def move_to_cuda(x):
    if isinstance(x, list):
        x = [move_to_cuda(item) for item in x]
    elif isinstance(x, tuple):
        x = tuple([move_to_cuda(item) for item in x])
    elif isinstance(x, dict):
        x = {key: move_to_cuda(value) for key, value in x.items()}
    elif isinstance(x, Tensor):
        x = x.cuda()
    return x

def restore_checkpoint(ckpt_dir, state, device):
    loaded_state = torch.load(ckpt_dir, map_location=device)
    state["model"].load_state_dict(loaded_state["model"], strict=False)
    state["cosineScheduler"].load_state_dict(loaded_state["cosineScheduler"])
    state["optimizer"].load_state_dict(loaded_state["optimizer"])
    state["epoch"] = loaded_state["epoch"]
    return state

def test(cfg):
    fix_random_seed(cfg.seed)
    device = torch.device("cuda")

    os.makedirs(cfg.output_root, exist_ok=True)
    ckpt_dir = os.path.join(cfg.output_root, "ckpt_dir")
    os.makedirs(ckpt_dir, exist_ok=True)

    current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file = os.path.join(cfg.output_root, f"testing_log_{current_time}.txt")
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    test_loader, _ = test_data_loader(cfg)

    model = I2PREG(cfg).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-6)
    cosineScheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-5)

    state = dict(model=model, cosineScheduler=cosineScheduler, optimizer=optimizer, epoch=0)

    state = restore_checkpoint(os.path.join(ckpt_dir, f"ckpt_{cfg.ckptnum}.pth"), state, device="cpu")
    model = state["model"]

    model.eval()
    with torch.no_grad():
        progress_bar = tqdm(enumerate(test_loader), total=len(test_loader))
        scene_results = defaultdict(lambda: {"inlier_ratio": [], "feature_matching_recall": [], "registration_recall": [], "patch_inlier_ratio": []})
        for step, data in progress_bar:
            data = move_to_cuda(data)
            depth_pred = load_depth(cfg, data, "test")
            output = model(data, depth_pred, train=False)

            scene_name = data["scene_name"]
            image_id = data["image_id"]
            cloud_id = data["cloud_id"]
            image_file = data["image_file"]
            cloud_file = data["cloud_file"]
            depth_file = data["depth_file"]
            depth = data["depth"][0]
            transform = tensor_to_array(data["transform"])
            intrinsics = tensor_to_array(data["intrinsics"])
            overlap = data["overlap"]
            gt_image_corr_pixels = data["img_corr_pixels"]
            gt_pc_corr_indices = data["pcd_corr_indices"]

            pc_points_f = tensor_to_array(output["pc_points_f"])
            # pc_points_c = tensor_to_array(output["pc_points_c"])
            image_corr_points = tensor_to_array(output["image_corr_points"])        
            image_corr_pixels = tensor_to_array(output["image_corr_pixels"])
            pc_corr_points = tensor_to_array(output["pc_corr_points"])
            pc_corr_pixels = tensor_to_array(output["pc_corr_pixels"])
            image_corr_indices = tensor_to_array(output["image_corr_indices"])
            pc_corr_indices = tensor_to_array(output["pc_corr_indices"])
            corr_scores = tensor_to_array(output["corr_scores"])

            num_correspondences = image_corr_points.shape[0]

            if num_correspondences > 0:
                fine_matching_result_dict = evaluate_correspondences(
                    pc_corr_points,
                    image_corr_points,
                    transform,
                    positive_radius=cfg.eval_acceptance_radius,
                )
            else:
                fine_matching_result_dict = {"inlier_ratio": 0.0, "overlap": 0.0, "distance": 0.0}

            inlier_ratio = fine_matching_result_dict["inlier_ratio"]
            overlap = fine_matching_result_dict["overlap"]

            feature_matching_recall = float(inlier_ratio >= cfg.eval_inlier_ratio_threshold)

            if num_correspondences > 4:
                estimated_transform = registration_with_pnp_ransac(
                    pc_corr_points,
                    image_corr_pixels,
                    intrinsics,
                    num_iterations=cfg.ransac_num_iterations,
                    distance_tolerance=cfg.ransac_distance_tolerance,
                )
                rmse = registration_rmse(pc_points_f, transform, estimated_transform)
                registration_recall = float(rmse < cfg.eval_rmse_threshold)
            else:
                estimated_transform = None
                registration_recall = 0.0

            scene_results[scene_name]["inlier_ratio"].append(inlier_ratio)
            scene_results[scene_name]["feature_matching_recall"].append(feature_matching_recall)
            scene_results[scene_name]["registration_recall"].append(registration_recall)

            if cfg.test_save_results:
                save_path = os.path.join(cfg.output_root, "results")
                os.makedirs(save_path, exist_ok=True)
                file_name = os.path.join(save_path, scene_name, f"{image_id}_{cloud_id}.npz")
                np.savez_compressed(
                    file_name,
                    image_file=image_file,
                    cloud_file=cloud_file,
                    depth_file=depth_file,
                    depth=depth,
                    transform=transform,
                    intrinsics=intrinsics,
                    overlap=overlap,
                    pc_points_f=pc_points_f,
                    image_corr_indices = image_corr_indices,
                    pc_corr_indices = pc_corr_indices,
                    gt_image_corr_pixels = gt_image_corr_pixels,
                    gt_pc_corr_indices = gt_pc_corr_indices,
                    estimated_transform = estimated_transform,
                )

    ir = 0
    fmr = 0
    rr = 0
    for scene_name, result_dict in scene_results.items():
        inlier_ratio = np.mean(result_dict["inlier_ratio"])
        feature_matching_recall = np.mean(result_dict["feature_matching_recall"])
        registration_recall = np.mean(result_dict["registration_recall"])
        ir += inlier_ratio
        fmr += feature_matching_recall
        rr += registration_recall
        log_message = (
            f"Scene {scene_name:<{13}}, "
            f"inlier ratio: {inlier_ratio:.3f}, "
            f"feature matching recall: {feature_matching_recall:.3f}, "
            f"registration recall: {registration_recall:.3f}"
        )
        logger.info(log_message)
        print(log_message)

    ir = ir / 4
    fmr = fmr / 4
    rr = rr / 4
    logging.info(f"ir: {ir:.3f}, fmr: {fmr:.3f}, rr: {rr:.3f}")
    print(f"ir: {ir:.3f}, fmr: {fmr:.3f}, rr: {rr:.3f}")


if __name__ == "__main__":
    cfg = get_config()
    test(cfg)
