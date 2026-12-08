import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

def get_config():
    parser = argparse.ArgumentParser()

    # General experiment settings
    parser.add_argument("--output_root", default=str(PROJECT_ROOT / "output" / "RGBDScenesV2"))
    parser.add_argument("--seed", type=int, default=406)

    # Data
    parser.add_argument("--dataset_dir", default=str(PROJECT_ROOT / "data" / "RGBDScenesV2"))
    parser.add_argument("--matching_radius_3d", type=float, default=0.0375)
    parser.add_argument("--matching_radius_2d", type=float, default=8.0)
    parser.add_argument("--overlap_threshold", type=float, default=None)

    # Train settings
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--train_num_workers", type=int, default=8)
    parser.add_argument("--train_max_points", type=int, default=30000)
    parser.add_argument("--num_epochs", type=int, default=20)
    parser.add_argument("--save_freq", type=int, default=4)
    parser.add_argument("--eval_freq", type=int, default=1)
    parser.add_argument("--resume", type=bool, default=True)

    # Test settings
    parser.add_argument("--checkpoint", help="Model weights or a training checkpoint (default: ckpt/model_rgbdscenes.pth).")
    parser.add_argument("--ckptnum", type=int, help="Legacy checkpoint number under --output_root/ckpt_dir.")
    parser.add_argument("--test_batch_size", type=int, default=1)
    parser.add_argument("--test_num_workers", type=int, default=8)
    parser.add_argument("--test_max_points", type=int, default=30000)
    parser.add_argument("--is_test", type=bool, default=True)
    parser.add_argument("--test_save_results", type=bool, default=False)

    # Evaluation
    parser.add_argument("--eval_acceptance_overlap", type=float, default=0.3)
    parser.add_argument("--eval_acceptance_radius", type=float, default=0.05)
    parser.add_argument("--eval_inlier_ratio_threshold", type=float, default=0.1)
    parser.add_argument("--eval_rmse_threshold", type=float, default=0.1)

    # RANSAC
    parser.add_argument("--ransac_distance_tolerance", type=float, default=8.0)
    parser.add_argument("--ransac_num_iterations", type=int, default=50000)

    # Model settings
    parser.add_argument("--pc_num_points_in_patch", type=int, default=128)
    parser.add_argument("--pc_min_node_size", nargs="+", default=[5, 3, 2])

    # Point backbone
    parser.add_argument("--num_stages", type=int, default=4)
    parser.add_argument("--base_voxel_size", type=float, default=0.025)
    parser.add_argument("--kernel_size", type=int, default=15)
    parser.add_argument("--kpconv_radius", type=float, default=2.5)
    parser.add_argument("--kpconv_sigma", type=float, default=2.0)
    parser.add_argument("--input_dim", type=int, default=1)
    parser.add_argument("--init_dim", type=int, default=64)
    parser.add_argument("--output_dim", type=int, default=128)

    # Coarse Matching
    parser.add_argument("--num_correspondences", type=int, nargs='+', default=[96, 108, 120])
    parser.add_argument("--coarse_matching_topk", type=int, nargs='+', default=[5, 3, 3])
    parser.add_argument("--similarity_threshold", type=float, nargs='+', default=[0.85, 0.85, 0.85])

    # Transformer
    parser.add_argument("--img_input_dim", type=int, nargs='+', default=[768, 512, 384])
    parser.add_argument("--pc_input_dim", type=int, nargs='+', default=[1024, 512, 256])
    parser.add_argument("--hidden_dim", type=int, nargs='+', default=[256, 256, 256])
    parser.add_argument("--img_output_dim", type=int, nargs='+', default=[256, 256, 256])
    parser.add_argument("--pc_output_dim", type=int, nargs='+', default=[256, 256, 256])
    parser.add_argument("--num_heads", type=int, nargs='+', default=[4, 4, 4])
    parser.add_argument("--blocks", nargs="+", default=["self", "cross", "self", "cross", "self", "cross"])

    # Coarse Loss
    parser.add_argument("--loss_coarse_positive_margin", type=float, default=0.1)
    parser.add_argument("--loss_coarse_negative_margin", type=float, default=1.4)
    parser.add_argument("--loss_coarse_positive_optimal", type=float, default=0.1)
    parser.add_argument("--loss_coarse_negative_optimal", type=float, default=1.4)
    parser.add_argument("--loss_coarse_log_scale", type=float, default=40)
    parser.add_argument("--loss_coarse_positive_overlap", type=float, default=0.3)
    parser.add_argument("--loss_coarse_negative_overlap", type=float, default=0.2)

    # Fine Loss
    parser.add_argument("--loss_fine_positive_margin", type=float, default=0.1)
    parser.add_argument("--loss_fine_negative_margin", type=float, default=1.4)
    parser.add_argument("--loss_fine_positive_optimal", type=float, default=0.1)
    parser.add_argument("--loss_fine_negative_optimal", type=float, default=1.4)
    parser.add_argument("--loss_fine_log_scale", type=float, default=24)
    parser.add_argument("--loss_fine_positive_radius_3d", type=float, default=0.0375)
    parser.add_argument("--loss_fine_negative_radius_3d", type=float, default=0.1)
    parser.add_argument("--loss_fine_positive_radius_2d", type=float, default=8.0)
    parser.add_argument("--loss_fine_negative_radius_2d", type=float, default=12.0)
    parser.add_argument("--loss_fine_max_correspondences", type=int, default=256)

    args = parser.parse_args()
    if args.checkpoint is None:
        if args.ckptnum is None:
            args.checkpoint = str(PROJECT_ROOT / "ckpt" / "model_rgbdscenes.pth")
        else:
            args.checkpoint = str(Path(args.output_root) / "ckpt_dir" / f"ckpt_{args.ckptnum}.pth")

    return args
