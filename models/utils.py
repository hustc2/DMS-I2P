from typing import Tuple

import torch
from torch import Tensor
import torch.nn as nn
import numpy as np
import hdbscan

from vision3d.ops import apply_transform, index_select, knn, masked_mean, pairwise_distance, mutual_topk_select


def batchify(knn_inputs, block_h, block_w, stride):
    squeeze_last = False
    if knn_inputs.dim() == 2:
        knn_inputs = knn_inputs.unsqueeze(-1)
        squeeze_last = True

    num_inputs, num_neighbors, num_channels = knn_inputs.shape
    assert num_neighbors == block_h * block_w
    knn_inputs = knn_inputs.view(num_inputs, block_h // stride, stride, block_w // stride, stride, num_channels)
    knn_inputs = knn_inputs.permute(0, 2, 4, 1, 3, 5).contiguous()
    knn_inputs = knn_inputs.view(num_inputs * stride * stride, (block_h // stride) * (block_w // stride), num_channels)

    if squeeze_last:
        knn_inputs = knn_inputs.squeeze(-1)

    return knn_inputs


@torch.no_grad()
def patchify(
    img_points: Tensor,
    img_pixels: Tensor,
    img_masks: Tensor,
    img_h_f: int,
    img_w_f: int,
    img_h_c: int,
    img_w_c: int,
    stride: int = 1,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    assert img_h_f % img_h_c == 0, f"Image height must be divisible by patch height ({img_h_f} vs {img_h_c})."
    assert img_w_f % img_w_c == 0, f"Image width must be divisible by patch width ({img_w_f} vs {img_w_c})."
    indices = torch.arange(img_h_f * img_w_f).cuda().view(img_h_f, img_w_f)  #(480, 640)
    knn_indices = indices.view(img_h_c, img_h_f // img_h_c, img_w_c, img_w_f // img_w_c)  # (H', H/H', W', W/W') (15, 32, 20, 32)
    knn_indices = knn_indices.permute(0, 2, 1, 3).contiguous()  # (H', W', H/H', W/W') (15, 20, 32, 32)
    if stride > 1:
        knn_indices = knn_indices[..., ::stride, ::stride].contiguous()  # (H', W', H/H'/S, W/W'/S) (15, 20, 16, 16)
    knn_indices = knn_indices.view(img_h_c * img_w_c, -1)  # (H'xW', BhxBw) (300, 256)
    knn_points = index_select(img_points, knn_indices, dim=0)
    knn_pixels = index_select(img_pixels, knn_indices, dim=0)
    knn_masks = index_select(img_masks, knn_indices, dim=0)
    masks = torch.any(knn_masks, dim=1)
    return knn_points, knn_pixels, knn_indices, knn_masks, masks


@torch.no_grad()
def get_2d3d_node_correspondences(
    img_masks: Tensor,
    img_knn_points: Tensor,
    img_knn_pixels: Tensor,
    img_knn_masks: Tensor,
    pcd_masks: Tensor,
    pcd_knn_points: Tensor,
    pcd_knn_pixels: Tensor,
    pcd_knn_masks: Tensor,
    transform: Tensor,
    pos_radius_2d: float,
    pos_radius_3d: float,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Generate 2D-3D ground-truth superpoint/patch correspondences.

    Each patch is composed of at most k-nearest points of the corresponding superpoint.
    A pair of points match if their 3D distance is below `pos_radius_3d` AND their 2D distance is below `pos_radius_2d`.

    Args:
        img_masks (tensor[bool]): (M,)
        img_knn_points (tensor): (M, Ki, 3)
        img_knn_pixels (tensor): (M, Ki, 2)
        img_knn_masks (tensor[bool]): (M, Ki)
        pcd_masks (tensor[bool]): (N,)
        pcd_knn_points (tensor): (N, Kc, 3)
        pcd_knn_pixels (tensor): (N, Kc, 3)
        pcd_knn_masks (tensor[bool]): (N, Kc)
        transform (tensor): (4, 4)
        pos_radius_2d (float)
        pos_radius_3d (float)

    Returns:
        src_corr_indices (LongTensor): (C,)
        tgt_corr_indices (LongTensor): (C,)
        corr_overlaps (Tensor): (C,)
    """
    pcd_knn_points = apply_transform(pcd_knn_points, transform)  # (N, Kc, 3)

    img_centers = masked_mean(img_knn_points, img_knn_masks)  # (M, 3)
    pcd_centers = masked_mean(pcd_knn_points, pcd_knn_masks)  # (N, 3)

    # filter out non-overlapping patches using enclosing sphere
    img_knn_dists = torch.linalg.norm(img_knn_points - img_centers.unsqueeze(1), dim=-1)  # (M, K)
    img_knn_dists[~img_knn_masks] = 0.0
    img_max_dists = img_knn_dists.max(1)[0]  # (M,)
    pcd_knn_dists = torch.linalg.norm(pcd_knn_points - pcd_centers.unsqueeze(1), dim=-1)  # (N, K)
    pcd_knn_dists[~pcd_knn_masks] = 0.0
    pcd_max_dists = pcd_knn_dists.max(1)[0]  # (N,)
    dist_mat = torch.sqrt(pairwise_distance(img_centers, pcd_centers))  # (M, N)
    intersect_mat = torch.gt(img_max_dists.unsqueeze(1) + pcd_max_dists.unsqueeze(0) + pos_radius_3d - dist_mat, 0.0)
    intersect_mat = torch.logical_and(intersect_mat, img_masks.unsqueeze(1))
    intersect_mat = torch.logical_and(intersect_mat, pcd_masks.unsqueeze(0))
    candidate_img_indices, candidate_pcd_indices = torch.nonzero(intersect_mat, as_tuple=True)

    num_candidates = candidate_img_indices.shape[0]

    # select potential patch pairs, compute correspondence matrix
    img_knn_points = img_knn_points[candidate_img_indices]  # (B, Ki, 3)
    img_knn_pixels = img_knn_pixels[candidate_img_indices]  # (B, Ki, 2)
    img_knn_masks = img_knn_masks[candidate_img_indices]  # (B, Ki)
    pcd_knn_points = pcd_knn_points[candidate_pcd_indices]  # (B, Kc, 3)
    pcd_knn_pixels = pcd_knn_pixels[candidate_pcd_indices]  # (B, Kc, 2)
    pcd_knn_masks = pcd_knn_masks[candidate_pcd_indices]  # (B, Ki)

    # compute 2d overlap masks
    img_knn_min_distances_3d, img_knn_min_indices_3d = knn(img_knn_points, pcd_knn_points, k=1, return_distance=True)
    img_knn_min_distances_3d = img_knn_min_distances_3d.squeeze(-1)
    img_knn_min_indices_3d = img_knn_min_indices_3d.squeeze(-1)
    img_knn_batch_indices_3d = torch.arange(num_candidates).cuda().unsqueeze(1).expand_as(img_knn_min_indices_3d)
    img_knn_min_pcd_pixels = pcd_knn_pixels[img_knn_batch_indices_3d, img_knn_min_indices_3d]
    img_knn_min_distances_2d = torch.linalg.norm(img_knn_pixels - img_knn_min_pcd_pixels, dim=-1)
    img_knn_min_pcd_masks = pcd_knn_masks[img_knn_batch_indices_3d, img_knn_min_indices_3d]
    img_knn_overlap_masks_3d = torch.lt(img_knn_min_distances_3d, pos_radius_3d)
    img_knn_overlap_masks_2d = torch.lt(img_knn_min_distances_2d, pos_radius_2d)
    img_knn_overlap_masks = torch.logical_and(img_knn_overlap_masks_2d, img_knn_overlap_masks_3d)
    img_knn_overlap_masks = torch.logical_and(img_knn_overlap_masks, img_knn_min_pcd_masks)
    img_knn_overlap_masks = torch.logical_and(img_knn_overlap_masks, img_knn_masks)

    # compute 3d overlap masks
    pcd_knn_min_distances_3d, pcd_knn_min_indices_3d = knn(pcd_knn_points, img_knn_points, k=1, return_distance=True)
    pcd_knn_min_distances_3d = pcd_knn_min_distances_3d.squeeze(-1)
    pcd_knn_min_indices_3d = pcd_knn_min_indices_3d.squeeze(-1)
    pcd_knn_batch_indices_3d = torch.arange(num_candidates).cuda().unsqueeze(1).expand_as(pcd_knn_min_indices_3d)
    pcd_knn_min_img_pixels = img_knn_pixels[pcd_knn_batch_indices_3d, pcd_knn_min_indices_3d]
    pcd_knn_min_distances_2d = torch.linalg.norm(pcd_knn_pixels - pcd_knn_min_img_pixels, dim=-1)
    pcd_knn_min_img_masks = img_knn_masks[pcd_knn_batch_indices_3d, pcd_knn_min_indices_3d]
    pcd_knn_overlap_masks_3d = torch.lt(pcd_knn_min_distances_3d, pos_radius_3d)
    pcd_knn_overlap_masks_2d = torch.lt(pcd_knn_min_distances_2d, pos_radius_2d)
    pcd_knn_overlap_masks = torch.logical_and(pcd_knn_overlap_masks_2d, pcd_knn_overlap_masks_3d)
    pcd_knn_overlap_masks = torch.logical_and(pcd_knn_overlap_masks, pcd_knn_min_img_masks)
    pcd_knn_overlap_masks = torch.logical_and(pcd_knn_overlap_masks, pcd_knn_masks)

    # compute overlaps
    img_overlap_counts = img_knn_overlap_masks.sum(1)  # (B,)
    pcd_overlap_counts = pcd_knn_overlap_masks.sum(1)  # (B,)
    img_total_counts = img_knn_masks.sum(-1)  # (B,)
    pcd_total_counts = pcd_knn_masks.sum(-1)  # (B,)
    img_overlap_ratios = img_overlap_counts.float() / img_total_counts.float()  # (B,)
    pcd_overlap_ratios = pcd_overlap_counts.float() / pcd_total_counts.float()  # (B,)

    img_overlap_masks = torch.gt(img_overlap_ratios, 0.0)
    pcd_overlap_masks = torch.gt(pcd_overlap_ratios, 0.0)
    overlap_masks = torch.logical_and(img_overlap_masks, pcd_overlap_masks)
    img_corr_indices = candidate_img_indices[overlap_masks]
    pcd_corr_indices = candidate_pcd_indices[overlap_masks]
    img_corr_overlaps = img_overlap_ratios[overlap_masks]
    pcd_corr_overlaps = pcd_overlap_ratios[overlap_masks]

    return img_corr_indices, pcd_corr_indices, img_corr_overlaps, pcd_corr_overlaps


class CoarseSuperPointMatchingMutualTopk(nn.Module):
    def __init__(self, num_correspondences, k, threshold=None, mutual=True, eps=1e-8):
        super().__init__()
        self.num_correspondences = num_correspondences
        self.k = k
        self.threshold = threshold
        self.mutual = mutual
        self.eps = eps

    @staticmethod
    def _create_upsample_map(downsample_map, num_coarse_points):
        upsample_map = [[] for _ in range(num_coarse_points)]
        for fine_idx, coarse_idx in enumerate(downsample_map):
            upsample_map[coarse_idx.item()].append(fine_idx)

        upsample_map_tensors = [
            torch.tensor(indices, dtype=torch.long) if indices else torch.tensor([], dtype=torch.long)
            for indices in upsample_map
        ]
        return upsample_map_tensors

    def forward(
        self,
        src_feats,
        tgt_feats,
        src_shape,
        tgt_points_coarse,
        tgt_upsampling_map_indices,
        src_masks=None,
        tgt_masks=None,
        coarse_src_idx=None,
        coarse_tgt_idx=None,
        stride=2,
        radius=4, 
    ):

        # select top-k proposals for each superpoint
        score_mat = torch.sqrt(pairwise_distance(src_feats, tgt_feats, normalized=True) + self.eps)

        if coarse_src_idx is not None and coarse_tgt_idx is not None:
            num_src, num_tgt = score_mat.shape
            src_h_fine, src_w_fine = src_shape
            mask = torch.zeros_like(score_mat, dtype=torch.bool)

            tgt_downsample_map = tgt_upsampling_map_indices[:, 0]
            tgt_coarse_to_fine_map = self._create_upsample_map(tgt_downsample_map, tgt_points_coarse.shape[0])

            for s_coarse, t_coarse in zip(coarse_src_idx, coarse_tgt_idx):
                s_coarse = s_coarse.item()
                t_coarse = t_coarse.item()

                coarse_h, coarse_w = src_h_fine / stride, src_w_fine / stride
                s_coarse_y = s_coarse // coarse_w
                s_coarse_x = s_coarse % coarse_w
                s_fine_center_y = int((s_coarse_y + 0.5) * stride)
                s_fine_center_x = int((s_coarse_x + 0.5) * stride)

                s_ymin = max(0, s_fine_center_y - radius)
                s_ymax = min(src_h_fine, s_fine_center_y + radius + 1)
                s_xmin = max(0, s_fine_center_x - radius)
                s_xmax = min(src_w_fine, s_fine_center_x + radius + 1)

                t_fine_indices = tgt_coarse_to_fine_map[t_coarse].to(mask.device)

                if t_fine_indices.numel() > 0:
                    y_indices = torch.arange(s_ymin, s_ymax, device=mask.device).unsqueeze(1)
                    x_indices = torch.arange(s_xmin, s_xmax, device=mask.device).unsqueeze(0)
                    src_fine_indices = (y_indices * src_w_fine + x_indices).flatten()
                    mask[src_fine_indices.unsqueeze(1), t_fine_indices.unsqueeze(0)] = True

            score_mat = score_mat.masked_fill(~mask, float("inf"))

        if src_masks is not None:
            score_mat[~src_masks, :] = float("inf")
        if tgt_masks is not None:
            score_mat[:, ~tgt_masks] = float("inf")

        src_corr_indices, tgt_corr_indices, corr_scores = mutual_topk_select(score_mat, self.k, largest=False, threshold=None, mutual=self.mutual)

        # threshold
        if self.threshold is not None:
            num_correspondences = min(self.num_correspondences, corr_scores.numel())
            masks = torch.le(corr_scores, self.threshold)  # corr_scores≤ self.threshold记为True
            # print(masks.sum().item())
            if masks.sum().item() < num_correspondences:
                # not enough good correspondences, fallback to topk selection
                corr_scores, topk_indices = corr_scores.topk(k=num_correspondences, largest=False)
                src_corr_indices = src_corr_indices[topk_indices]
                tgt_corr_indices = tgt_corr_indices[topk_indices]
            else:
                src_corr_indices = src_corr_indices[masks]
                tgt_corr_indices = tgt_corr_indices[masks]
                corr_scores = corr_scores[masks]

        return src_corr_indices, tgt_corr_indices, corr_scores



def cluster_based_selection(
    image_corr_pixels: torch.Tensor,
    corr_scores: torch.Tensor,
    min_cluster_size: int = 5,
    mode: str = 'ratio',            # 'fixed' or 'ratio'
    num_per_cluster: int = 1,       # Used in 'fixed' mode
    selection_ratio: float = 0.85,  # Used in 'ratio' mode (85%)
    min_per_cluster: int = 5,       # Minimum points to keep per valid cluster
    keep_noise: bool = False        # Whether to include points classified as noise
) -> torch.Tensor:
    """
    Performs HDBSCAN clustering on 2D points and selects top points within each cluster.

    Args:
        image_corr_pixels (torch.Tensor): Pixel coordinates, shape (N, 2).
        corr_scores (torch.Tensor): Confidence scores for each point, shape (N,).
        min_cluster_size (int): Minimum number of points required to form a cluster (HDBSCAN param).
        mode (str): Selection mode within clusters ('fixed' or 'ratio').
        num_per_cluster (int): Number of points to keep per cluster in 'fixed' mode.
        selection_ratio (float): Ratio of points to keep per cluster in 'ratio' mode.
        min_per_cluster (int): Minimum number of points to keep from each valid cluster.
        keep_noise (bool): If True, points labeled as noise (-1) by HDBSCAN are included.

    Returns:
        torch.Tensor: Original indices of the selected points, shape (M,).
    """
    assert mode in ['fixed', 'ratio'], "mode must be 'fixed' or 'ratio'"
    device = corr_scores.device
    num_correspondences = len(corr_scores)

    if num_correspondences == 0:
        return torch.tensor([], dtype=torch.long, device=device)

    # HDBSCAN works with numpy arrays on CPU
    pixels_np = image_corr_pixels.cpu().numpy()
    scores_np = corr_scores.cpu().numpy() # We'll need scores later for ranking

    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size,
                              min_samples=None, # Often defaults well based on min_cluster_size
                              allow_single_cluster=True,
                              metric='euclidean')
    labels = clusterer.fit_predict(pixels_np)
    # labels shape: (N,) contains cluster ID for each point, -1 for noise

    final_indices_list = []
    original_indices_np = np.arange(num_correspondences) # Original positions: 0, 1, ..., N-1

    # Get unique cluster labels found
    unique_labels = np.unique(labels)

    for cluster_id in unique_labels:
        # Find original indices belonging to this cluster
        indices_in_cluster = original_indices_np[labels == cluster_id]
        num_in_cluster = len(indices_in_cluster)

        if cluster_id == -1:
            # Handle noise points
            if keep_noise:
                final_indices_list.append(torch.from_numpy(indices_in_cluster).to(device=device, dtype=torch.long))
            continue # Skip noise points if keep_noise is False

        # --- Logic for valid clusters (label >= 0) ---
        if num_in_cluster <= 0: # Should not happen with unique, but safe check
            continue

        # Get scores for points in this cluster
        scores_in_cluster = scores_np[indices_in_cluster]

        # Determine how many points to keep based on mode
        if mode == 'fixed':
            num_to_keep = min(num_per_cluster, num_in_cluster)
        else: # 'ratio'
            num_to_keep_by_ratio = int(np.ceil(num_in_cluster * selection_ratio)) # Use ceil to be inclusive
            num_to_keep = max(min_per_cluster, num_to_keep_by_ratio)
            num_to_keep = min(num_to_keep, num_in_cluster) # Ensure not exceeding total

        if num_to_keep > 0:
            # Find the indices of the top-k scores WITHIN this cluster
            # np.argsort sorts in ascending order, use [::-1] for descending
            sorted_local_indices = np.argsort(scores_in_cluster)[::-1]
            topk_local_indices = sorted_local_indices[:num_to_keep]

            # Map these local indices back to the original indices
            selected_original_indices = indices_in_cluster[topk_local_indices]
            final_indices_list.append(torch.from_numpy(selected_original_indices).to(device=device, dtype=torch.long))

    # --- 3. Concatenate results ---
    if not final_indices_list:
        return torch.tensor([], dtype=torch.long, device=device)

    return torch.cat(final_indices_list, dim=0)
