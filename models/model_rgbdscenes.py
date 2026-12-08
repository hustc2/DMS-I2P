import torch.nn as nn
import torch
import torch.nn.functional as F

from models.point_bone import PointBone
from models.img_bone import ImgBone
from models.atten_layer import CrossModalFusionModule
from models.utils import get_2d3d_node_correspondences, patchify, CoarseSuperPointMatchingMutualTopk

from vision3d.models.geotransformer import SuperPointMatchingMutualTopk, SuperPointProposalGenerator
from vision3d.ops import (
    back_project,
    batch_mutual_topk_select,
    create_meshgrid,
    index_select,
    pairwise_cosine_similarity,
    point_to_node_partition,
    render,
)

class I2PREG(nn.Module):
    def __init__(self, cfg, *, pretrained_backbone=True):
        super().__init__()
        self.cfg = cfg

        self.point_bone = PointBone(
            self.cfg.input_dim,
            self.cfg.output_dim,
            self.cfg.init_dim,
            self.cfg.kernel_size,
            self.cfg.base_voxel_size * self.cfg.kpconv_radius,
            self.cfg.base_voxel_size * self.cfg.kpconv_sigma,
        )

        self.img_bone = ImgBone(pretrained_backbone=pretrained_backbone)

        self.atten1 = CrossModalFusionModule(
            self.cfg.img_input_dim[0],
            self.cfg.pc_input_dim[0],
            self.cfg.img_output_dim[0],
            self.cfg.pc_output_dim[0],
            self.cfg.hidden_dim[0],
            self.cfg.num_heads[0],
            self.cfg.blocks,
            use_embedding=True,
        )

        self.atten2 = CrossModalFusionModule(
            self.cfg.img_input_dim[1],
            self.cfg.pc_input_dim[1],
            self.cfg.img_output_dim[1],
            self.cfg.pc_output_dim[1],
            self.cfg.hidden_dim[1],
            self.cfg.num_heads[1],
            self.cfg.blocks,
            use_embedding=True,
        )

        self.atten3 = CrossModalFusionModule(
            self.cfg.img_input_dim[2],
            self.cfg.pc_input_dim[2],
            self.cfg.img_output_dim[2],
            self.cfg.pc_output_dim[2],
            self.cfg.hidden_dim[2],
            self.cfg.num_heads[2],
            self.cfg.blocks,
            use_embedding=True,
        )

        self.coarse_matching1 = SuperPointMatchingMutualTopk(
            self.cfg.num_correspondences[0],
            k=self.cfg.coarse_matching_topk[0],
            threshold=self.cfg.similarity_threshold[0],
        )

        self.coarse_matching2 = CoarseSuperPointMatchingMutualTopk(
            self.cfg.num_correspondences[1],
            k=self.cfg.coarse_matching_topk[1],
            threshold=self.cfg.similarity_threshold[1],
        )

        self.coarse_matching3 = CoarseSuperPointMatchingMutualTopk(
            self.cfg.num_correspondences[2],
            k=self.cfg.coarse_matching_topk[2],
            threshold=self.cfg.similarity_threshold[2],
        )

    def forward(self, data, depth_pred, train=True):
        output = {}

        image = data["image"].detach()
        depth = data["depth"].detach()  # (B, H, W)
        intrinsics = data["intrinsics"].detach()  # (B, 3, 3)
        transform = data["transform"].detach()

        pc_feats = data["feats"].detach()
        pc_points_f = data["points"][0].detach()
        pc_points_c_1 = data["points"][3].detach()
        pc_points_c_2 = data["points"][2].detach()
        pc_points_c_3 = data["points"][1].detach()
        pc_pixels_f = render(pc_points_f, intrinsics, extrinsics=transform, rounding=False)

        output["pc_points_f"] = pc_points_f
        output["pc_points_c1"] = pc_points_c_1
        output["pc_points_c2"] = pc_points_c_2
        output["pc_points_c3"] = pc_points_c_3
        output["pc_pixels_f"] = pc_pixels_f

        image_feats_c_1, image_feats_c_2, image_feats_c_3,  image_feats_f = self.img_bone(image, depth_pred)
        h_c1, w_c1 = 15, 20
        image_feats_c_1 = image_feats_c_1.squeeze(0).view(-1, h_c1*w_c1).transpose(0, 1) # (15*20, C1)
        image_pixels_c1_norm = create_meshgrid(h_c1, w_c1, normalized=True, flatten=True) # (15*20, 2)
        h_c2, w_c2 = 30, 40
        image_feats_c_2 = image_feats_c_2.squeeze(0).view(-1, h_c2*w_c2).transpose(0, 1) # (30*40, C2)
        image_pixels_c2_norm = create_meshgrid(h_c2, w_c2, normalized=True, flatten=True) # (30*40, 2)
        h_c3, w_c3 = 60, 80
        image_feats_c_3 = image_feats_c_3.squeeze(0).view(-1, h_c3*w_c3).transpose(0, 1) # (60*80, C3)
        image_pixels_c3_norm = create_meshgrid(h_c3, w_c3, normalized=True, flatten=True) # (60*80, 2)
        h_f, w_f = 480, 640
        image_feats_f = image_feats_f.squeeze(0).view(-1, h_f*w_f).transpose(0, 1) # (480*640, C2)
        image_pixels_f_norm = create_meshgrid(h_f, w_f, normalized=True, flatten=True) # (480*640, 2)

        image_points_f, image_masks_f = back_project(depth, intrinsics, depth_limit=6.0, transposed=True, return_mask=True)
        image_points_f = image_points_f.squeeze(0)
        image_masks_f = image_masks_f.squeeze(0)
        image_points_f = image_points_f.view(-1, 3)
        image_masks_f = image_masks_f.view(-1)
        image_pixels_f = create_meshgrid(h_f, w_f, flatten=True).float()
        image_pixels_f = image_pixels_f.view(-1, 2)

        output["image_points_f"] = image_points_f
        output["image_pixels_f"] = image_pixels_f
        output["image_masks_f"] = image_masks_f

        pc_feats = self.point_bone(pc_feats, data)
        pc_feats_c_1 = pc_feats[3]  # (N1, 1024)
        pc_feats_c_2 = pc_feats[2]  # (N2, )
        pc_feats_c_3 = pc_feats[1]  # (N3, )
        pc_feats_f = pc_feats[0]  # (N2, 128)

        # coarse matching
        image_feats_c1, pc_feats_c1 = self.atten1(image_feats_c_1.unsqueeze(0), image_pixels_c1_norm.unsqueeze(0), pc_feats_c_1.unsqueeze(0), pc_points_c_1.unsqueeze(0))
        image_feats_c2, pc_feats_c2 = self.atten2(image_feats_c_2.unsqueeze(0), image_pixels_c2_norm.unsqueeze(0), pc_feats_c_2.unsqueeze(0), pc_points_c_2.unsqueeze(0))
        image_feats_c3, pc_feats_c3 = self.atten3(image_feats_c_3.unsqueeze(0), image_pixels_c3_norm.unsqueeze(0), pc_feats_c_3.unsqueeze(0), pc_points_c_3.unsqueeze(0))

        image_feats_c1 = image_feats_c1.squeeze(0)
        image_feats_c2 = image_feats_c2.squeeze(0)
        image_feats_c3 = image_feats_c3.squeeze(0)
        pc_feats_c1 = pc_feats_c1.squeeze(0)
        pc_feats_c2 = pc_feats_c2.squeeze(0)
        pc_feats_c3 = pc_feats_c3.squeeze(0)

        image_feats_c1 = F.normalize(image_feats_c1, p=2, dim=1)
        image_feats_c2 = F.normalize(image_feats_c2, p=2, dim=1)
        image_feats_c3 = F.normalize(image_feats_c3, p=2, dim=1)
        pc_feats_c1 = F.normalize(pc_feats_c1, p=2, dim=1)
        pc_feats_c2 = F.normalize(pc_feats_c2, p=2, dim=1)
        pc_feats_c3 = F.normalize(pc_feats_c3, p=2, dim=1)

        output["image_feats_c1"] = image_feats_c1
        output["image_feats_c2"] = image_feats_c2
        output["image_feats_c3"] = image_feats_c3
        output["pc_feats_c1"] = pc_feats_c1
        output["pc_feats_c2"] = pc_feats_c2
        output["pc_feats_c3"] = pc_feats_c3

        # fine matching
        image_feats_f = F.normalize(image_feats_f, p=2, dim=1)
        pc_feats_f = F.normalize(pc_feats_f, p=2, dim=1)

        output["image_feats_f"] = image_feats_f
        output["pc_feats_f"] = pc_feats_f

        # get gt for loss

        # 1.Generate 3d patches
        pc_points_c = []
        pc_points_c.append(pc_points_c_1)
        pc_points_c.append(pc_points_c_2)
        pc_points_c.append(pc_points_c_3)
        all_pc_node_masks = []
        all_pc_node_knn_indices = []
        all_pc_node_knn_masks = []
        all_pc_node_knn_points = []
        all_pc_node_knn_pixels = []
        for i in range(3):
            _, pc_node_sizes, pc_node_masks, pc_node_knn_indices, pc_node_knn_masks = point_to_node_partition(
                pc_points_f, pc_points_c[i], int(self.cfg.pc_num_points_in_patch/(4**(i))), gather_points=True, return_count=True)  
            pc_node_masks = torch.logical_and(pc_node_masks, torch.gt(pc_node_sizes, self.cfg.pc_min_node_size[i]))
            pc_padded_points_f = torch.cat([pc_points_f, torch.ones_like(pc_points_f[:1]) * 1e10], dim=0)
            pc_node_knn_points = index_select(pc_padded_points_f, pc_node_knn_indices, dim=0)
            pc_padded_pixels_f = torch.cat([pc_pixels_f, torch.ones_like(pc_pixels_f[:1]) * 1e10], dim=0)
            pc_node_knn_pixels = index_select(pc_padded_pixels_f, pc_node_knn_indices, dim=0)
            all_pc_node_masks.append(pc_node_masks)
            all_pc_node_knn_indices.append(pc_node_knn_indices)
            all_pc_node_knn_masks.append(pc_node_knn_masks)
            all_pc_node_knn_points.append(pc_node_knn_points)
            all_pc_node_knn_pixels.append(pc_node_knn_pixels)
        pc_node_masks = all_pc_node_masks
        pc_node_knn_indices = all_pc_node_knn_indices
        pc_node_knn_masks = all_pc_node_knn_masks
        pc_node_knn_points = all_pc_node_knn_points
        pc_node_knn_pixels = all_pc_node_knn_pixels

        # 2.Generate 2d patches
        all_image_node_knn_points = []
        all_image_node_knn_pixels = []
        all_image_node_knn_indices = []
        all_image_node_knn_masks = []
        all_image_node_masks = []
        all_image_node_levels = []
        all_image_num_nodes = []
        all_image_total_nodes = []
        total_image_num_nodes = 0

        all_gt_image_node_corr_indices = []
        all_gt_pc_node_corr_indices = []
        all_gt_image_node_corr_overlaps = []
        all_gt_pc_node_corr_overlaps = []
        h_c = h_c1
        w_c = w_c1
        for i in range(3): 
            (
                image_node_knn_points,
                image_node_knn_pixels,
                image_node_knn_indices,
                image_node_knn_masks,
                image_node_masks,
            ) = patchify(
                image_points_f, image_pixels_f, image_masks_f, h_f, w_f, h_c, w_c, stride=2
            )
            image_num_nodes = h_c * w_c
            image_node_levels = torch.full(size=(image_num_nodes,), fill_value=i, dtype=torch.long).cuda()
            all_image_node_knn_points.append(image_node_knn_points)
            all_image_node_knn_pixels.append(image_node_knn_pixels)
            all_image_node_knn_indices.append(image_node_knn_indices)
            all_image_node_knn_masks.append(image_node_knn_masks)
            all_image_node_masks.append(image_node_masks)
            all_image_node_levels.append(image_node_levels)
            all_image_total_nodes.append(total_image_num_nodes)

            # 3.Get 2d3d correspondences
            (
                gt_image_node_corr_indices,
                gt_pc_node_corr_indices,
                gt_image_node_corr_overlaps,
                gt_pc_node_corr_overlaps,
            ) = get_2d3d_node_correspondences(
                image_node_masks,
                image_node_knn_points,
                image_node_knn_pixels,
                image_node_knn_masks,
                pc_node_masks[i],
                pc_node_knn_points[i],
                pc_node_knn_pixels[i],
                pc_node_knn_masks[i],
                transform,
                self.cfg.matching_radius_2d,
                self.cfg.matching_radius_3d,
            )

            all_gt_image_node_corr_indices.append(gt_image_node_corr_indices)
            all_gt_pc_node_corr_indices.append(gt_pc_node_corr_indices)
            all_gt_image_node_corr_overlaps.append(gt_image_node_corr_overlaps)
            all_gt_pc_node_corr_overlaps.append(gt_pc_node_corr_overlaps)

            h_c = h_c*2
            w_c = w_c*2
            total_image_num_nodes += image_num_nodes

        image_node_levels = torch.cat(all_image_node_levels, dim=0)

        gt_node_corr_min_overlaps1 = torch.minimum(all_gt_image_node_corr_overlaps[0], all_gt_pc_node_corr_overlaps[0])
        gt_node_corr_max_overlaps1 = torch.maximum(all_gt_image_node_corr_overlaps[0], all_gt_pc_node_corr_overlaps[0])
        gt_node_corr_min_overlaps2 = torch.minimum(all_gt_image_node_corr_overlaps[1], all_gt_pc_node_corr_overlaps[1])
        gt_node_corr_max_overlaps2 = torch.maximum(all_gt_image_node_corr_overlaps[1], all_gt_pc_node_corr_overlaps[1])
        gt_node_corr_min_overlaps3 = torch.minimum(all_gt_image_node_corr_overlaps[2], all_gt_pc_node_corr_overlaps[2])
        gt_node_corr_max_overlaps3 = torch.maximum(all_gt_image_node_corr_overlaps[2], all_gt_pc_node_corr_overlaps[2])

        output["gt_image_node_corr_indices"] = all_gt_image_node_corr_indices
        output["gt_pc_node_corr_indices"] = all_gt_pc_node_corr_indices
        output["gt_image_node_corr_overlaps"] = all_gt_image_node_corr_overlaps
        output["gt_pc_node_corr_overlaps"] = all_gt_pc_node_corr_overlaps

        output["gt_node_corr_min_overlaps1"] = gt_node_corr_min_overlaps1
        output["gt_node_corr_max_overlaps1"] = gt_node_corr_max_overlaps1
        output["gt_node_corr_min_overlaps2"] = gt_node_corr_min_overlaps2
        output["gt_node_corr_max_overlaps2"] = gt_node_corr_max_overlaps2
        output["gt_node_corr_min_overlaps3"] = gt_node_corr_min_overlaps3
        output["gt_node_corr_max_overlaps3"] = gt_node_corr_max_overlaps3

        if not train:
            image_node_corr_indices1, pc_node_corr_indices1, _ = self.coarse_matching1(image_feats_c1, pc_feats_c1, all_image_node_masks[0], pc_node_masks[0])
            image_node_corr_indices2, pc_node_corr_indices2, _ = self.coarse_matching2(
                image_feats_c2,
                pc_feats_c2,
                (30, 40),
                pc_points_c_1,
                data["upsampling"][2],
                all_image_node_masks[1],
                pc_node_masks[1],
                image_node_corr_indices1,
                pc_node_corr_indices1,
            )
            image_node_corr_indices3, pc_node_corr_indices3, _ = self.coarse_matching3(
                image_feats_c3,
                pc_feats_c3,
                (60, 80),
                pc_points_c_2,
                data["upsampling"][1],
                all_image_node_masks[2],
                pc_node_masks[2],
                image_node_corr_indices2,
                pc_node_corr_indices2,
            )

            pc_padded_feats_f = torch.cat([pc_feats_f, torch.zeros_like(pc_feats_f[:1])], dim=0)  # ??

            image_node_knn_indices = all_image_node_knn_indices[2]

            image_node_corr_knn_indices = index_select(image_node_knn_indices, image_node_corr_indices3, dim=0)
            image_node_corr_knn_masks = torch.ones_like(image_node_corr_knn_indices, dtype=torch.bool)
            image_node_corr_knn_feats = index_select(image_feats_f, image_node_corr_knn_indices, dim=0)

            pc_node_corr_knn_indices = pc_node_knn_indices[2][pc_node_corr_indices3]
            pc_node_corr_knn_masks = pc_node_knn_masks[2][pc_node_corr_indices3]
            pc_node_corr_knn_feats = index_select(pc_padded_feats_f, pc_node_corr_knn_indices, dim=0)

            similarity_mat = pairwise_cosine_similarity(image_node_corr_knn_feats, pc_node_corr_knn_feats, normalized=True)

            batch_indices, row_indices, col_indices, _ = batch_mutual_topk_select(
                similarity_mat,
                k=2,
                row_masks=image_node_corr_knn_masks,
                col_masks=pc_node_corr_knn_masks,
                threshold=0.75,
                largest=True,
                mutual=True,
                )

            image_corr_indices = image_node_corr_knn_indices[batch_indices, row_indices]
            pc_corr_indices = pc_node_corr_knn_indices[batch_indices, col_indices]

            image_corr_points = image_points_f[image_corr_indices]
            image_corr_pixels = image_pixels_f[image_corr_indices]
            pc_corr_points = pc_points_f[pc_corr_indices]
            pc_corr_pixels = pc_pixels_f[pc_corr_indices]
            image_corr_feats = image_feats_f[image_corr_indices]
            pc_corr_feats = pc_feats_f[pc_corr_indices]
            corr_scores = (image_corr_feats * pc_corr_feats).sum(1)


            output["image_corr_points"] = image_corr_points
            output["image_corr_pixels"] = image_corr_pixels
            output["pc_corr_points"] = pc_corr_points
            output["pc_corr_pixels"] = pc_corr_pixels
            output["image_corr_indices"] = image_corr_indices
            output["pc_corr_indices"] = pc_corr_indices
            output["corr_scores"] = corr_scores
            
            output["image_node_corr_indices1"] = image_node_corr_indices1
            output["pc_node_corr_indices1"] = pc_node_corr_indices1
            output["image_node_corr_indices2"] = image_node_corr_indices2
            output["pc_node_corr_indices2"] = pc_node_corr_indices2
            output["image_node_corr_indices3"] = image_node_corr_indices3
            output["pc_node_corr_indices3"] = pc_node_corr_indices3

        return output
