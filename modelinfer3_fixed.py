import torch
import torch.nn.functional as F
from torch import nn
import matplotlib.pyplot as plt
import math
import copy
from functools import partial
from torchmetrics.classification import BinaryJaccardIndex, F1Score, BinaryPrecisionRecallCurve
import lightning.pytorch as pl
from sam.segment_anything.modeling.image_encoder import ImageEncoderViT
from sam.segment_anything.modeling.mask_decoder import MaskDecoder
from sam.segment_anything.modeling.prompt_encoder import PromptEncoder
from sam.segment_anything.modeling.transformer import TwoWayTransformer
from sam.segment_anything.modeling.common import LayerNorm2d
import numpy as np
import wandb
import pprint
import torchvision
# import vitdet
from typing import Tuple, Optional

class LearnedRefinerStage2(nn.Module):
    """
    学习型精炼器 (仅执行第二阶段：学习偏移预测)。

    假定输入的 'initial_points' 已经是通过某种搜索或 NMS 方法得到的结果。
    此模块根据这些输入点及其特征预测一个额外的修正偏移量。

    返回最终精炼后的特征、最终精炼后的点坐标，以及输入点 的特征。
    """
    def __init__(self, config, feature_dim: int = 256, hidden_dim: int = 128):
        """
        初始化模块。

        Args:
            config: 配置对象，需要 PATCH_SIZE。
            feature_dim (int): 输入 feature_maps 的特征维度 (D)。
            hidden_dim (int): 偏移预测器 MLP 的隐藏层维度。
        """
        super().__init__()
        self.config = config
        self.feature_dim = feature_dim
        # MLP 输入维度 = 图像特征维度(D) + 掩码双通道特征维度(2)
        mlp_input_dim = feature_dim + 2
        self.offset_predictor = nn.Sequential(
            nn.Linear(mlp_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2)
        )
        nn.init.zeros_(self.offset_predictor[-1].weight)
        nn.init.zeros_(self.offset_predictor[-1].bias)

    def _normalize_coords(self, points: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """将像素坐标 [0, W-1] 和 [0, H-1] 归一化到 [-1, 1] 范围。"""
        points_float = points.float()
        x_norm = (points_float[..., 0] / (W - 1)) * 2.0 - 1.0 if W > 1 else torch.zeros_like(points_float[..., 0])
        y_norm = (points_float[..., 1] / (H - 1)) * 2.0 - 1.0 if H > 1 else torch.zeros_like(points_float[..., 1])
        return torch.stack([x_norm, y_norm], dim=-1)

    def forward(self,
                feature_maps: torch.Tensor,
                initial_points: torch.Tensor, # 输入: NMS/搜索阶段的结果 (像素坐标)
                mask_scores: torch.Tensor   # 输入: 双通道掩码 [B, 2, Hm, Wm]
               ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播，仅执行学习型精炼。

        Args:
            feature_maps (Tensor): 输入特征图 [B, D, H, W]。
            initial_points (Tensor): 输入点 (像素坐标) [B, N, 2]。应为 NMS/搜索结果。
                                      (0,0) 视为无效/填充点。
            mask_scores (Tensor): 双通道预测概率图 [B, 2, Hm, Wm] (C0: keypoint, C1: road)。

        Returns:
            Tuple[Tensor, Tensor, Tensor]:
                - refined_features (Tensor): 最终精炼后点的特征 [B, N, D]。
                - refined_points (Tensor): 最终精炼后的点坐标 (像素坐标) [B, N, 2]。
                - input_point_features (Tensor): 输入点 (NMS/搜索结果) 的特征 [B, N, D]。
        """
        # --- 0. 准备工作 ---
        B, D, H, W = feature_maps.shape
        _, C, Hm, Wm = mask_scores.shape
        B_p, N_points, _ = initial_points.shape
        assert C == 2, "Expected mask_scores with 2 channels"
        assert B_p == B, "Batch size mismatch"
        assert D == self.feature_dim, "Feature dimension mismatch"
        device = feature_maps.device
        initial_points = initial_points.to(device) # initial_points 是 NMS/搜索结果

        # --- Stage 2: 加入的学习精炼逻辑 ---
        # --- 2a. 提取搜索后点的特征 (用于 MLP 输入) ---
        norm_searched_points_img = (initial_points / self.config.PATCH_SIZE) * 2.0 - 1.0
        grid_searched_img = norm_searched_points_img.unsqueeze(2)
        features_at_searched_points_sampled = F.grid_sample(feature_maps, grid_searched_img, mode='bilinear', align_corners=False)
        features_at_searched_points = features_at_searched_points_sampled.squeeze(-1).permute(0, 2, 1)
    

        norm_searched_points_mask = (initial_points / self.config.PATCH_SIZE) * 2.0 - 1.0
        grid_searched_mask = norm_searched_points_mask.unsqueeze(2)
        mask_features_sampled = F.grid_sample(mask_scores.float(), grid_searched_mask, mode='bilinear', align_corners=False)
        mask_context_features = mask_features_sampled.squeeze(-1).permute(0, 2, 1)
   

        # --- 2b. 预测第二阶段偏移量 ---
        combined_features = torch.cat([features_at_searched_points, mask_context_features], dim=-1)
        predicted_offsets_stage2 = self.offset_predictor(combined_features)


        # --- 2c. 计算最终精炼坐标 ---
        refined_points = initial_points.float() + predicted_offsets_stage2
        # Clamp refined_points
        max_coord_x, max_coord_y = Wm - 1, Hm - 1
        refined_points_x = torch.clamp(refined_points[..., 0], 0, max_coord_x)
        refined_points_y = torch.clamp(refined_points[..., 1], 0, max_coord_y)
        refined_points = torch.stack([refined_points_x, refined_points_y], dim=-1)
    
        # --- End of Stage 2 ---


        # --- Final Feature Sampling ---
        # Sample features at the *refined* points
        norm_refined_points_img = (refined_points / self.config.PATCH_SIZE) * 2.0 - 1.0
        grid_refined_img = norm_refined_points_img.unsqueeze(2)
        refined_features_sampled = F.grid_sample(feature_maps, grid_refined_img, mode='bilinear', align_corners=False, padding_mode='border')
        refined_features = refined_features_sampled.squeeze(-1).permute(0, 2, 1) # [B, N_points, D]

        return refined_features, refined_points, features_at_searched_points

class BilinearSampler(nn.Module):
    def __init__(self, config):
        super(BilinearSampler, self).__init__()
        self.config = config

    def forward(self, feature_maps, sample_points):
        """
        Args:
            feature_maps (Tensor): The input feature tensor of shape [B, D, H, W].
            sample_points (Tensor): The 2D sample points of shape [B, N_points, 2],
                                    each point in the range [-1, 1], format (x, y).
        Returns:
            Tensor: Sampled feature vectors of shape [B, N_points, D].
        """
        B, D, H, W = feature_maps.shape
        _, N_points, _ = sample_points.shape

        # normalize cooridinates to (-1, 1) for grid_sample
        sample_points = (sample_points / self.config.PATCH_SIZE) * 2.0 - 1.0
        
        # sample_points from [B, N_points, 2] to [B, N_points, 1, 2] for grid_sample
        sample_points = sample_points.unsqueeze(2)
        # Use grid_sample for bilinear sampling. Align_corners set to False to use -1 to 1 grid space.
        # [B, D, N_points, 1]
        sampled_features = F.grid_sample(feature_maps, sample_points, mode='bilinear', align_corners=False)
        
        # sampled_features is [B, N_points, D]
        sampled_features = sampled_features.squeeze(dim=-1).permute(0, 2, 1)
        return sampled_features
     
def extract_point(x1,y1,x2,y2,image,num_points):
    H, W = image.shape[-2:] 
    x_values = torch.linspace(0, 1, steps=num_points).unsqueeze(0).unsqueeze(0).to(image.device)
    y_values = torch.linspace(0, 1, steps=num_points).unsqueeze(0).unsqueeze(0).to(image.device)#uniform sampling
    
    x_interp = x1.unsqueeze(-1) + (x2 - x1).unsqueeze(-1) * x_values
    y_interp = y1.unsqueeze(-1) + (y2 - y1).unsqueeze(-1) * y_values
    
    x_interp = torch.clamp(x_interp.long(), min=0, max=W-1)
    y_interp = torch.clamp(y_interp.long(), min=0, max=H-1)
    
    x_plus_1 = torch.clamp(x_interp + 1, max=W-1)
    y_plus_1 = torch.clamp(y_interp + 1, max=H-1)
   
    x_final = torch.cat([x_interp,x_interp,x_plus_1], dim=-1)
    y_final = torch.cat([y_interp,y_plus_1,y_interp], dim=-1)

    return(x_final,y_final)# sample points

def extendline(points1, points2, image):
    """Using linear interpolation to get pixels between two points in batch."""
    B, N, _ = points1.shape  # B: batch size, N: number of point pairs
    H, W = image.shape[-2:]
    height, width = H,W
    extend_length=8 #extend length

    batch_A = points1
    batch_B = points2
    # direction vector
    directions = batch_B - batch_A  # (N, 2)

    directions = directions.float() 
    lengths = torch.norm(directions, dim=2, keepdim=True)  # (N, 1)
    lengths = lengths.masked_fill(lengths == 0, 1e-8)
    directions_norm = directions / lengths  # (N, 2)

    extended_A = batch_A - directions_norm * extend_length  # (N, 2)
    extended_B = batch_B + directions_norm * extend_length  # (N, 2)
    # Round the coordinates to integers
    extended_A = torch.round(extended_A).long()
    extended_B = torch.round(extended_B).long()
    
    extended_A[:, 0] = extended_A[:, 0].clamp(0, width - 1)
    extended_A[:, 1] = extended_A[:, 1].clamp(0, height - 1)
    extended_B[:, 0] = extended_B[:, 0].clamp(0, width - 1)
    extended_B[:, 1] = extended_B[:, 1].clamp(0, height - 1)

    extend_x1,extend_y1 = extended_A[...,0],extended_A[...,1]
    extend_x2,extend_y2 = extended_B[...,0],extended_B[...,1]

    x1, y1 = points1[..., 0], points1[..., 1]
    x2, y2 = points2[..., 0], points2[..., 1]

    x_final_1,y_final_1  = extract_point(extend_x1,extend_y1,x1,y1,image,num_points =15 )#sample extend point one side
    x_final,y_final  = extract_point(x1,y1,x2,y2,image,num_points =20 ) #sample between point
    x_final_2,y_final_2  = extract_point(extend_x2,extend_y2,x2,y2,image,num_points=15 )#sample extend point other side

    features1 = image[np.arange(B)[:, None, None], x_final_1,  y_final_1]
    features = image[np.arange(B)[:, None, None], x_final,  y_final]
    features2 = image[np.arange(B)[:, None, None], x_final_2,  y_final_2]#extract mask feature
    features = torch.concat([features1,features,features2], dim=2)

    return features
def extract_raw_line_region_features(points1, points2, image,
                                     num_line_points=10,
                                     num_perp_points=3,
                                     perp_offset_range=1.0):

    B, N, _ = points1.shape
    # --- 0. 准备工作 ---
    if image.dim() == 4 and image.shape[1] == 1:
        image = image.squeeze(1) # 保留 (B, H, W)
    elif image.dim() != 3:
        raise ValueError("图像张量形状应为 (B, H, W) 或 (B, 1, H, W)")

    H, W = image.shape[-2:]
    device = image.device

    x1, y1 = points1[..., 0].float(), points1[..., 1].float()
    x2, y2 = points2[..., 0].float(), points2[..., 1].float()
    batch_idx = torch.arange(B, device=device).view(B, 1, 1) # (B, 1, 1) 用于广播

    # --- 1. 提取 R-P 线段上的原始特征 ---
    # (严格对应描述 a. 图像位置映射: 线段 R-P 上的点)
    features_line = torch.empty(B, N, 0, device=device) # 初始化为空
    if num_line_points > 0:
        t_values = torch.linspace(0, 1, steps=num_line_points, device=device).view(1, 1, -1)
        x_interp = x1.unsqueeze(-1) + (x2 - x1).unsqueeze(-1) * t_values
        y_interp = y1.unsqueeze(-1) + (y2 - y1).unsqueeze(-1) * t_values
        x_interp_long = torch.clamp(x_interp.round().long(), min=0, max=W - 1)
        y_interp_long = torch.clamp(y_interp.round().long(), min=0, max=H - 1)
        features_line = image[batch_idx, y_interp_long, x_interp_long] # (B, N, num_line_points)

    # --- 2. 提取 R-P 细长矩形区域的原始特征 ---
    # (严格对应描述 a. 图像位置映射: 线段 R-P 区域)
    features_region = torch.empty(B, N, 0, device=device) # 初始化为空
    if num_line_points > 0 and num_perp_points > 0:
        # 复用线段插值坐标 x_interp, y_interp (浮点数)
        interp_points = torch.stack([x_interp, y_interp], dim=-1) # (B, N, n_line, 2)

        # 计算垂直向量
        directions = points2.float() - points1.float()
        lengths = torch.norm(directions, dim=2, keepdim=True).clamp(min=1e-8)
        directions_norm = directions / lengths
        perp = torch.stack([-directions_norm[..., 1], directions_norm[..., 0]], dim=-1) # (B, N, 2)

        # 计算垂直偏移
        perp_offsets = torch.linspace(-perp_offset_range, perp_offset_range,
                                      steps=num_perp_points, device=device) # (n_perp,)

        # 计算区域采样点坐标
        interp_points_exp = interp_points.unsqueeze(3) # (B, N, n_line, 1, 2)
        perp_exp = perp.unsqueeze(2).unsqueeze(3)     # (B, N, 1, 1, 2)
        offsets_exp = perp_offsets.view(1, 1, 1, -1, 1) # (1, 1, 1, n_perp, 1)
        region_coords = interp_points_exp + perp_exp * offsets_exp # (B, N, n_line, n_perp, 2)

        # 转换并钳位坐标
        region_coords = region_coords.view(B, N, -1, 2) # (B, N, n_line * n_perp, 2)
        region_coords_long = torch.clamp(region_coords.round().long(), min=0, max=max(H, W) - 1)
        x_region = torch.clamp(region_coords_long[..., 0], max=W - 1) # (B, N, n_line * n_perp)
        y_region = torch.clamp(region_coords_long[..., 1], max=H - 1) # (B, N, n_line * n_perp)

        # 提取特征
        features_region = image[batch_idx, y_region, x_region] # (B, N, n_line * n_perp)

    # --- 3. 拼接原始特征 ---
    # 拼接 features_line 和 features_region
    combined_features = torch.cat([features_line, features_region], dim=2)
    # 最终形状 (B, N, num_line_points + num_line_points * num_perp_points)

    return combined_features


def extendline_side(points1, points2, image):
    """Using linear interpolation to get pixels between two points in batch."""
    B, N, _ = points1.shape  # B: batch size, N: number of point pairs
    H, W = image.shape[-2:]
    # print(image.shape)
    # print(points1.shape)
    height, width = H, W
    extend_length = 8  # extend length
    batch_A = points1
    batch_B = points2
    # direction vector
    directions = batch_B - batch_A  # (N, 2)
    
    directions = directions.float() 
    lengths = torch.norm(directions, dim=2, keepdim=True)  # (N, 1)
    lengths = lengths.masked_fill(lengths == 0, 1e-8)
    directions_norm = directions / lengths  # (N, 2)

    extended_A = batch_A - directions_norm * extend_length  # (N, 2)
    extended_B = batch_B + directions_norm * extend_length  # (N, 2)
    # Round the coordinates to integers
    extended_A = torch.round(extended_A).long()
    extended_B = torch.round(extended_B).long()

    extended_A[:, 0] = extended_A[:, 0].clamp(0, width - 1)
    extended_A[:, 1] = extended_A[:, 1].clamp(0, height - 1)
    extended_B[:, 0] = extended_B[:, 0].clamp(0, width - 1)
    extended_B[:, 1] = extended_B[:, 1].clamp(0, height - 1)

    extend_x1, extend_y1 = extended_A[..., 0], extended_A[..., 1]
    extend_x2, extend_y2 = extended_B[..., 0], extended_B[..., 1]

    x1, y1 = points1[..., 0], points1[..., 1]
    x2, y2 = points2[..., 0], points2[..., 1]

    x_final_1, y_final_1 = extract_point(extend_x1, extend_y1, x1, y1, image,
                                         num_points=15)  # sample extend point one side
    # x_final, y_final = extract_point(x1, y1, x2, y2, image, num_points=20)  # sample between point
    x_final_2, y_final_2 = extract_point(extend_x2, extend_y2, x2, y2, image,
                                         num_points=15)  # sample extend point other side

    features1 = image[np.arange(B)[:, None, None], x_final_1, y_final_1]
    # features = image[np.arange(B)[:, None, None], x_final, y_final]
    features2 = image[np.arange(B)[:, None, None], x_final_2, y_final_2]  # extract mask feature
    # features = torch.concat([features1, features, features2], dim=2)
    features = torch.concat([features1, features2], dim=2)
    return features

class TopoNet(nn.Module):
    def __init__(self, config, feature_dim):
        super(TopoNet, self).__init__()
        self.config = config

        self.hidden_dim = 128
        self.heads = 4
        self.num_attn_layers = 3
        self.feature_proj = nn.Linear(feature_dim, self.hidden_dim)

        # IMPORTANT:
        # This dimension must match the checkpoint.
        # Your loaded checkpoint expects 513 dims:
        #   src_features 128 + tgt_features 128
        # + side_line_features 90
        # + region_features 165 (=15 + 15*10)
        # + offset 2
        # = 513
        self.pair_proj = nn.Linear(
            2 * self.hidden_dim + 90 + 15 + 150 + 2,
            self.hidden_dim,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.heads,
            dim_feedforward=self.hidden_dim,
            dropout=0.1,
            activation='relu',
            batch_first=True,
        )

        if self.config.TOPONET_VERSION != 'no_transformer':
            self.transformer_encoder = nn.TransformerEncoder(
                encoder_layer,
                num_layers=self.num_attn_layers,
                enable_nested_tensor=False,
            )
        self.output_proj = nn.Linear(self.hidden_dim, 1)

    def forward(self, points, point_features, points1, point_features1, pairs, pairs_valid, mask_scores):
        """Predict local topology.

        Args:
            points: refined target points, [B, N_points, 2]
            point_features: refined target point features, [B, N_points, D]
            points1: original/source graph points, [B, N_points, 2]
            point_features1: original/source point features, [B, N_points, D]
            pairs: candidate pairs, [B, N_samples, N_pairs, 2]
            pairs_valid: valid mask, [B, N_samples, N_pairs]
            mask_scores: mask probability maps in CHW format, [B, 2, H, W]

        This implementation matches the 513-dim checkpoint path used in
        model3_extend.py:
            source = original graph point / original point feature
            target = refined point / refined point feature
            pair_features = [src_feat, tgt_feat, side_line, region, offset]
        """
        B, _, H, W = mask_scores.shape
        batch_size, n_samples, n_pairs, _ = pairs.shape
        device = pairs.device

        point_features = F.relu(self.feature_proj(point_features))
        point_features1 = F.relu(self.feature_proj(point_features1))

        pairs_flat = pairs.view(batch_size, -1, 2).long()
        flat_n = n_samples * n_pairs
        batch_indices = torch.arange(batch_size, device=device).view(-1, 1).expand(-1, flat_n)

        src_idx = pairs_flat[:, :, 0]
        tgt_idx = pairs_flat[:, :, 1]

        # Match training-time convention:
        # source uses original graph points/features, target uses refined points/features.
        src_features = point_features1[batch_indices, src_idx]
        tgt_features = point_features[batch_indices, tgt_idx]
        src_points = points1[batch_indices, src_idx]
        tgt_points = points[batch_indices, tgt_idx]

        mask_road_dim = mask_scores[:, 1, :, :]

        # 90-d side extension feature.
        line_features = extendline_side(src_points, tgt_points, mask_road_dim)

        # 165-d thin rectangular region feature: 15 line samples + 15*10 region samples.
        region_features = extract_raw_line_region_features(
            src_points,
            tgt_points,
            mask_road_dim,
            num_line_points=15,
            num_perp_points=10,
            perp_offset_range=2,
        )

        offset_x = tgt_points - src_points

        if self.config.TOPONET_VERSION == 'no_tgt_features':
            pair_features = torch.cat(
                [src_features, torch.zeros_like(tgt_features), line_features, region_features, offset_x],
                dim=2,
            )
        elif self.config.TOPONET_VERSION == 'no_offset':
            pair_features = torch.cat(
                [src_features, tgt_features, line_features, region_features, torch.zeros_like(offset_x)],
                dim=2,
            )
        else:
            pair_features = torch.cat(
                [src_features, tgt_features, line_features, region_features, offset_x],
                dim=2,
            )

        if pair_features.shape[-1] != self.pair_proj.in_features:
            raise RuntimeError(
                f"TopoNet feature dim mismatch: pair_features dim={pair_features.shape[-1]}, "
                f"pair_proj expects={self.pair_proj.in_features}. "
                "For your current checkpoint this should be 513."
            )

        pair_features = F.relu(self.pair_proj(pair_features))
        pair_features = pair_features.view(batch_size * n_samples, n_pairs, -1)

        pairs_valid = pairs_valid.view(batch_size * n_samples, n_pairs)
        all_invalid_pair_mask = torch.eq(torch.sum(pairs_valid, dim=-1), 0).unsqueeze(-1)
        pairs_valid = torch.logical_or(pairs_valid, all_invalid_pair_mask)
        padding_mask = ~pairs_valid

        if self.config.TOPONET_VERSION != 'no_transformer':
            pair_features = self.transformer_encoder(pair_features, src_key_padding_mask=padding_mask)

        _, n_pairs_after, _ = pair_features.shape
        pair_features = pair_features.view(batch_size, n_samples, n_pairs_after, -1)

        logits = self.output_proj(pair_features)
        scores = torch.sigmoid(logits)
        return logits, scores

class _LoRA_qkv(nn.Module):
    """In Sam it is implemented as
    self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
    B, N, C = x.shape
    qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    """

    def __init__(
            self,
            qkv: nn.Module,
            linear_a_q: nn.Module,
            linear_b_q: nn.Module,
            linear_a_v: nn.Module,
            linear_b_v: nn.Module,
    ):
        super().__init__()
        # self.qkv = qkv
        self.weight = qkv.weight
        self.bias = qkv.bias
        self.linear_a_q = linear_a_q
        self.linear_b_q = linear_b_q
        self.linear_a_v = linear_a_v
        self.linear_b_v = linear_b_v
        self.dim = qkv.in_features
        self.w_identity = torch.eye(qkv.in_features)

    def forward(self, x):
        # qkv = self.qkv(x)  # B,N,N,3*org_C
        qkv = F.linear(x, self.weight, self.bias)
        new_q = self.linear_b_q(self.linear_a_q(x))
        new_v = self.linear_b_v(self.linear_a_v(x))
        qkv[:, :, :, : self.dim] += new_q
        qkv[:, :, :, -self.dim:] += new_v
        return qkv

class SAMRoadplus(pl.LightningModule):
    """This is the RelationFormer module that performs object detection"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        assert config.SAM_VERSION in {'vit_b', 'vit_l', 'vit_h'}
        if config.SAM_VERSION == 'vit_b':
            ### SAM config (B)
            encoder_embed_dim=768
            encoder_depth=12
            encoder_num_heads=12
            encoder_global_attn_indexes=[2, 5, 8, 11]
            ###
        elif config.SAM_VERSION == 'vit_l':
            ### SAM config (L)
            encoder_embed_dim=1024
            encoder_depth=24
            encoder_num_heads=16
            encoder_global_attn_indexes=[5, 11, 17, 23]
            ###
        elif config.SAM_VERSION == 'vit_h':
            ### SAM config (H)
            encoder_embed_dim=1280
            encoder_depth=32
            encoder_num_heads=16
            encoder_global_attn_indexes=[7, 15, 23, 31]
            ###
            
        prompt_embed_dim = 256
        # SAM default is 1024
        image_size = config.PATCH_SIZE
        self.image_size = image_size
        vit_patch_size = 16
        image_embedding_size = image_size // vit_patch_size

        encoder_output_dim = prompt_embed_dim

        self.register_buffer("pixel_mean", torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1), False)

        if self.config.NO_SAM:
            ### im1k + mae pre-trained vitb
            self.image_encoder = vitdet.VITBEncoder(image_size=image_size, output_feature_dim=prompt_embed_dim)
            self.matched_param_names = self.image_encoder.matched_param_names
        else:
            ### SAM vitb
            self.image_encoder = ImageEncoderViT(
                depth=encoder_depth,
                embed_dim=encoder_embed_dim,
                img_size=image_size,
                mlp_ratio=4,
                norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
                num_heads=encoder_num_heads,
                patch_size=vit_patch_size,
                qkv_bias=True,
                use_rel_pos=True,
                global_attn_indexes=encoder_global_attn_indexes,
                window_size=14,
                out_chans=prompt_embed_dim
            )
        if self.config.USE_SAM_DECODER:
            # SAM DECODER
            # Not used, just produce null embeddings
            self.prompt_encoder=PromptEncoder(
                embed_dim=prompt_embed_dim,
                image_embedding_size=(image_embedding_size, image_embedding_size),
                input_image_size=(image_size, image_size),
                mask_in_chans=16,
            )
            for param in self.prompt_encoder.parameters():
                param.requires_grad = False
            self.mask_decoder=MaskDecoder(
                num_multimask_outputs=2, # keypoint, road
                transformer=TwoWayTransformer(
                    depth=2,
                    embedding_dim=prompt_embed_dim,
                    mlp_dim=2048,
                    num_heads=8,
                ),
                transformer_dim=prompt_embed_dim,
                iou_head_depth=2,
                iou_head_hidden_dim=256,
            )
        else:
            #### Naive decoder
            activation = nn.GELU
            self.map_decoder = nn.Sequential(
                nn.ConvTranspose2d(encoder_output_dim, 128, kernel_size=2, stride=2),
                LayerNorm2d(128),
                activation(),
                nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
                activation(),
                nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
                activation(),
                nn.ConvTranspose2d(32, 2, kernel_size=2, stride=2),
            )
        #### TOPONet
        # self.bilinear_sampler = BilinearSampler(config)
        self.topo_net = TopoNet(config, 256)

        # 添加新的 Stage 2 精炼器
        self.bilinear_sampler = LearnedRefinerStage2(config, feature_dim=encoder_output_dim, hidden_dim=128) # hidden_dim 可调



        #### LORA
        if config.ENCODER_LORA:
            r = self.config.LORA_RANK
            lora_layer_selection = None
            assert r > 0
            if lora_layer_selection:
                self.lora_layer_selection = lora_layer_selection
            else:
                self.lora_layer_selection = list(
                    range(len(self.image_encoder.blocks)))  # Only apply lora to the image encoder by default
            # create for storage, then we can init them or load weights
            self.w_As = []  # These are linear layers
            self.w_Bs = []

            # lets freeze first
            for param in self.image_encoder.parameters():
                param.requires_grad = False

            # Here, we do the surgery
            for t_layer_i, blk in enumerate(self.image_encoder.blocks):
                # If we only want few lora layer instead of all
                if t_layer_i not in self.lora_layer_selection:
                    continue
                w_qkv_linear = blk.attn.qkv
                dim = w_qkv_linear.in_features
                w_a_linear_q = nn.Linear(dim, r, bias=False)
                w_b_linear_q = nn.Linear(r, dim, bias=False)
                w_a_linear_v = nn.Linear(dim, r, bias=False)
                w_b_linear_v = nn.Linear(r, dim, bias=False)
                self.w_As.append(w_a_linear_q)
                self.w_Bs.append(w_b_linear_q)
                self.w_As.append(w_a_linear_v)
                self.w_Bs.append(w_b_linear_v)
                blk.attn.qkv = _LoRA_qkv(
                    w_qkv_linear,
                    w_a_linear_q,
                    w_b_linear_q,
                    w_a_linear_v,
                    w_b_linear_v,
                )
            # Init LoRA params
            for w_A in self.w_As:
                nn.init.kaiming_uniform_(w_A.weight, a=math.sqrt(5))
            for w_B in self.w_Bs:
                nn.init.zeros_(w_B.weight)
        #### Losses
        if self.config.FOCAL_LOSS:
            self.mask_criterion = partial(torchvision.ops.sigmoid_focal_loss, reduction='mean')
        else:
            self.mask_criterion = torch.nn.BCEWithLogitsLoss()
        self.topo_criterion = torch.nn.BCEWithLogitsLoss(reduction='none')

        #### Metrics
        self.keypoint_iou = BinaryJaccardIndex(threshold=0.5)
        self.road_iou = BinaryJaccardIndex(threshold=0.5)
        self.topo_f1 = F1Score(task='binary', threshold=0.5, ignore_index=-1)
        # testing only, not used in training
        self.keypoint_pr_curve = BinaryPrecisionRecallCurve(ignore_index=-1)
        self.road_pr_curve = BinaryPrecisionRecallCurve(ignore_index=-1)
        self.topo_pr_curve = BinaryPrecisionRecallCurve(ignore_index=-1)

        if self.config.NO_SAM:
            return
        with open(config.SAM_CKPT_PATH, "rb") as f:
            ckpt_state_dict = torch.load(f)

            ## Resize pos embeddings, if needed
            if image_size != 1024:
                new_state_dict = self.resize_sam_pos_embed(ckpt_state_dict, image_size, vit_patch_size, encoder_global_attn_indexes)
                ckpt_state_dict = new_state_dict
            
            matched_names = []
            mismatch_names = []
            state_dict_to_load = {}
            for k, v in self.named_parameters():
                if k in ckpt_state_dict and v.shape == ckpt_state_dict[k].shape:
                    matched_names.append(k)
                    state_dict_to_load[k] = ckpt_state_dict[k]
                else:
                    mismatch_names.append(k)
            print("###### Matched params ######")
            pprint.pprint(matched_names)
            print("###### Mismatched params ######")
            pprint.pprint(mismatch_names)

            self.matched_param_names = set(matched_names)
            self.load_state_dict(state_dict_to_load, strict=False)

    def resize_sam_pos_embed(self, state_dict, image_size, vit_patch_size, encoder_global_attn_indexes):
        new_state_dict = {k : v for k, v in state_dict.items()}
        pos_embed = new_state_dict['image_encoder.pos_embed']
        token_size = int(image_size // vit_patch_size)
        if pos_embed.shape[1] != token_size:
            # Copied from SAMed
            # resize pos embedding, which may sacrifice the performance, but I have no better idea
            pos_embed = pos_embed.permute(0, 3, 1, 2)  # [b, c, h, w]
            pos_embed = F.interpolate(pos_embed, (token_size, token_size), mode='bilinear', align_corners=False)
            pos_embed = pos_embed.permute(0, 2, 3, 1)  # [b, h, w, c]
            new_state_dict['image_encoder.pos_embed'] = pos_embed
            rel_pos_keys = [k for k in state_dict.keys() if 'rel_pos' in k]
            global_rel_pos_keys = [k for k in rel_pos_keys if any([str(i) in k for i in encoder_global_attn_indexes])]
            for k in global_rel_pos_keys:
                rel_pos_params = new_state_dict[k]
                h, w = rel_pos_params.shape
                rel_pos_params = rel_pos_params.unsqueeze(0).unsqueeze(0)
                rel_pos_params = F.interpolate(rel_pos_params, (token_size * 2 - 1, w), mode='bilinear', align_corners=False)
                new_state_dict[k] = rel_pos_params[0, 0, ...]
        return new_state_dict
    
    def forward(self, rgb, graph_points, pairs, valid):
        # rgb: [B, H, W, C]
        # graph_points: [B, N_points, 2]
        # pairs: [B, N_samples, N_pairs, 2]
        # valid: [B, N_samples, N_pairs]
        x = rgb.permute(0, 3, 1, 2)
        # [B, C, H, W]
        x = (x - self.pixel_mean) / self.pixel_std
        # [B, D, h, w]
        image_embeddings = self.image_encoder(x)
        # mask_logits, mask_scores: [B, 2, H, W]
        if self.config.USE_SAM_DECODER:
            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None, boxes=None, masks=None
            )
            low_res_logits, iou_predictions = self.mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=True
            )
            mask_logits = F.interpolate(
                low_res_logits,
                (self.image_encoder.img_size, self.image_encoder.img_size),
                mode="bilinear",
                align_corners=False,
            )
            mask_scores = torch.sigmoid(mask_logits)
        else:
            mask_logits = self.map_decoder(image_embeddings)
            mask_scores = torch.sigmoid(mask_logits)
        
        ## Predicts local topology
        # LearnedRefinerStage2 returns:
        #   refined_features: target/refined point features
        #   refined_points:   target/refined point coordinates
        #   initial_features: source/original graph point features
        refined_features, refined_points, initial_features = self.bilinear_sampler(
            feature_maps=image_embeddings,
            initial_points=graph_points,
            mask_scores=mask_scores,
        )
        # [B, N_sample, N_pair, 1]
        topo_logits, topo_scores = self.topo_net(
            refined_points,
            refined_features,
            graph_points,
            initial_features,
            pairs,
            valid,
            mask_scores,
        )
        # [B, H, W, 2]
        mask_logits = mask_logits.permute(0, 2, 3, 1)
        mask_scores = mask_scores.permute(0, 2, 3, 1)
        return mask_logits, mask_scores, topo_logits, topo_scores
    
    def infer_masks_and_img_features(self, rgb):
        # rgb: [B, H, W, C]
        # graph_points: [B, N_points, 2]
        # pairs: [B, N_samples, N_pairs, 2]
        # valid: [B, N_samples, N_pairs]
        x = rgb.permute(0, 3, 1, 2)
        # [B, C, H, W]
        x = (x - self.pixel_mean) / self.pixel_std
        # [B, D, h, w]
        image_embeddings = self.image_encoder(x)
        # mask_logits, mask_scores: [B, 2, H, W]
        if self.config.USE_SAM_DECODER:
            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None, boxes=None, masks=None
            )
            low_res_logits, iou_predictions = self.mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=True
            )
            mask_logits = F.interpolate(
                low_res_logits,
                (self.image_encoder.img_size, self.image_encoder.img_size),
                mode="bilinear",
                align_corners=False,
            )
            mask_scores = torch.sigmoid(mask_logits)
        else:
            mask_logits = self.map_decoder(image_embeddings)
            mask_scores = torch.sigmoid(mask_logits)
        
        # [B, H, W, 2]
        mask_scores = mask_scores.permute(0, 2, 3, 1)
        return mask_scores, image_embeddings
    
    def infer_toponet(self, image_embeddings, graph_points, pairs, valid, mask_scores):
        """Infer topology scores for candidate graph pairs.

        Args:
            image_embeddings: [B, D, h, w]
            graph_points: original candidate graph points, [B, N_points, 2]
            pairs: candidate pairs, [B, N_samples, N_pairs, 2]
            valid: candidate validity mask, [B, N_samples, N_pairs]
            mask_scores: mask probability maps. Accepts either:
                - [B, H, W, 2] from infer_masks_and_img_features, or
                - [B, 2, H, W] if already permuted.

        Returns:
            topo_scores: [B, N_samples, N_pairs, 1]
        """
        # Convert mask_scores to CHW if needed.
        if mask_scores.dim() != 4:
            raise ValueError(f"mask_scores must be 4D, got shape={tuple(mask_scores.shape)}")
        if mask_scores.shape[1] == 2:
            mask_scores_chw = mask_scores
        elif mask_scores.shape[-1] == 2:
            mask_scores_chw = mask_scores.permute(0, 3, 1, 2).contiguous()
        else:
            raise ValueError(
                f"mask_scores must be [B,2,H,W] or [B,H,W,2], got shape={tuple(mask_scores.shape)}"
            )

        refined_features, refined_points, initial_features = self.bilinear_sampler(
            feature_maps=image_embeddings,
            initial_points=graph_points,
            mask_scores=mask_scores_chw,
        )

        topo_logits, topo_scores = self.topo_net(
            refined_points,
            refined_features,
            graph_points,
            initial_features,
            pairs,
            valid,
            mask_scores_chw,
        )
        return topo_scores

