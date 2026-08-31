"""
PuzzleGS v3: Direct 3D + UV Texture Gaussian Splatting

核心设计：
==========
    - 2D surfel 几何（xyz, scaling, rotation）直接优化
    - UV 坐标通过冻结的 UVNet(_xyz) 计算，仅用于纹理采样
    - CUDA 端通过 Jacobian 逐像素计算 UV 偏移并从全局纹理采样
    - 梯度完整传播: texture → uv → Jacobian → delta_xyz → scale/rotation
    - per-surfel alpha 纹理控制透明度形状
    - per-surfel shading 纹理（灰度 N,1,H,W）× MLP 视角调制
    - SH 残差提供视角相关颜色补偿

双层训练架构：
==========
    Stage 0 (iter 0 → stage_transition_iter):
        - 只有 Layer 0 (texture surfels)，使用全局纹理
        - CUDA 公式: color = shading × tex(uv) + SH
        - 训练: xyz, scaling, rotation, opacity, alpha, shading, global_texture, SH
        
    Stage 1 (stage_transition_iter → end):
        - 冻结 Layer 0 + 全局纹理
        - 复制 Layer 0 几何参数创建 Layer 1 (non-texture surfels)
        - Layer 1 CUDA 公式: color = shading_texture_sample + SH
        - Layer 1 shading_texture 初始化为 shading × tex(uv) 的颜色
        - 只训练 Layer 1 参数

CUDA 渲染公式：
    Texture surfels:     final_color = sampled_shading * tex(uv) + spec_rgb
    Non-texture surfels: final_color = shading_texture_sample + spec_rgb

优化对象：
    Layer 0 (texture surfels):
    - _xyz: (N, 3) 3D 位置
    - _scaling: (N, 2) 2D scaling（log 空间）
    - _rotation: (N, 4) rotation 四元数
    - _opacity: (N, 1) 基础不透明度
    - _texture_alpha: (N, H, W) per-surfel alpha 纹理
    - _texture_shading: (N, 1, H, W) per-surfel shading 纹理（灰度，logit 空间）
    - _global_texture_rgb: (1, 3, H_tex, W_tex) 全局 RGB 纹理（logit 空间）
    - _features_dc / _features_rest: SH 残差系数
    
    Layer 1 (non-texture surfels, stage 1):
    - _xyz_nt, _scaling_nt, _rotation_nt, _opacity_nt, _texture_alpha_nt: 几何参数
    - _texture_shading_nt: (M, 3, H, W) per-surfel RGB 颜色纹理（logit 空间）
    - _features_dc_nt / _features_rest_nt: SH 残差系数

初始化来源：
    - init_mode='auto': 从 3DGS/2DGS checkpoint 加载几何参数
    - init_mode='uv_grid': UV 空间均匀采样 + InvUVNet 映射到 3D
    - UV 映射网络：从 UVMap checkpoint 加载（冻结）
"""

import torch
import numpy as np
from torch import nn
import torch.nn.functional as F
import os
import cv2

from .base import BaseModel
from utils.graphics import BasicPointCloud
from utils.general import inverse_sigmoid, get_expon_lr_func
from utils.sh import eval_sh, C0
from losses import *

from .modules.my_uv_net import UVNet, InvUVNet, NormalMap
from .modules.my_uv_net_v2 import FAMGridDeformingV2, FAMInvUVNetV2, FAMUVNetV2

from render.puzzle_gs_v3_render import puzzle_gs_v3_render_layer


def inverse_sigmoid(x):
    return torch.log(x / (1 - x + 1e-8) + 1e-8)


class PuzzleGaussian3D_V3(BaseModel):
    """
    PuzzleGS v3: 直接 3D 参数 + UV 纹理采样 + 双层训练

    双层训练架构：
    Stage 0: Layer 0 (texture surfels) 使用全局纹理
    Stage 1: 冻结 Layer 0，复制 surfels 创建 Layer 1 (non-texture surfels)

    Layer 0 参数（texture surfels）：
    - _xyz: (N, 3) 3D 中心位置
    - _scaling: (N, 2) 2D scaling（log 空间）
    - _rotation: (N, 4) rotation 四元数
    - _opacity: (N, 1) 基础不透明度
    - _texture_alpha: (N, H, W) per-patch alpha 纹理
    - _texture_shading: (N, 1, H, W) 灰度 shading 纹理
    - _global_texture_rgb: (1, 3, H_tex, W_tex) 全局 RGB 纹理
    - _features_dc, _features_rest: SH 残差

    Layer 1 参数（non-texture surfels, stage 1）：
    - _xyz_nt, _scaling_nt, _rotation_nt, _opacity_nt: 几何参数
    - _texture_alpha_nt: (M, H, W) per-patch alpha 纹理
    - _texture_shading_nt: (M, 3, H, W) RGB 颜色纹理
    - _features_dc_nt, _features_rest_nt: SH 残差

    UV 映射（仅用于 Layer 0 纹理采样，冻结）：
    - UVNet: xyz → uv
    """

    def setup_functions(self):
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log
        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid
        self.rotation_activation = F.normalize

    def train(self, mode=True):
        self.training = mode
        # UVNet 始终冻结，不需要 train/eval 切换
        return self

    def eval(self):
        return self.train(False)

    def __init__(self, cfg, log, work_dir, debug=False):
        self.cfg = cfg
        self.log = log
        self.work_dir = work_dir

        # ========== 训练模式标志 ==========
        self.training = True

        # ========== 双层训练阶段 ==========
        # Stage 0: 只训练 texture surfels（Layer 0），使用全局纹理
        # Stage 1: 冻结 Layer 0 + 全局纹理，训练 non-texture surfels（Layer 1）
        self._stage = 0
        self._n_layer0 = 0  # Layer 0 的 surfel 数量（stage 1 时设置）

        # ========== Layer 0: 3D 空间参数（texture surfels）==========
        self._xyz = torch.empty(0)            # (N, 3) 3D 中心位置
        self._scaling = torch.empty(0)        # (N, 2) 2D scaling（log 空间）
        self._rotation = torch.empty(0)       # (N, 4) rotation 四元数
        self._opacity = torch.empty(0)        # (N, 1) 基础不透明度

        # ========== 每个 Patch 的 Alpha 纹理 ==========
        self._texture_alpha = torch.empty(0)  # (N, H_patch, W_patch)
        self.patch_size = cfg.get('patch_size', 16)

        # ========== 每个 Patch 的 Shading 纹理 ==========
        self._texture_shading = torch.empty(0)  # (N, 1, H_patch, W_patch) 灰度，使用时 expand 到 3 通道

        # ========== 全局共享的 Color 纹理 ==========
        self.global_texture_size = cfg.tex_cfg.resolution
        self._global_texture_rgb = torch.empty(0)  # (1, 3, H, W)

        # ========== Layer 1: Non-texture surfels（stage 1 时初始化）==========
        # CUDA 公式: color = shading_texture_sample + SH（不使用全局纹理）
        self._xyz_nt = torch.empty(0)             # (M, 3)
        self._scaling_nt = torch.empty(0)          # (M, 2)
        self._rotation_nt = torch.empty(0)         # (M, 4)
        self._opacity_nt = torch.empty(0)          # (M, 1)
        self._texture_alpha_nt = torch.empty(0)    # (M, H, W)
        self._texture_shading_nt = torch.empty(0)  # (M, 3, H, W) RGB 颜色纹理（logit 空间）
        self._features_dc_nt = torch.empty(0)      # (M, 1, 3)
        self._features_rest_nt = torch.empty(0)    # (M, K, 3)

        # ========== UV 映射网络（仅用于纹理采样，冻结）==========
        # Stage-1 V2 can use the FAM residual Cut/Deform/Wrap architecture.
        # Build the matching frozen frontend here instead of assuming every UV
        # checkpoint was produced by the legacy UVNet/InvUVNet pair.
        fam_cfg = cfg.get('fam_architecture_cfg', None)
        self.use_fam_architecture = bool(fam_cfg and fam_cfg.get('enable', False))
        self.normalize_uv_for_texture = bool(cfg.get('normalize_uv_for_texture', False))
        if self.use_fam_architecture:
            self.uv_net = FAMUVNetV2(fam_cfg).cuda()
            self.inv_uv_net = FAMInvUVNetV2(fam_cfg, cfg.inv_uv_net_cfg).cuda()
            self.grid_deforming = FAMGridDeformingV2(fam_cfg).cuda()
        else:
            self.uv_net = UVNet(cfg.uv_net_cfg).cuda()
            self.inv_uv_net = InvUVNet(cfg.inv_uv_net_cfg).cuda() if hasattr(cfg, 'inv_uv_net_cfg') else None
            self.grid_deforming = None
        self.geo_emb = nn.Embedding(1, cfg.geo_emb_dim).cuda()
        self._uv_normalization_center = torch.zeros(2, device='cuda')
        self._uv_normalization_radius = torch.ones(1, device='cuda')
        # Optional UV-locked mode.  Each Layer-0 surfel owns the canonical
        # base-grid coordinate that created it.  Keeping this identity avoids
        # recomputing a drifting/clamped UV from the optimized 3D center.
        self.use_uv_anchor = bool(cfg.get('use_uv_anchor', False))
        self.uv_anchor_space = str(cfg.get('uv_anchor_space', 'base')).lower()
        if self.uv_anchor_space not in ('base', 'deformed'):
            raise ValueError(
                f"Unknown uv_anchor_space={self.uv_anchor_space!r}; expected base or deformed"
            )
        self._uv_anchor = torch.empty(0, 2, device='cuda')
        self._uv_anchor_gradient = torch.empty(0, 2, 3, device='cuda')
        self._uv_support_mask = None
        support_mask_path = cfg.get('uv_support_mask', None)
        if support_mask_path:
            support_mask = cv2.imread(support_mask_path, cv2.IMREAD_GRAYSCALE)
            if support_mask is None:
                raise FileNotFoundError(f"Failed to read UV support mask: {support_mask_path}")
            support_mask = torch.from_numpy(support_mask).float().div_(255.0)
            self._uv_support_mask = support_mask[None, None].cuda()
            self.log.info(
                f"Loaded fixed UV support mask: {support_mask_path} "
                f"({support_mask.shape[1]}x{support_mask.shape[0]})"
            )

        # ========== 优化器 ==========
        self.optimizer = None
        self.optimizer_tex = None
        self.spatial_lr_scale = 0

        # ========== Ablation 开关 ==========
        self.use_shading_texture = cfg.get('use_shading_texture', True)  # False → shading 恒为 1.0

        # Alpha ablation modes:
        #   texture: learn one HxW alpha texture per surfel (full model)
        #   scalar:  learn one opacity scalar per surfel and broadcast it to HxW
        #   none:    fix every alpha sample to 1
        configured_alpha_mode = cfg.get('alpha_mode', None)
        if configured_alpha_mode is None:
            configured_alpha_mode = 'texture' if cfg.get('use_alpha_texture', True) else 'none'
        self.alpha_mode = str(configured_alpha_mode).lower()
        if self.alpha_mode not in ('texture', 'scalar', 'none'):
            raise ValueError(f"Unknown alpha_mode={self.alpha_mode!r}; expected texture, scalar, or none")
        self.use_alpha_texture = self.alpha_mode == 'texture'

        # Full model freezes Layer 0 at the transition. Ablations can keep both
        # layers (and the global texture) trainable during Stage 1.
        self.stage1_freeze_layer0 = bool(cfg.get('stage1_freeze_layer0', True))

        # ========== 残差颜色 SH ==========
        self.use_color_residual = cfg.get('use_color_residual', True)
        self.active_sh_degree = 0
        self.max_sh_degree = cfg.get('residual_sh_degree', cfg.tex_cfg.get('max_sh_degree', 0))
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)

        # ========== 初始化 Alpha 模板 ==========
        self._init_alpha_template()

        self.setup_functions()

    def _init_alpha_template(self):
        """从外部图像加载 Alpha 模板"""
        alpha_init_path = self.cfg.get(
            'alpha_init_image',
            'assets/alpha_init_gaussian_small.png'
        )

        possible_paths = [
            alpha_init_path,
            os.path.join(os.path.dirname(__file__), '..', alpha_init_path),
            os.path.join(os.path.dirname(__file__), '..', 'assets', 'alpha_init_gaussian_small.png'),
        ]

        image = None
        for path in possible_paths:
            if os.path.exists(path):
                image = cv2.imread(path)
                if image is not None:
                    break

        if image is not None:
            alpha_template = image[..., 0] / 255.0
            self._texture_alpha_init = torch.tensor(alpha_template, dtype=torch.float32, device="cuda")
            H, W = self._texture_alpha_init.shape
            if H != self.patch_size or W != self.patch_size:
                self._texture_alpha_init = F.interpolate(
                    self._texture_alpha_init.unsqueeze(0).unsqueeze(0),
                    size=(self.patch_size, self.patch_size),
                    mode='bilinear', align_corners=True
                ).squeeze(0).squeeze(0)
        else:
            self.log.warning("Alpha init image not found, using generated Gaussian")
            size = self.patch_size
            x = torch.linspace(-1, 1, size)
            y = torch.linspace(-1, 1, size)
            yy, xx = torch.meshgrid(y, x, indexing='ij')
            gaussian = torch.exp(-(xx**2 + yy**2) / 0.5)
            self._texture_alpha_init = gaussian.cuda()

    # ========== 双层训练阶段管理 ==========

    def check_stage_transition(self, cur_iter):
        """
        检查是否需要进行阶段转换
        
        在 compute_loss 中每步调用。当 cur_iter 达到 stage_transition_iter 时，
        执行 Stage 0 → Stage 1 转换。
        """
        if self._stage != 0:
            return
        
        # 注意：addict.Dict 的 .get() 对不存在的 key 可能返回空 Dict 而非 default
        transition_iter = getattr(self.cfg, 'stage_transition_iter', -1)
        if not isinstance(transition_iter, int) or transition_iter <= 0:
            return
        if cur_iter != transition_iter:
            return
        
        self._transition_to_stage1()

    def _transition_to_stage1(self):
        """
        Stage 0 → Stage 1 转换
        
        流程：
        1. 记录 Layer 0 的 surfel 数量
        2. 冻结 Layer 0 所有参数 + 全局纹理
        3. 复制 Layer 0 的几何参数（xyz, scaling, rotation, opacity, alpha）创建 Layer 1
        4. 初始化 Layer 1 的 shading_texture 为当前 shading × tex(uv) 的颜色
        5. 初始化 Layer 1 的 SH 残差
        6. 重建优化器（只优化 Layer 1 参数）
        """
        self.log.info("=" * 60)
        self.log.info("Stage transition: Stage 0 → Stage 1")
        self.log.info("=" * 60)

        N = self._xyz.shape[0]
        self._n_layer0 = N
        self.log.info(f"Layer 0 (texture surfels): {N} surfels → FROZEN")

        # ========== 1. 冻结 Layer 0 参数（Full Model）==========
        # Ablations may keep Layer 0 trainable after the transition.
        if self.stage1_freeze_layer0:
            self._xyz.requires_grad_(False)
            self._scaling.requires_grad_(False)
            self._rotation.requires_grad_(False)
            self._opacity.requires_grad_(False)
            self._texture_alpha.requires_grad_(False)
            self._texture_shading.requires_grad_(False)
            self._features_dc.requires_grad_(False)
            self._features_rest.requires_grad_(False)
            self._global_texture_rgb.requires_grad_(False)
            self.log.info("Frozen: Layer 0 params + global texture")
        else:
            self._xyz.requires_grad_(True)
            self._scaling.requires_grad_(True)
            self._rotation.requires_grad_(True)
            self._opacity.requires_grad_(True)
            self._texture_alpha.requires_grad_(self.alpha_mode == 'texture')
            self._texture_shading.requires_grad_(True)
            self._features_dc.requires_grad_(self.use_color_residual)
            self._features_rest.requires_grad_(self.use_color_residual)
            self._global_texture_rgb.requires_grad_(True)
            self.log.info("Ablation: Layer 0 params + global texture remain trainable")

        # ========== 2. 复制几何参数到 Layer 1 ==========
        self._xyz_nt = nn.Parameter(self._xyz.data.clone().requires_grad_(True))
        self._scaling_nt = nn.Parameter(self._scaling.data.clone().requires_grad_(True))
        self._rotation_nt = nn.Parameter(self._rotation.data.clone().requires_grad_(True))
        self._opacity_nt = nn.Parameter(self._opacity.data.clone().requires_grad_(True))
        self._texture_alpha_nt = nn.Parameter(self._texture_alpha.data.clone().requires_grad_(True))

        # ========== 3. 初始化 Layer 1 的 shading_texture ==========
        # Non-texture surfels 的 CUDA 公式: color = shading_texture_sample + SH
        # 初始化为当前 texture surfels 的渲染颜色: shading × tex(uv)
        # 这样 Layer 1 的初始渲染结果与 Layer 0 一致
        with torch.no_grad():
            # 当前 shading: sigmoid(_texture_shading) (N, 1, H, W)
            current_shading = torch.sigmoid(self._texture_shading)  # (N, 1, H, W)
            
            # 全局纹理 RGB: 每个 surfel 的 UV 中心颜色
            uvs = self._get_layer0_texture_uv()  # (N, 2), [-1, 1]
            uvs_01 = (uvs + 1.0) * 0.5  # [0, 1]
            
            # 从全局纹理采样每个 surfel 的颜色
            texture_rgb = torch.sigmoid(self._global_texture_rgb)  # (1, 3, H_tex, W_tex)
            # grid_sample 需要 (N, H, W, 2)，输入范围 [-1, 1]
            # 注意：每个 surfel 只取一个中心颜色（简化，实际 CUDA 端会逐像素采样）
            uv_grid = uvs.view(N, 1, 1, 2)  # (N, 1, 1, 2), [-1, 1]
            tex_colors = F.grid_sample(
                texture_rgb.expand(N, -1, -1, -1),  # (N, 3, H_tex, W_tex)
                uv_grid,  # (N, 1, 1, 2)
                mode='bilinear',
                align_corners=True,
                padding_mode='border',
            )  # (N, 3, 1, 1)
            tex_colors = tex_colors.expand(-1, -1, self.patch_size, self.patch_size)  # (N, 3, H, W)
            
            # Layer 1 初始颜色 = shading × tex_color
            init_color = current_shading * tex_colors  # (N, 3, H, W), [0, 1]
            
            # 转换为 logit 空间（因为 get_shading_texture 会通过 sigmoid 激活）
            init_color = init_color.clamp(1e-6, 1 - 1e-6)
            init_logit = torch.log(init_color / (1 - init_color))
            
        self._texture_shading_nt = nn.Parameter(init_logit.requires_grad_(True))
        self.log.info(f"Layer 1 shading_texture initialized from shading × tex(uv), shape={init_logit.shape}")

        # ========== 4. 初始化 Layer 1 的 SH 残差 ==========
        if self.use_color_residual:
            # 复制 Layer 0 的 SH 参数作为初始值
            self._features_dc_nt = nn.Parameter(self._features_dc.data.clone().requires_grad_(True))
            self._features_rest_nt = nn.Parameter(self._features_rest.data.clone().requires_grad_(True))
        else:
            self._features_dc_nt = nn.Parameter(
                torch.zeros(N, 1, 3, device='cuda').requires_grad_(True)
            )
            num_sh_rest = (self.max_sh_degree + 1) ** 2 - 1
            self._features_rest_nt = nn.Parameter(
                torch.zeros(N, max(num_sh_rest, 0), 3, device='cuda').requires_grad_(True)
            )

        # ========== 5. 切换阶段 ==========
        self._stage = 1
        self.log.info(f"Layer 1 (non-texture surfels): {N} surfels → TRAINING")
        self.log.info(f"Total surfels: {self.get_num_points} (Layer 0: {self._n_layer0}, Layer 1: {N})")

        # ========== 6. 重建优化器（只优化 Layer 1）==========
        self._setup_stage1_optimizer()

    def _setup_stage1_optimizer(self):
        """为 Stage 1 重建优化器，只优化 Layer 1 参数"""
        optim_cfg = self.optim_cfg

        layer1_groups = [
            {'params': [self._xyz_nt], 'lr': optim_cfg.get('position_lr', 0.00016) * self.spatial_lr_scale, 'name': 'xyz'},
            {'params': [self._scaling_nt], 'lr': optim_cfg.get('scaling_lr', 0.005), 'name': 'scaling'},
            {'params': [self._rotation_nt], 'lr': optim_cfg.get('rotation_lr', 0.001), 'name': 'rotation'},
            {'params': [self._opacity_nt], 'lr': optim_cfg.get('opacity_lr', 0.05), 'name': 'opacity'},
            {'params': [self._texture_shading_nt], 'lr': optim_cfg.get('texture_shading_lr', 0.01), 'name': 'texture_shading'},
        ]

        if self.alpha_mode == 'texture':
            layer1_groups.append({
                'params': [self._texture_alpha_nt],
                'lr': optim_cfg.get('texture_alpha_lr', 0.01),
                'name': 'texture_alpha',
            })

        if self.use_color_residual:
            layer1_groups.extend([
                {'params': [self._features_dc_nt], 'lr': optim_cfg.get('features_dc_lr', 0.0025), 'name': 'f_dc'},
                {'params': [self._features_rest_nt], 'lr': optim_cfg.get('features_rest_lr', 0.0025 / 20.0), 'name': 'f_rest'},
            ])

        if self.stage1_freeze_layer0:
            l = layer1_groups
        else:
            layer0_groups = [
                {'params': [self._xyz], 'lr': optim_cfg.get('position_lr', 0.00016) * self.spatial_lr_scale, 'name': 'xyz'},
                {'params': [self._scaling], 'lr': optim_cfg.get('scaling_lr', 0.005), 'name': 'scaling'},
                {'params': [self._rotation], 'lr': optim_cfg.get('rotation_lr', 0.001), 'name': 'rotation'},
                {'params': [self._opacity], 'lr': optim_cfg.get('opacity_lr', 0.05), 'name': 'opacity'},
                {'params': [self._texture_shading], 'lr': optim_cfg.get('texture_shading_lr', 0.01), 'name': 'texture_shading'},
            ]
            if self.alpha_mode == 'texture':
                layer0_groups.append({
                    'params': [self._texture_alpha],
                    'lr': optim_cfg.get('texture_alpha_lr', 0.01),
                    'name': 'texture_alpha',
                })
            if self.use_color_residual:
                layer0_groups.extend([
                    {'params': [self._features_dc], 'lr': optim_cfg.get('features_dc_lr', 0.0025), 'name': 'f_dc'},
                    {'params': [self._features_rest], 'lr': optim_cfg.get('features_rest_lr', 0.0025 / 20.0), 'name': 'f_rest'},
                ])
            l = layer0_groups + layer1_groups

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

        # Position LR scheduler（重新开始 decay）
        self.xyz_scheduler_args = get_expon_lr_func(
            lr_init=optim_cfg.get('position_lr', 0.00016) * self.spatial_lr_scale,
            lr_final=optim_cfg.get('position_lr_final', 0.0000016) * self.spatial_lr_scale,
            lr_delay_mult=optim_cfg.get('position_lr_delay_mult', 0.01),
            max_steps=optim_cfg.get('position_lr_max_steps', 30000)
        )

        if self.stage1_freeze_layer0:
            # Full model: Stage 1 no longer updates the global texture.
            tex_groups = [{'params': [torch.zeros(1, device='cuda', requires_grad=True)], 'lr': 0.0, 'name': 'dummy'}]
            tex_lr = 0.0
            setup_description = "Layer 1 params only"
        else:
            tex_groups = [{'params': [self._global_texture_rgb], 'lr': optim_cfg.get('tex_rgb_lr', 0.01), 'name': 'tex_rgb'}]
            tex_lr = 0.0
            setup_description = "joint Layer 0 + Layer 1 params"
        self.optimizer_tex = torch.optim.Adam(tex_groups, lr=tex_lr, eps=1e-15)

        self.log.info(f"Stage 1 optimizer setup complete ({setup_description})")

    # ========== 初始化 ==========

    def initialize(self, pcd: BasicPointCloud, spatial_lr_scale: float):
        """根据配置选择初始化方式"""
        self.spatial_lr_scale = spatial_lr_scale
        self._load_and_freeze_uv_networks()

        init_mode = self.cfg.get('init_mode', 'auto')

        if init_mode == 'uv_grid':
            # 从 UV 空间均匀采样 + InvUVNet 映射到 3D
            self._initialize_from_uv_grid()
        elif init_mode == 'auto' or init_mode == 'checkpoint':
            # 从预训练 checkpoint 加载
            if hasattr(self.cfg, 'init_from') and self.cfg.init_from:
                self._initialize_from_3dgs()
            elif hasattr(self.cfg, 'init_from_2dgs') and self.cfg.init_from_2dgs:
                self._initialize_from_2dgs()
            else:
                raise ValueError(
                    "init_mode='auto'/'checkpoint' requires 'init_from' (3DGS) or 'init_from_2dgs' (2DGS) in config"
                )
        else:
            raise ValueError(f"Unknown init_mode: {init_mode}. Supported: 'uv_grid', 'auto', 'checkpoint'")

    def _load_and_freeze_uv_networks(self):
        """加载并冻结预训练的 UV 网络"""
        (state_dict, _) = torch.load(self.cfg.init_uv_map_from)
        (
            uv_net_state_dict,
            inverse_uv_net_state_dict,
            geo_emb_state_dict
        ) = state_dict['net_state']
        self.uv_net.load_state_dict(uv_net_state_dict)
        self.geo_emb.load_state_dict(geo_emb_state_dict)
        if self.inv_uv_net is not None:
            self.inv_uv_net.load_state_dict(inverse_uv_net_state_dict)
        if self.grid_deforming is not None:
            grid_state = state_dict.get('grid_deforming')
            if not grid_state:
                raise KeyError(
                    "FAM PuzzleGS initialization requires 'grid_deforming' in the Stage-1 checkpoint"
                )
            self.grid_deforming.load_state_dict(grid_state)

        self._initialize_uv_normalization()

        # 冻结所有 UV 网络
        for param in self.uv_net.parameters():
            param.requires_grad = False
        for param in self.geo_emb.parameters():
            param.requires_grad = False
        if self.inv_uv_net is not None:
            for param in self.inv_uv_net.parameters():
                param.requires_grad = False
        if self.grid_deforming is not None:
            for param in self.grid_deforming.parameters():
                param.requires_grad = False

        self.log.info(
            "Loaded and froze UV networks "
            f"(architecture={'FAM' if self.use_fam_architecture else 'legacy'}, "
            f"normalize_for_texture={self.normalize_uv_for_texture})"
        )

    @torch.no_grad()
    def _initialize_uv_normalization(self):
        """Freeze the full-point-cloud normalization used by free-boundary UVs."""
        if not self.normalize_uv_for_texture:
            self._uv_normalization_center.zero_()
            self._uv_normalization_radius.fill_(1.0)
            return

        pcd_path = self.cfg.get('uv_normalization_pcd', None)
        if not pcd_path or not os.path.isfile(pcd_path):
            raise FileNotFoundError(
                "normalize_uv_for_texture=True requires model_cfg.uv_normalization_pcd "
                "to reproduce Stage-1's full-atlas normalization"
            )

        xyz = torch.as_tensor(np.load(pcd_path), dtype=torch.float32, device='cuda')
        embedding = self.geo_emb(torch.zeros(1, dtype=torch.long, device='cuda')).squeeze()
        raw_uv_chunks = []
        for start in range(0, xyz.shape[0], 65536):
            raw_uv_chunks.append(self.uv_net(xyz[start:start + 65536], embedding))
        raw_uv = torch.cat(raw_uv_chunks, dim=0)
        uv_min = raw_uv.amin(dim=0)
        uv_max = raw_uv.amax(dim=0)
        center = 0.5 * (uv_min + uv_max)
        radius = torch.linalg.norm(raw_uv - center, dim=-1).amax().clamp_min(1e-8)
        self._uv_normalization_center.copy_(center)
        self._uv_normalization_radius.fill_(radius)
        self.log.info(
            "Fixed free-boundary UV normalization from Stage-1 PCD: "
            f"center={center.tolist()}, radius={radius.item():.6f}"
        )

    def _normalize_uv(self, raw_uv):
        if not self.normalize_uv_for_texture:
            return raw_uv
        center = self._uv_normalization_center.to(device=raw_uv.device, dtype=raw_uv.dtype)
        radius = self._uv_normalization_radius.to(device=raw_uv.device, dtype=raw_uv.dtype)
        return (raw_uv - center) / radius

    @torch.no_grad()
    def _sample_uv_support(self, raw_uv):
        """Test raw Stage-1 UV coordinates against the fixed texture-domain mask."""
        if self._uv_support_mask is None:
            return torch.ones(raw_uv.shape[0], dtype=torch.bool, device=raw_uv.device)
        normalized_uv = self._normalize_uv(raw_uv)
        support = F.grid_sample(
            self._uv_support_mask.to(dtype=normalized_uv.dtype),
            normalized_uv.view(1, -1, 1, 2),
            mode='bilinear',
            padding_mode='zeros',
            align_corners=True,
        ).view(-1)
        threshold = float(self.cfg.get('uv_support_threshold', 0.5))
        return support >= threshold

    def _initialize_from_2dgs(self):
        """
        从训练好的 Gaussian2D checkpoint 初始化 3D 参数

        Gaussian2D state_dict['params'] 结构:
            [0] _xyz        (N, 3)
            [1] _features_dc  (N, 1, 3)
            [2] _features_rest (N, K, 3)
            [3] _scaling     (N, 2) - log space
            [4] _rotation    (N, 4)
            [5] _opacity     (N, 1) - logit space
            [6] max_radii2D  (N,)
            [7] xyz_gradient_accum
            [8] denom
        """
        g2d_path = self.cfg.init_from_2dgs
        self.log.info(f"Loading 2DGS checkpoint from: {g2d_path}")
        (state_dict, _) = torch.load(g2d_path)

        xyz_3d = state_dict['params'][0].cuda()        # (N, 3)
        scaling_3d = state_dict['params'][3].cuda()     # (N, 2) log space
        rotation_3d = state_dict['params'][4].cuda()    # (N, 4)
        opacity_3d = state_dict['params'][5].cuda()     # (N, 1) logit space

        num_points = xyz_3d.shape[0]
        self.log.info(f"Loaded {num_points} gaussians from 2DGS")

        # ========== 过滤低 opacity 的点 ==========
        min_opacity = self.cfg.get('init_min_opacity', 0.05)
        opacity_activated = torch.sigmoid(opacity_3d.squeeze(-1))
        valid_mask = opacity_activated > min_opacity

        # 过滤 scaling 异常大的点
        max_scale = self.cfg.get('init_max_scale', 0.1)
        scaling_activated = torch.exp(scaling_3d)
        scale_mask = scaling_activated.max(dim=1).values < max_scale
        valid_mask = valid_mask & scale_mask

        xyz_3d = xyz_3d[valid_mask]
        scaling_3d = scaling_3d[valid_mask]
        rotation_3d = rotation_3d[valid_mask]
        opacity_3d = opacity_3d[valid_mask]
        num_points = xyz_3d.shape[0]
        self.log.info(f"After filtering: {num_points} gaussians (min_opacity={min_opacity}, max_scale={max_scale})")

        # ========== 设置 3D 参数 ==========
        self._xyz = nn.Parameter(xyz_3d.requires_grad_(True))
        self._scaling = nn.Parameter(scaling_3d.requires_grad_(True))
        self._rotation = nn.Parameter(rotation_3d.requires_grad_(True))
        self._opacity = nn.Parameter(opacity_3d.requires_grad_(True))

        # ========== 计算 UV 坐标（用于纹理采样初始化）==========
        with torch.no_grad():
            geo_emb = self._get_geo_emb()
            center_uv = self.uv_net(xyz_3d.detach(), geo_emb)  # (N, 2)
            self.log.info(f"UV coordinates computed: range=[{center_uv.min():.3f}, {center_uv.max():.3f}]")

        # ========== Alpha 纹理 ==========
        texture_alpha = self._texture_alpha_init.unsqueeze(0).repeat(num_points, 1, 1)
        self._texture_alpha = nn.Parameter(
            self.inverse_opacity_activation(0.5 * texture_alpha).requires_grad_(True)
        )

        # ========== Shading 纹理（灰度，单通道存储，使用时 expand 到 3 通道）==========
        # logit 空间存储，通过 sigmoid 激活映射到 (0, 1)
        # sigmoid(0) = 0.5（中性灰 shading）
        self._texture_shading = nn.Parameter(
            torch.zeros(num_points, 1, self.patch_size, self.patch_size, device='cuda').requires_grad_(True)
        )

        # ========== 全局 RGB 纹理 ==========
        # logit 空间存储，通过 sigmoid 激活映射到 (0, 1)
        # sigmoid(0) = 0.5（中性灰）
        self._global_texture_rgb = nn.Parameter(
            torch.zeros((1, 3, self.global_texture_size, self.global_texture_size), device='cuda')
        )
        self.log.info(f"Global RGB texture initialized: shape={self._global_texture_rgb.shape}")

        # ========== SH 残差 ==========
        if self.use_color_residual:
            features_dc = torch.zeros(num_points, 1, 3, device='cuda')
            self._features_dc = nn.Parameter(features_dc.requires_grad_(True))
            num_sh_rest = (self.max_sh_degree + 1) ** 2 - 1
            if num_sh_rest > 0:
                features_rest = torch.zeros(num_points, num_sh_rest, 3, device='cuda')
                self._features_rest = nn.Parameter(features_rest.requires_grad_(True))
            else:
                self._features_rest = nn.Parameter(torch.zeros(num_points, 0, 3, device='cuda'))
        else:
            self._features_dc = nn.Parameter(torch.zeros(num_points, 1, 3, device='cuda'), requires_grad=False)
            self._features_rest = nn.Parameter(torch.zeros(num_points, 0, 3, device='cuda'), requires_grad=False)

        self.log.info(f"V3 initialization complete: {num_points} gaussians from 2DGS")

    def _initialize_from_3dgs(self):
        """
        从训练好的 Gaussian3D (3DGS) checkpoint 初始化 3D 参数

        Gaussian3D state_dict['params'] 结构:
            [0] _xyz          (N, 3)
            [1] _features_dc  (N, 1, 3)
            [2] _features_rest (N, K, 3)
            [3] _scaling      (N, 3) - log space（3DGS 有 3 个 scale 分量）
            [4] _rotation     (N, 4)
            [5] _opacity      (N, 1) - logit space
            [6] max_radii2D   (N,)
            [7] xyz_gradient_accum
            [8] denom

        与 2DGS 的区别：
        - 3DGS scaling 是 (N, 3)，2DGS surfel 只需要 (N, 2)
        - 转换策略：取前两个 scale 分量（对应切面内的两个主轴）
          因为 3DGS 的 rotation matrix 列 [0,1] 定义切面，列 [2] 是法线方向
          所以 scaling[:, :2] 就是切面内的 scale
        """
        g3d_path = self.cfg.init_from
        self.log.info(f"Loading 3DGS checkpoint from: {g3d_path}")
        (state_dict, _) = torch.load(g3d_path)

        xyz_3d = state_dict['params'][0].cuda()        # (N, 3)
        scaling_3dgs = state_dict['params'][3].cuda()   # (N, 3) log space
        rotation_3d = state_dict['params'][4].cuda()    # (N, 4)
        opacity_3d = state_dict['params'][5].cuda()     # (N, 1) logit space

        num_points = xyz_3d.shape[0]
        self.log.info(f"Loaded {num_points} gaussians from 3DGS (scaling shape: {scaling_3dgs.shape})")

        # ========== 3DGS (N,3) scaling → 2DGS surfel (N,2) scaling ==========
        # 取前两个分量（切面内的两个主轴 scale）
        # 3DGS rotation matrix 列 [0,1] 定义 surfel 切面，列 [2] 为法线
        scaling_3d = scaling_3dgs[:, :2]  # (N, 2) log space
        self.log.info(
            f"Scaling conversion: 3DGS (N,3) -> surfel (N,2), "
            f"dropped axis scale range (log): [{scaling_3dgs[:, 2].min():.4f}, {scaling_3dgs[:, 2].max():.4f}]"
        )

        # ========== 过滤低 opacity 的点 ==========
        min_opacity = self.cfg.get('init_min_opacity', 0.05)
        opacity_activated = torch.sigmoid(opacity_3d.squeeze(-1))
        valid_mask = opacity_activated > min_opacity

        # 过滤 scaling 异常大的点（基于 2D surfel scale）
        max_scale = self.cfg.get('init_max_scale', 0.1)
        scaling_activated = torch.exp(scaling_3d)
        scale_mask = scaling_activated.max(dim=1).values < max_scale
        valid_mask = valid_mask & scale_mask

        xyz_3d = xyz_3d[valid_mask]
        scaling_3d = scaling_3d[valid_mask]
        rotation_3d = rotation_3d[valid_mask]
        opacity_3d = opacity_3d[valid_mask]
        num_points = xyz_3d.shape[0]
        self.log.info(f"After filtering: {num_points} gaussians (min_opacity={min_opacity}, max_scale={max_scale})")

        # ========== 设置 3D 参数 ==========
        self._xyz = nn.Parameter(xyz_3d.requires_grad_(True))
        self._scaling = nn.Parameter(scaling_3d.requires_grad_(True))
        self._rotation = nn.Parameter(rotation_3d.requires_grad_(True))
        self._opacity = nn.Parameter(opacity_3d.requires_grad_(True))

        # ========== 计算 UV 坐标（用于纹理采样初始化）==========
        with torch.no_grad():
            geo_emb = self._get_geo_emb()
            center_uv = self.uv_net(xyz_3d.detach(), geo_emb)  # (N, 2)
            self.log.info(f"UV coordinates computed: range=[{center_uv.min():.3f}, {center_uv.max():.3f}]")

        # ========== Alpha 纹理 ==========
        texture_alpha = self._texture_alpha_init.unsqueeze(0).repeat(num_points, 1, 1)
        self._texture_alpha = nn.Parameter(
            self.inverse_opacity_activation(0.5 * texture_alpha).requires_grad_(True)
        )

        # ========== Shading 纹理（灰度，单通道存储，使用时 expand 到 3 通道）==========
        # logit 空间存储，通过 sigmoid 激活映射到 (0, 1)
        # sigmoid(0) = 0.5（中性灰 shading）
        self._texture_shading = nn.Parameter(
            torch.zeros(num_points, 1, self.patch_size, self.patch_size, device='cuda').requires_grad_(True)
        )

        # ========== 全局 RGB 纹理 ==========
        # logit 空间存储，通过 sigmoid 激活映射到 (0, 1)
        # sigmoid(0) = 0.5（中性灰）
        self._global_texture_rgb = nn.Parameter(
            torch.zeros((1, 3, self.global_texture_size, self.global_texture_size), device='cuda')
        )
        self.log.info(f"Global RGB texture initialized: shape={self._global_texture_rgb.shape}")

        # ========== SH 残差 ==========
        if self.use_color_residual:
            features_dc = torch.zeros(num_points, 1, 3, device='cuda')
            self._features_dc = nn.Parameter(features_dc.requires_grad_(True))
            num_sh_rest = (self.max_sh_degree + 1) ** 2 - 1
            if num_sh_rest > 0:
                features_rest = torch.zeros(num_points, num_sh_rest, 3, device='cuda')
                self._features_rest = nn.Parameter(features_rest.requires_grad_(True))
            else:
                self._features_rest = nn.Parameter(torch.zeros(num_points, 0, 3, device='cuda'))
        else:
            self._features_dc = nn.Parameter(torch.zeros(num_points, 1, 3, device='cuda'), requires_grad=False)
            self._features_rest = nn.Parameter(torch.zeros(num_points, 0, 3, device='cuda'), requires_grad=False)

        self.log.info(f"V3 initialization complete: {num_points} gaussians from 3DGS")

    def _initialize_from_uv_grid(self):
        """
        在 UV 空间均匀采样，通过 InvUVNet 映射到 3D 空间来初始化 surfel 参数

        流程：
        =====
        1. 在 UV 空间 [-1, 1]² 上均匀生成 grid_resolution² 个采样点
        2. InvUVNet(uv) → xyz: 得到 3D 位置
        3. InvUVNet Jacobian J = ∂xyz/∂uv (N, 3, 2) → 切向量 t_u, t_v
        4. t_u × t_v → 法向量 normal
        5. 正交化 {t_u, t_v, normal} → 旋转矩阵 → 四元数
        6. ||t_u||, ||t_v|| × cell_size → 2D surfel scaling (log 空间)
        7. 初始化其余参数（alpha 纹理、全局纹理、SH 残差等）

        优势：
        - 不依赖任何预训练的 3DGS/2DGS checkpoint
        - 只需要 UV mapping 网络（UVNet + InvUVNet）
        - surfel 的朝向和大小由 InvUVNet 的 Jacobian 自然确定
        - UV 空间均匀覆盖 → 3D 表面均匀覆盖
        """
        grid_resolution = self.cfg.get('init_grid_resolution', 100)
        num_points = grid_resolution * grid_resolution
        self.log.info(f"Initializing {num_points} surfels from UV grid ({grid_resolution}x{grid_resolution})")

        # ========== 1. 生成 UV 网格 ==========
        cell_size = 2.0 / grid_resolution  # UV 空间 [-1, 1]
        u_centers = torch.linspace(-1 + cell_size / 2, 1 - cell_size / 2, grid_resolution, device='cuda')
        v_centers = torch.linspace(-1 + cell_size / 2, 1 - cell_size / 2, grid_resolution, device='cuda')
        grid_v, grid_u = torch.meshgrid(v_centers, u_centers, indexing='ij')
        base_center_uv = torch.stack([grid_u.flatten(), grid_v.flatten()], dim=-1)  # (N, 2)
        with torch.no_grad():
            center_uv = (
                self.grid_deforming(base_center_uv)
                if self.grid_deforming is not None
                else base_center_uv
            )

        # ========== 2. InvUVNet: UV → 3D 位置 ==========
        with torch.no_grad():
            geo_emb = self.geo_emb(torch.zeros(1, dtype=torch.long, device='cuda')).squeeze()
            xyz_3d = self.inv_uv_net(center_uv, geo_emb).float()  # (N, 3)
            self.log.info(f"InvUVNet mapping: xyz range=[{xyz_3d.min():.4f}, {xyz_3d.max():.4f}]")

        # ========== 3. InvUVNet Jacobian: ∂xyz/∂uv → 切向量 ==========
        # For FAM, differentiate the full base-UV -> Deform -> Wrap map so
        # surfel orientation and scale include the learned atlas deformation.
        jac = self._compute_initialization_jacobian(base_center_uv)  # (N, 3, 2)
        t_u = jac[:, :, 0]  # (N, 3) — u 方向切向量
        t_v = jac[:, :, 1]  # (N, 3) — v 方向切向量

        # ========== 4. 法向量 = t_u × t_v ==========
        normal = torch.cross(t_u, t_v, dim=-1)  # (N, 3)
        normal = F.normalize(normal, dim=-1)

        # ========== 5. 正交化切向量 → 旋转四元数 ==========
        t_u_norm = F.normalize(t_u, dim=-1)
        # 正交化 t_v（Gram-Schmidt）
        t_v_ortho = t_v - (t_v * t_u_norm).sum(dim=-1, keepdim=True) * t_u_norm
        t_v_ortho = F.normalize(t_v_ortho, dim=-1)

        # 重新计算法向量以保证正交
        normal = torch.cross(t_u_norm, t_v_ortho, dim=-1)
        normal = F.normalize(normal, dim=-1)

        # 旋转矩阵 R = [t_u | t_v | normal]（2DGS 约定：列 0,1 是切面，列 2 是法线）
        rotation_matrix = torch.stack([t_u_norm, t_v_ortho, normal], dim=-1)  # (N, 3, 3)
        rotation_3d = self._rotation_matrix_to_quaternion(rotation_matrix)  # (N, 4)

        # ========== 6. Scaling: 切向量长度 × cell_size ==========
        # t_u/t_v 的范数表示 UV 空间单位长度对应的 3D 长度
        # 乘以 cell_size 得到一个网格单元对应的 3D surfel 大小
        scale_factor = self.cfg.get('init_uv_grid_scale_factor', 0.8)  # 略小于单元格，保证重叠
        scale_u = t_u.norm(dim=-1) * cell_size * scale_factor  # (N,)
        scale_v = t_v.norm(dim=-1) * cell_size * scale_factor  # (N,)
        scaling_3d = torch.log(torch.stack([scale_u, scale_v], dim=-1).clamp(min=1e-8))  # (N, 2) log space

        self.log.info(
            f"Scaling from Jacobian: "
            f"scale_u median={scale_u.median():.6f}, scale_v median={scale_v.median():.6f}, "
            f"range=[{scaling_3d.min():.4f}, {scaling_3d.max():.4f}] (log)"
        )

        # ========== 过滤退化点 ==========
        # 过滤 Jacobian 退化（切向量长度接近 0）的点
        min_jac_norm = 1e-6
        support_mask = self._sample_uv_support(center_uv)
        self.log.info(
            f"Fixed UV support retained {support_mask.sum().item()}/{support_mask.numel()} "
            "initial grid samples"
        )
        valid_mask = support_mask
        valid_mask = valid_mask & (t_u.norm(dim=-1) > min_jac_norm) & (t_v.norm(dim=-1) > min_jac_norm)

        # 过滤 scaling 异常大的点
        max_scale = self.cfg.get('init_max_scale', 0.1)
        scaling_activated = torch.exp(scaling_3d)
        scale_mask = scaling_activated.max(dim=1).values < max_scale
        valid_mask = valid_mask & scale_mask

        if not valid_mask.all():
            num_filtered = (~valid_mask).sum().item()
            self.log.info(f"Filtering {num_filtered}/{num_points} degenerate/oversized surfels")
            xyz_3d = xyz_3d[valid_mask]
            scaling_3d = scaling_3d[valid_mask]
            rotation_3d = rotation_3d[valid_mask]
            center_uv = center_uv[valid_mask]
            base_center_uv = base_center_uv[valid_mask]
            jac = jac[valid_mask]
            num_points = xyz_3d.shape[0]

        if self.use_uv_anchor:
            if self.grid_deforming is None:
                raise ValueError(
                    "use_uv_anchor currently requires the FAM base-UV -> GridDeform -> InvUV path"
                )
            if self.uv_anchor_space == 'base':
                self._uv_anchor = base_center_uv.detach().clone()
                self._uv_anchor_gradient = self._surface_jacobian_pseudoinverse(jac).mul_(0.5)
            else:
                # Use the actual learned Stage-1 atlas u=G(q), normalized by
                # the same fixed full-PCD transform as texture lookup.  Its
                # differential must be derived from dW/du, not d(WoG)/dq.
                self._uv_anchor = self._normalize_uv(center_uv).detach().clone()
                inv_uv_jac = self._compute_inv_uv_jacobian(center_uv)
                radius = self._uv_normalization_radius.to(inv_uv_jac).clamp_min(1e-8)
                self._uv_anchor_gradient = (
                    self._surface_jacobian_pseudoinverse(inv_uv_jac)
                    * (0.5 / radius)
                )
            self.log.info(
                "UV-locked canonical anchors initialized: "
                f"{self._uv_anchor.shape[0]} anchors in {self.uv_anchor_space} space"
            )

        # ========== 设置 3D 参数 ==========
        self._xyz = nn.Parameter(xyz_3d.requires_grad_(True))
        self._scaling = nn.Parameter(scaling_3d.requires_grad_(True))
        self._rotation = nn.Parameter(rotation_3d.requires_grad_(True))

        # Opacity: 初始化为 sigmoid⁻¹(0.5) = 0
        opacity = inverse_sigmoid(0.5 * torch.ones(num_points, 1, device='cuda'))
        self._opacity = nn.Parameter(opacity.requires_grad_(True))

        # ========== Alpha 纹理 ==========
        texture_alpha = self._texture_alpha_init.unsqueeze(0).repeat(num_points, 1, 1)
        self._texture_alpha = nn.Parameter(
            self.inverse_opacity_activation(0.5 * texture_alpha).requires_grad_(True)
        )

        # ========== Shading 纹理（灰度，单通道存储，使用时 expand 到 3 通道）==========
        # logit 空间存储，通过 sigmoid 激活映射到 (0, 1)
        # sigmoid(0) = 0.5（中性灰 shading）
        self._texture_shading = nn.Parameter(
            torch.zeros(num_points, 1, self.patch_size, self.patch_size, device='cuda').requires_grad_(True)
        )

        # ========== 全局 RGB 纹理 ==========
        # logit 空间存储，通过 sigmoid 激活映射到 (0, 1)
        # sigmoid(0) = 0.5（中性灰）
        self._global_texture_rgb = nn.Parameter(
            torch.zeros((1, 3, self.global_texture_size, self.global_texture_size), device='cuda')
        )
        self.log.info(f"Global RGB texture initialized: shape={self._global_texture_rgb.shape}")

        # ========== SH 残差 ==========
        if self.use_color_residual:
            features_dc = torch.zeros(num_points, 1, 3, device='cuda')
            self._features_dc = nn.Parameter(features_dc.requires_grad_(True))
            num_sh_rest = (self.max_sh_degree + 1) ** 2 - 1
            if num_sh_rest > 0:
                features_rest = torch.zeros(num_points, num_sh_rest, 3, device='cuda')
                self._features_rest = nn.Parameter(features_rest.requires_grad_(True))
            else:
                self._features_rest = nn.Parameter(torch.zeros(num_points, 0, 3, device='cuda'))
        else:
            self._features_dc = nn.Parameter(torch.zeros(num_points, 1, 3, device='cuda'), requires_grad=False)
            self._features_rest = nn.Parameter(torch.zeros(num_points, 0, 3, device='cuda'), requires_grad=False)

        self.log.info(f"V3 initialization complete: {num_points} surfels from UV grid")

    @torch.no_grad()
    def _compute_initialization_jacobian(self, base_uv, eps=1e-4):
        """Jacobian of base UV through the optional FAM grid and InvUVNet."""
        count = base_uv.shape[0]
        uv_center = base_uv.detach()
        uv_pu = uv_center.clone(); uv_pu[:, 0] += eps
        uv_pv = uv_center.clone(); uv_pv[:, 1] += eps
        uv_batch = torch.cat([uv_center, uv_pu, uv_pv], dim=0)
        if self.grid_deforming is not None:
            uv_batch = self.grid_deforming(uv_batch)
        geo_emb = self.geo_emb(torch.zeros(1, dtype=torch.long, device=base_uv.device)).squeeze()
        xyz_batch = self.inv_uv_net(uv_batch, geo_emb).float()
        xyz_center = xyz_batch[:count]
        xyz_pu = xyz_batch[count:2 * count]
        xyz_pv = xyz_batch[2 * count:]
        return torch.stack(
            [(xyz_pu - xyz_center) / eps, (xyz_pv - xyz_center) / eps],
            dim=-1,
        )

    def _surface_jacobian_pseudoinverse(self, jac):
        """Return dq/dx for a batched dx/dq surface Jacobian.

        A scale-relative Tikhonov term keeps nearly degenerate atlas cells
        finite without changing well-conditioned cells.  The caller applies
        the additional 0.5 factor for q in [-1, 1] -> texture UV in [0, 1].
        """
        jac_t = jac.transpose(1, 2)  # (N, 2, 3)
        gram = torch.bmm(jac_t, jac)  # (N, 2, 2)
        relative_eps = float(self.cfg.get('uv_anchor_pinv_eps', 1e-6))
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp_min(1e-12)
        eye = torch.eye(2, device=jac.device, dtype=jac.dtype).unsqueeze(0)
        regularized = gram + relative_eps * scale[:, None, None] * eye
        return torch.linalg.solve(regularized, jac_t)

    @torch.no_grad()
    def _compute_inv_uv_jacobian(self, uv, eps=1e-4):
        """
        计算 InvUVNet 的 Jacobian: J = ∂xyz/∂uv ∈ (N, 3, 2)

        使用有限差分法，将 3 次前向传播合并为 1 次批量传播。

        意义：
        - J[:, :, 0] = ∂xyz/∂u = t_u 方向的切向量
        - J[:, :, 1] = ∂xyz/∂v = t_v 方向的切向量
        - 切向量的范数 = UV 空间单位长度对应的 3D 长度

        Args:
            uv: (N, 2) UV 坐标
            eps: float, 有限差分步长
        Returns:
            jacobian: (N, 3, 2)
        """
        N = uv.shape[0]
        geo_emb = self.geo_emb(torch.zeros(1, dtype=torch.long, device=uv.device)).squeeze()

        uv_d = uv.detach()
        uv_pu = uv_d.clone(); uv_pu[:, 0] += eps
        uv_pv = uv_d.clone(); uv_pv[:, 1] += eps

        # 合并为一个大 batch 一次前向
        uv_batch = torch.cat([uv_d, uv_pu, uv_pv], dim=0)  # (3N, 2)
        xyz_batch = self.inv_uv_net(uv_batch, geo_emb).float()  # (3N, 3)

        xyz_center = xyz_batch[:N]       # (N, 3)
        xyz_pu = xyz_batch[N:2*N]        # (N, 3)
        xyz_pv = xyz_batch[2*N:]         # (N, 3)

        dxyz_du = (xyz_pu - xyz_center) / eps  # (N, 3)
        dxyz_dv = (xyz_pv - xyz_center) / eps  # (N, 3)

        # 组合为 (N, 3, 2)
        jac = torch.stack([dxyz_du, dxyz_dv], dim=-1)
        return jac

    @staticmethod
    def _rotation_matrix_to_quaternion(R):
        """
        将旋转矩阵转换为四元数（Shepperd 方法，数值稳定）

        Args:
            R: (N, 3, 3) 旋转矩阵
        Returns:
            quat: (N, 4) 四元数 [w, x, y, z]
        """
        N = R.shape[0]
        quat = torch.zeros(N, 4, device=R.device, dtype=R.dtype)

        trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]

        # Case 1: trace > 0
        mask1 = trace > 0
        if mask1.any():
            s = torch.sqrt(trace[mask1] + 1.0) * 2
            quat[mask1, 0] = 0.25 * s
            quat[mask1, 1] = (R[mask1, 2, 1] - R[mask1, 1, 2]) / s
            quat[mask1, 2] = (R[mask1, 0, 2] - R[mask1, 2, 0]) / s
            quat[mask1, 3] = (R[mask1, 1, 0] - R[mask1, 0, 1]) / s

        # Case 2: R[0,0] is largest diagonal
        mask2 = ~mask1 & (R[:, 0, 0] > R[:, 1, 1]) & (R[:, 0, 0] > R[:, 2, 2])
        if mask2.any():
            s = torch.sqrt(1.0 + R[mask2, 0, 0] - R[mask2, 1, 1] - R[mask2, 2, 2]) * 2
            quat[mask2, 0] = (R[mask2, 2, 1] - R[mask2, 1, 2]) / s
            quat[mask2, 1] = 0.25 * s
            quat[mask2, 2] = (R[mask2, 0, 1] + R[mask2, 1, 0]) / s
            quat[mask2, 3] = (R[mask2, 0, 2] + R[mask2, 2, 0]) / s

        # Case 3: R[1,1] is largest diagonal
        mask3 = ~mask1 & ~mask2 & (R[:, 1, 1] > R[:, 2, 2])
        if mask3.any():
            s = torch.sqrt(1.0 + R[mask3, 1, 1] - R[mask3, 0, 0] - R[mask3, 2, 2]) * 2
            quat[mask3, 0] = (R[mask3, 0, 2] - R[mask3, 2, 0]) / s
            quat[mask3, 1] = (R[mask3, 0, 1] + R[mask3, 1, 0]) / s
            quat[mask3, 2] = 0.25 * s
            quat[mask3, 3] = (R[mask3, 1, 2] + R[mask3, 2, 1]) / s

        # Case 4: R[2,2] is largest diagonal
        mask4 = ~mask1 & ~mask2 & ~mask3
        if mask4.any():
            s = torch.sqrt(1.0 + R[mask4, 2, 2] - R[mask4, 0, 0] - R[mask4, 1, 1]) * 2
            quat[mask4, 0] = (R[mask4, 1, 0] - R[mask4, 0, 1]) / s
            quat[mask4, 1] = (R[mask4, 0, 2] + R[mask4, 2, 0]) / s
            quat[mask4, 2] = (R[mask4, 1, 2] + R[mask4, 2, 1]) / s
            quat[mask4, 3] = 0.25 * s

        return F.normalize(quat, dim=-1)

    # ========== UV 计算（仅用于纹理采样）==========

    def _get_geo_emb(self):
        return self.geo_emb(torch.zeros(1, dtype=torch.long, device=self._xyz.device)).squeeze()

    @torch.no_grad()
    def _compute_uv_from_xyz(self, xyz):
        """
        通过 UVNet 将 3D 位置映射到 UV 空间（无梯度，仅用于纹理采样）

        Args:
            xyz: (N, 3) 3D 位置
        Returns:
            uv: (N, 2) UV 坐标
        """
        geo_emb = self._get_geo_emb()
        raw_uv = self.uv_net(xyz.detach(), geo_emb).detach()
        return self._normalize_uv(raw_uv)

    @torch.no_grad()
    def _get_layer0_texture_uv(self):
        """Return Layer-0 texture coordinates in [-1, 1]."""
        if self.use_uv_anchor:
            if self._uv_anchor.shape[0] != self._xyz.shape[0]:
                raise RuntimeError(
                    "UV anchor/Layer-0 size mismatch: "
                    f"{self._uv_anchor.shape[0]} vs {self._xyz.shape[0]}"
                )
            return self._uv_anchor
        return self._compute_uv_from_xyz(self._xyz)

    @torch.no_grad()
    def _compute_uv_jacobian(self, xyz, eps=1e-4):
        """
        计算 UVNet 的 Jacobian: J = ∂uv/∂xyz ∈ (N, 2, 3)

        使用有限差分法，将 3 次偏移合并为 1 次批量前向传播。

        意义：描述 3D 空间的微小位移如何映射到 UV 空间。
        如果 J 的奇异值大 → 该方向上 3D 位移映射到 UV 上的位移大 → UV 空间更"拉伸"
        如果 J 的奇异值小 → 该方向上 3D 位移映射到 UV 上的位移小 → UV 空间更"压缩"

        Args:
            xyz: (N, 3) 3D 位置
            eps: float, 有限差分步长
        Returns:
            jacobian: (N, 2, 3)
        """
        N = xyz.shape[0]
        geo_emb = self._get_geo_emb()

        # 构造 x/y/z 三个方向的偏移
        xyz_d = xyz.detach()
        xyz_px = xyz_d.clone(); xyz_px[:, 0] += eps
        xyz_py = xyz_d.clone(); xyz_py[:, 1] += eps
        xyz_pz = xyz_d.clone(); xyz_pz[:, 2] += eps

        # 合并为一个大 batch 一次前向
        xyz_batch = torch.cat([xyz_d, xyz_px, xyz_py, xyz_pz], dim=0)  # (4N, 3)
        uv_batch = self._normalize_uv(self.uv_net(xyz_batch, geo_emb))  # (4N, 2)

        uv_center = uv_batch[:N]       # (N, 2)
        uv_px = uv_batch[N:2*N]        # (N, 2)
        uv_py = uv_batch[2*N:3*N]      # (N, 2)
        uv_pz = uv_batch[3*N:]         # (N, 2)

        # ∂uv/∂x, ∂uv/∂y, ∂uv/∂z → 各 (N, 2)
        duv_dx = (uv_px - uv_center) / eps
        duv_dy = (uv_py - uv_center) / eps
        duv_dz = (uv_pz - uv_center) / eps

        # 组合为 (N, 2, 3)
        jac = torch.stack([duv_dx, duv_dy, duv_dz], dim=-1)
        return jac

    # ========== 属性访问 ==========

    @property
    def get_xyz(self):
        if self._stage == 1 and self._xyz_nt.numel() > 0:
            return torch.cat([self._xyz, self._xyz_nt], dim=0)
        return self._xyz

    @property
    def get_scaling(self):
        s0 = self.scaling_activation(self._scaling)
        if self._stage == 1 and self._scaling_nt.numel() > 0:
            s1 = self.scaling_activation(self._scaling_nt)
            return torch.cat([s0, s1], dim=0)
        return s0

    @property
    def get_rotation(self):
        r0 = self.rotation_activation(self._rotation)
        if self._stage == 1 and self._rotation_nt.numel() > 0:
            r1 = self.rotation_activation(self._rotation_nt)
            return torch.cat([r0, r1], dim=0)
        return r0

    @property
    def get_opacity(self):
        o0 = self.opacity_activation(self._opacity)
        if self._stage == 1 and self._opacity_nt.numel() > 0:
            o1 = self.opacity_activation(self._opacity_nt)
            return torch.cat([o0, o1], dim=0)
        return o0

    @property
    def get_texture_alpha(self):
        if self.alpha_mode == 'none':
            # No-alpha ablation: every patch sample is fully opaque.
            N = self.get_num_points
            return torch.ones(N, self.patch_size, self.patch_size, device=self._xyz.device)
        if self.alpha_mode == 'scalar':
            # Scalar-alpha ablation: one learnable opacity per surfel, broadcast
            # uniformly over the complete patch.
            return self.get_opacity.view(-1, 1, 1).expand(
                -1, self.patch_size, self.patch_size
            ).contiguous()
        a0 = self.opacity_activation(self._texture_alpha)
        if self._stage == 1 and self._texture_alpha_nt.numel() > 0:
            a1 = self.opacity_activation(self._texture_alpha_nt)
            return torch.cat([a0, a1], dim=0)
        return a0

    @property
    def get_shading_texture(self):
        """
        Per-surfel shading texture (N_total, 3, H, W)
        
        Layer 0 (texture surfels):
            _texture_shading: (N, 1, H, W) logit → sigmoid → (0,1) → expand 到 3 通道
            作为 shading 调制因子: color = shading × tex(uv) + SH
        
        Layer 1 (non-texture surfels, stage 1):
            _texture_shading_nt: (M, 3, H, W) logit → sigmoid → (0,1)
            直接作为 per-surfel RGB 颜色: color = shading_texture_sample + SH
        
        Returns:
            shading_texture: (N_total, 3, H, W) per-surfel shading/color texture
        """
        if not self.use_shading_texture:
            # Ablation: shading 恒为 1.0 → color = 1.0 × tex(uv) + SH
            N = self._xyz.shape[0]
            ones_0 = torch.ones(N, 3, self.patch_size, self.patch_size, device=self._xyz.device)
            if self._stage == 1 and self._xyz_nt.numel() > 0:
                M = self._xyz_nt.shape[0]
                # Layer 1 (non-texture): shading_texture 仍需学习（因为它代替了全局纹理）
                shading_tex_1 = torch.sigmoid(self._texture_shading_nt)  # (M, 3, H, W)
                return torch.cat([ones_0, shading_tex_1], dim=0)
            return ones_0

        shading_tex_0 = torch.sigmoid(self._texture_shading)  # (N, 1, H, W)
        shading_tex_0 = shading_tex_0.expand(-1, 3, -1, -1).contiguous()  # (N, 3, H, W)
        
        if self._stage == 1 and self._texture_shading_nt.numel() > 0:
            shading_tex_1 = torch.sigmoid(self._texture_shading_nt)  # (M, 3, H, W)
            return torch.cat([shading_tex_0, shading_tex_1], dim=0)
        return shading_tex_0

    def get_texture_surfel_range(self):
        """
        返回 texture surfel 的索引范围 [start_idx, end_idx)
        
        Stage 0: 所有 surfel 都是 texture surfel → (0, -1)
        Stage 1: 只有 Layer 0 是 texture surfel → (0, N_layer0)
        
        Texture surfels (start_idx <= id < end_idx):
            color = shading × tex(uv) + SH
        Non-texture surfels (others):
            color = shading_texture_sample + SH
        
        Returns:
            (start_idx, end_idx): tuple of int. end_idx=-1 means all surfels.
        """
        if self._stage == 1 and self._n_layer0 > 0:
            return (0, self._n_layer0)
        return (0, -1)  # Stage 0：所有 surfel 都是 texture surfel

    @property
    def get_normals(self):
        """从 rotation 四元数提取法向量（第 3 列）"""
        rotation = self.get_rotation  # (N, 4)
        # 四元数 [w, x, y, z] -> rotation matrix 的第 3 列 = 法向量
        w, x, y, z = rotation[:, 0], rotation[:, 1], rotation[:, 2], rotation[:, 3]
        nx = 2 * (x * z + w * y)
        ny = 2 * (y * z - w * x)
        nz = 1 - 2 * (x * x + y * y)
        return torch.stack([nx, ny, nz], dim=-1)

    @property
    def get_features(self):
        if self.use_color_residual:
            feats_0 = torch.cat([self._features_dc, self._features_rest], dim=1)
            if self._stage == 1 and self._features_dc_nt.numel() > 0:
                feats_1 = torch.cat([self._features_dc_nt, self._features_rest_nt], dim=1)
                return torch.cat([feats_0, feats_1], dim=0)
            return feats_0
        else:
            N = self.get_num_points
            return torch.zeros(N, 1, 3, device=self._xyz.device)

    @property
    def get_num_points(self):
        n = self._xyz.shape[0]
        if self._stage == 1 and self._xyz_nt.numel() > 0:
            n += self._xyz_nt.shape[0]
        return n

    # ========== diff-puzzle rasterizer 接口 ==========
    # 以下属性供 puzzle_gs_v3_render 使用

    @property
    def get_uvs(self):
        """
        获取每个 gaussian 的 UV 中心坐标，供 diff-puzzle rasterizer 使用。
        
        UVNet 输出范围 [-1, 1]（tanh 激活），但 CUDA 端 indexTextureLinear 
        期望 UV 在 [0, 1]：u_pixel = uv.x * TR - 0.5
        
        所以需要转换：uv_01 = (uv_tanh + 1) / 2
        
        Layer 0: 通过 UVNet 计算 UV
        Layer 1 (non-texture): UV 用 0 填充（CUDA 端不会用到它们）
        
        Returns:
            uvs: (N_total, 2) UV 坐标，范围 [0, 1]
        """
        uvs = self._get_layer0_texture_uv()  # (N, 2), range [-1, 1]
        uvs = (uvs + 1.0) * 0.5  # [-1, 1] → [0, 1]
        uvs = uvs.clamp(0.0, 1.0)
        
        if self._stage == 1 and self._xyz_nt.numel() > 0:
            # Non-texture surfels 不使用全局纹理，UV 填充为 0
            uvs_nt = torch.zeros(self._xyz_nt.shape[0], 2, device=uvs.device)
            uvs = torch.cat([uvs, uvs_nt], dim=0)
        return uvs

    @property
    def get_gradient_uvs(self):
        """
        获取 UVNet 的 Jacobian 矩阵，供 diff-puzzle rasterizer 使用。
        
        Jacobian J_tanh = ∂uv_tanh/∂xyz ∈ (N, 2, 3)，其中 uv_tanh ∈ [-1, 1]
        但 CUDA 端使用 uv_01 ∈ [0, 1]，所以需要链式法则：
            J_01 = ∂uv_01/∂xyz = ∂uv_01/∂uv_tanh · ∂uv_tanh/∂xyz = 0.5 · J_tanh
        
        展平为 (N, 6) row-major [du/dx, du/dy, du/dz, dv/dx, dv/dy, dv/dz]
        
        Layer 1: Jacobian 填充为 0（CUDA 端不会用到它们）
        
        Returns:
            gradient_uvs: (N_total, 6) 缩放后的 Jacobian
        """
        if self.use_uv_anchor:
            if self._uv_anchor_gradient.shape[0] != self._xyz.shape[0]:
                raise RuntimeError(
                    "UV anchor-gradient/Layer-0 size mismatch: "
                    f"{self._uv_anchor_gradient.shape[0]} vs {self._xyz.shape[0]}"
                )
            # Cached dq_01/dx from pinv(d(W(G(q)))/dq).
            jac = self._uv_anchor_gradient
        else:
            jac = self._compute_uv_jacobian(self._xyz)  # (N, 2, 3), detached
            jac = jac * 0.5  # [-1,1] → [0,1] 坐标变换的链式法则
        gradient_uvs = jac.reshape(-1, 6)  # (N, 6) row-major
        
        if self._stage == 1 and self._xyz_nt.numel() > 0:
            grad_uvs_nt = torch.zeros(self._xyz_nt.shape[0], 6, device=gradient_uvs.device)
            gradient_uvs = torch.cat([gradient_uvs, grad_uvs_nt], dim=0)
        return gradient_uvs

    @staticmethod
    @torch.no_grad()
    def _rasterize_uv_points(uv, colors, resolution):
        """Rasterize point colors and log-density for TensorBoard."""
        valid = torch.isfinite(uv).all(dim=-1) & (uv.abs() <= 1.0).all(dim=-1)
        uv = uv[valid]
        colors = colors[valid]
        if uv.shape[0] == 0:
            return (
                torch.zeros(3, resolution, resolution, device=colors.device),
                torch.zeros(1, resolution, resolution, device=colors.device),
            )
        pixels = ((uv + 1.0) * 0.5 * (resolution - 1)).round().long()
        linear = pixels[:, 1] * resolution + pixels[:, 0]
        color_sum = torch.zeros(resolution * resolution, 3, device=uv.device)
        density = torch.zeros(resolution * resolution, device=uv.device)
        color_sum.index_add_(0, linear, colors)
        density.index_add_(0, linear, torch.ones_like(linear, dtype=colors.dtype))
        atlas = color_sum / density.clamp_min(1.0).unsqueeze(-1)
        atlas = atlas.view(resolution, resolution, 3).permute(2, 0, 1)
        density_image = torch.log1p(density)
        density_image = density_image / density_image.max().clamp_min(1e-8)
        return atlas, density_image.view(1, resolution, resolution)

    @torch.no_grad()
    def get_tensorboard_images(self, iteration=None):
        """Atlas diagnostics shared by all cameras at a visual iteration."""
        del iteration
        resolution = int(self.cfg.get('tensorboard_uv_resolution', 512))
        xyz = self._xyz.detach()
        xyz_min = xyz.amin(dim=0)
        xyz_range = (xyz.amax(dim=0) - xyz_min).clamp_min(1e-8)
        colors = ((xyz - xyz_min) / xyz_range).clamp(0.0, 1.0)

        forward_uv = self._compute_uv_from_xyz(xyz)
        forward_atlas, forward_occupancy = self._rasterize_uv_points(
            forward_uv, colors, resolution
        )
        images = {
            'uv_domain/forward_xyz_atlas': forward_atlas,
            'uv_domain/forward_occupancy': forward_occupancy,
        }
        if self.use_uv_anchor:
            anchor_atlas, anchor_occupancy = self._rasterize_uv_points(
                self._uv_anchor, colors, resolution
            )
            border = max(1, resolution // 256)
            border_color = torch.tensor(
                [1.0, 0.65, 0.0], device=anchor_atlas.device
            ).view(3, 1, 1)
            if self.uv_anchor_space == 'base':
                anchor_atlas[:, :border, :] = border_color
                anchor_atlas[:, -border:, :] = border_color
                anchor_atlas[:, :, :border] = border_color
                anchor_atlas[:, :, -border:] = border_color
            else:
                # The learned atlas boundary is exactly G(partial square), not
                # a contour estimated from sparse point occupancy.
                axis = torch.linspace(-1.0, 1.0, resolution * 2, device=xyz.device)
                ones = torch.ones_like(axis)
                boundary_q = torch.cat(
                    [
                        torch.stack([axis, -ones], dim=-1),
                        torch.stack([ones, axis], dim=-1),
                        torch.stack([axis.flip(0), ones], dim=-1),
                        torch.stack([-ones, axis.flip(0)], dim=-1),
                    ],
                    dim=0,
                )
                boundary_uv = self._normalize_uv(self.grid_deforming(boundary_q))
                valid = torch.isfinite(boundary_uv).all(dim=-1) & (
                    boundary_uv.abs() <= 1.0
                ).all(dim=-1)
                pixels = (
                    (boundary_uv[valid] + 1.0) * 0.5 * (resolution - 1)
                ).round().long()
                boundary_rgb = border_color.view(3, 1)
                for offset_y in range(-border + 1, border):
                    for offset_x in range(-border + 1, border):
                        px = (pixels[:, 0] + offset_x).clamp(0, resolution - 1)
                        py = (pixels[:, 1] + offset_y).clamp(0, resolution - 1)
                        anchor_atlas[:, py, px] = boundary_rgb
            images['uv_domain/anchor_xyz_atlas'] = anchor_atlas
            images['uv_domain/anchor_occupancy'] = anchor_occupancy
        return images

    @property
    def get_texture(self):
        """
        获取全局 RGB 纹理，供 diff-puzzle rasterizer 使用。
        
        _global_texture_rgb 存储 logit 空间的值，通过 sigmoid 映射到 [0, 1]。
        sigmoid 保证：
        1. 输出始终在 (0, 1) 范围内
        2. 梯度永远非零，不会产生"死区"
        3. R/G/B 通道不会独立跑出范围导致彩色噪点
        
        Returns:
            texture: (TR, TR, 3) 全局纹理，值域 (0, 1)
        """
        # _global_texture_rgb: (1, 3, H, W) → squeeze → (3, H, W) → permute → (H, W, 3)
        texture = self._global_texture_rgb.squeeze(0).permute(1, 2, 0)  # (H, W, 3)
        texture = torch.sigmoid(texture)
        return texture.contiguous()

    def get_texture_alpha_with_backface_culling(self, camera, mode='hard', threshold=0.0):
        """Backface culling（支持双层）"""
        base_alpha = self.get_texture_alpha  # 已经 concat 了两层
        normals = self.get_normals
        xyz = self.get_xyz

        camera_center = camera.camera_center
        view_dirs = F.normalize(camera_center.unsqueeze(0) - xyz, dim=-1)
        dot = (normals * view_dirs).sum(dim=-1)

        if mode == 'hard':
            mask = (dot > threshold).float().view(-1, 1, 1)
            culled_alpha = base_alpha * mask
        elif mode == 'soft':
            weight = torch.clamp(dot, min=0.0).view(-1, 1, 1)
            culled_alpha = base_alpha * weight
        else:
            raise ValueError(f"Unknown mode: {mode}")

        return culled_alpha

    # ========== 训练 ==========

    def training_setup(self, optim_cfg):
        self.optim_cfg = optim_cfg

        l = [
            {'params': [self._xyz], 'lr': optim_cfg.get('position_lr', 0.00016) * self.spatial_lr_scale, 'name': 'xyz'},
            {'params': [self._scaling], 'lr': optim_cfg.get('scaling_lr', 0.005), 'name': 'scaling'},
            {'params': [self._rotation], 'lr': optim_cfg.get('rotation_lr', 0.001), 'name': 'rotation'},
            {'params': [self._opacity], 'lr': optim_cfg.get('opacity_lr', 0.05), 'name': 'opacity'},
            {'params': [self._texture_shading], 'lr': optim_cfg.get('texture_shading_lr', 0.01), 'name': 'texture_shading'},
        ]

        if self.alpha_mode == 'texture':
            l.append({
                'params': [self._texture_alpha],
                'lr': optim_cfg.get('texture_alpha_lr', 0.01),
                'name': 'texture_alpha',
            })

        if self.use_color_residual:
            l.extend([
                {'params': [self._features_dc], 'lr': optim_cfg.get('features_dc_lr', 0.0025), 'name': 'f_dc'},
                {'params': [self._features_rest], 'lr': optim_cfg.get('features_rest_lr', 0.0025 / 20.0), 'name': 'f_rest'},
            ])

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

        # Position LR scheduler (exponential decay like 2DGS)
        self.xyz_scheduler_args = get_expon_lr_func(
            lr_init=optim_cfg.get('position_lr', 0.00016) * self.spatial_lr_scale,
            lr_final=optim_cfg.get('position_lr_final', 0.0000016) * self.spatial_lr_scale,
            lr_delay_mult=optim_cfg.get('position_lr_delay_mult', 0.01),
            max_steps=optim_cfg.get('position_lr_max_steps', 30000)
        )

        # 纹理优化器
        # 注意：texture 现在直接存储 RGB 值（不经过 SH_C0 变换），
        # 梯度不再被 SH_C0≈0.282 缩放，所以学习率需要相应降低
        tex_lr = optim_cfg.get('tex_rgb_lr', 0.01)
        self.optimizer_tex = torch.optim.Adam(
            [{'params': [self._global_texture_rgb], 'lr': tex_lr, 'name': 'tex_rgb'}],
            lr=0.0, eps=1e-15
        )

        self.log.info("V3 training setup complete")

    def setup_optim(self, optim_cfg):
        self.training_setup(optim_cfg)

    def update_learning_rate(self, iteration):
        """Position LR scheduling"""
        current_lr = None
        for param_group in self.optimizer.param_groups:
            if param_group["name"].startswith("xyz"):
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                current_lr = lr
        return current_lr

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    # ========== Loss ==========

    def in_range(self, cur_iter, iter_range):
        if iter_range is None or len(iter_range) == 0:
            return False
        if len(iter_range) == 1:
            return cur_iter >= iter_range[0]
        start, end = iter_range[0], iter_range[1]
        if end is None:
            return cur_iter >= start
        return start <= cur_iter < end

    def compute_loss(self, cur_iter, total_iter, viewpoint, render, loss_cfg):
        """计算损失"""
        # 检查阶段转换
        self.check_stage_transition(cur_iter)
        
        # LR scheduling
        self.update_learning_rate(cur_iter)

        # SH upgrade
        if cur_iter % 1000 == 0:
            self.oneupSHdegree()

        # 检查分解渲染需求
        lambda_no_sh = getattr(loss_cfg, 'lambda_no_sh', 0.0)
        no_sh_range = getattr(loss_cfg, 'no_sh_range', [0, None])
        lambda_chromaticity = getattr(loss_cfg, 'lambda_chromaticity', 0.0)
        chroma_range = getattr(loss_cfg, 'chroma_range', [0, None])
        lambda_shading_lum = getattr(loss_cfg, 'lambda_shading_lum', 0.0)
        shading_lum_range = getattr(loss_cfg, 'shading_lum_range', [0, None])

        # no_sh loss 使用 rgb_shaded（shading × tex，无 SH 残差）
        # 约束 shading × 纹理 能重建图像，SH 残差只做微调
        need_rgb_only = (
            (lambda_chromaticity > 0 and self.in_range(cur_iter, chroma_range))
        )
        need_rgb_shaded = (
            (lambda_shading_lum > 0 and self.in_range(cur_iter, shading_lum_range)) or
            (lambda_no_sh > 0 and self.use_color_residual and self.in_range(cur_iter, no_sh_range))
        )

        lambda_dssim = getattr(loss_cfg, 'lambda_dssim', 0.2)

        # 渲染
        render_pkg = render(
            viewpoint_camera=viewpoint,
            gaussians=self,
            render_rgb_only=need_rgb_only,
            render_rgb_shaded=need_rgb_shaded,
            render_shading_vis=False,
        )

        image = render_pkg["render"]
        depth = render_pkg["depth"]
        alpha = render_pkg["alpha"]
        viewspace_point_tensor = render_pkg["viewspace_points"]
        visibility_filter = render_pkg["visibility_filter"]
        radii = render_pkg["radii"]

        # Ground truth
        gt_image = viewpoint.original_image.cuda()
        H, W = gt_image.shape[1], gt_image.shape[2]
        gt_alpha = viewpoint.alpha_mask.cuda() if viewpoint.alpha_mask is not None else torch.ones((1, H, W)).float().cuda()

        loss = 0
        loss_stats = {}

        # RGB 损失
        Ll1 = l1_loss(image, gt_image)
        Lssim = 1.0 - ssim_loss(image, gt_image)
        loss = (1 - lambda_dssim) * Ll1 + lambda_dssim * Lssim
        loss_stats.update(Ll1=Ll1, Lssim=Lssim)

        # Depth distortion loss
        lambda_dist = getattr(loss_cfg, 'lambda_dist', 0.0)
        dist_start_iter = getattr(loss_cfg, 'dist_start_iter', 3000)
        if lambda_dist > 0 and cur_iter > dist_start_iter:
            rend_dist = render_pkg.get("rend_dist", None)
            if rend_dist is not None:
                dist_loss = lambda_dist * rend_dist.mean()
                loss += dist_loss
                loss_stats['dist_loss'] = dist_loss

        # Normal consistency loss
        lambda_normal = getattr(loss_cfg, 'lambda_normal', 0.0)
        normal_start_iter = getattr(loss_cfg, 'normal_start_iter', 7000)
        if lambda_normal > 0 and cur_iter > normal_start_iter:
            rend_normal = render_pkg.get("rend_normal", None)
            surf_normal = render_pkg.get("surf_normal", None)
            if rend_normal is not None and surf_normal is not None:
                normal_error = (1 - (rend_normal * surf_normal).sum(dim=0))[None]
                normal_loss = lambda_normal * normal_error.mean()
                loss += normal_loss
                loss_stats['normal_loss'] = normal_loss

        # Alpha loss
        if hasattr(loss_cfg, 'lambda_alpha') and loss_cfg.lambda_alpha:
            if self.in_range(cur_iter, getattr(loss_cfg, 'alpha_range', [0, None])):
                alpha_loss_type = getattr(loss_cfg, 'alpha_loss_type', 'l1')
                if alpha_loss_type == 'bce':
                    gt_alpha_clamped = gt_alpha.clamp(1e-6, 1-1e-6)
                    Lalpha = F.binary_cross_entropy(alpha.clamp(1e-6, 1-1e-6), gt_alpha_clamped)
                elif alpha_loss_type == 'mse':
                    Lalpha = F.mse_loss(alpha, gt_alpha)
                else:
                    Lalpha = l1_loss(alpha, gt_alpha)
                loss += loss_cfg.lambda_alpha * Lalpha
                loss_stats['Lalpha'] = Lalpha

        # Alpha gaussian regularization
        lambda_alpha_gaussian = getattr(loss_cfg, 'lambda_alpha_gaussian', 0.0)
        alpha_gaussian_range = getattr(loss_cfg, 'alpha_gaussian_range', [0, None])
        if lambda_alpha_gaussian > 0 and self.in_range(cur_iter, alpha_gaussian_range):
            impact = render_pkg.get("impact", None)
            if impact is not None and visibility_filter.any():
                max_impact = getattr(loss_cfg, 'max_impact_threshold', 0.1)
                weights = max_impact - torch.clamp(impact[visibility_filter], 0, max_impact)
                current_alpha = self.get_texture_alpha[visibility_filter]
                initial_alpha = self._texture_alpha_init.unsqueeze(0)
                alpha_diff = torch.abs((current_alpha - initial_alpha).mean(dim=[1, 2]))
                alpha_gaussian_reg = (alpha_diff * weights).mean()
                loss += lambda_alpha_gaussian * alpha_gaussian_reg
                loss_stats['alpha_gaussian_reg'] = alpha_gaussian_reg

        # No-SH Loss：约束 rgb_shaded（shading × tex，无 SH）接近 GT
        # 迫使 shading × 纹理 本身就能重建图像，SH 残差只做微调
        if need_rgb_shaded and lambda_no_sh > 0 and self.in_range(cur_iter, no_sh_range):
            image_no_sh = render_pkg.get("rgb_shaded", None)
            if image_no_sh is not None:
                Ll1_no_sh = l1_loss(image_no_sh, gt_image)
                Lssim_no_sh = 1.0 - ssim_loss(image_no_sh, gt_image)
                loss_no_sh = ((1 - lambda_dssim) * Ll1_no_sh + lambda_dssim * Lssim_no_sh) * lambda_no_sh
                loss += loss_no_sh
                loss_stats['Ll1_no_sh'] = Ll1_no_sh

        # Chromaticity loss
        if lambda_chromaticity > 0 and self.in_range(cur_iter, chroma_range):
            rgb_only = render_pkg.get("rgb_only", None)
            if rgb_only is not None:
                eps = 1e-6
                gt_lum = gt_image.sum(dim=0, keepdim=True).clamp(min=eps)
                pred_lum = rgb_only.sum(dim=0, keepdim=True).clamp(min=eps)
                gt_chroma = gt_image / gt_lum
                pred_chroma = rgb_only / pred_lum
                fg_mask = (gt_alpha > 0.5).float() * (gt_lum > 0.1).float()
                Lchroma = ((pred_chroma - gt_chroma).abs() * fg_mask).sum() / (fg_mask.sum() + eps)
                loss += lambda_chromaticity * Lchroma
                loss_stats['Lchroma'] = Lchroma

        # Shading luminance loss
        if lambda_shading_lum > 0 and self.in_range(cur_iter, shading_lum_range):
            rgb_shaded = render_pkg.get("rgb_shaded", None)
            if rgb_shaded is not None:
                eps = 1e-6
                gt_lum = gt_image.mean(dim=0, keepdim=True)
                shaded_lum = rgb_shaded.mean(dim=0, keepdim=True)
                fg_mask = (gt_alpha > 0.5).float()
                Lshading_lum = ((shaded_lum - gt_lum).abs() * fg_mask).sum() / (fg_mask.sum() + eps)
                loss += lambda_shading_lum * Lshading_lum
                loss_stats['Lshading_lum'] = Lshading_lum

        # Shading mean regularization
        # 约束 shading 的整体均值趋向 0.5，消除 shading-texture ambiguity：
        #   训练公式 color = shading * tex(uv) + spec_rgb
        #   shading 通过 sigmoid 激活，初始 sigmoid(0) = 0.5
        #   约束 mean(sigmoid(shading)) → 0.5 使纹理学到真正的 albedo
        lambda_shading_mean = getattr(loss_cfg, 'lambda_shading_mean', 0.0)
        shading_mean_range = getattr(loss_cfg, 'shading_mean_range', [0, None])
        if lambda_shading_mean > 0 and self.use_shading_texture and self.in_range(cur_iter, shading_mean_range):
            shading_vals = torch.sigmoid(self._texture_shading)  # (N, 1, H, W)
            shading_mean_val = shading_vals.mean()
            Lshading_mean = lambda_shading_mean * (shading_mean_val - 0.5) ** 2
            loss += Lshading_mean
            loss_stats['Lshading_mean'] = Lshading_mean

        loss_stats['total_loss'] = loss
        loss.backward()

        extra_info = {
            'viewspace_point_tensor': viewspace_point_tensor,
            'visibility_filter': visibility_filter,
            'radii': radii,
            'impact': render_pkg.get('impact', None),
        }

        return loss, loss_stats, extra_info

    @torch.no_grad()
    def optimize_step(self, cur_iter, total_iter, train_cfg, extra_info):
        """优化步骤"""
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

        self.optimizer_tex.step()
        self.optimizer_tex.zero_grad(set_to_none=True)

        # 检查是否需要冻结全局纹理
        self._check_texture_freeze(cur_iter)

        # 自适应控制
        adaptive_stats = None
        if getattr(train_cfg, 'enable_adaptive_control', False):
            adaptive_stats = self.adaptive_control(cur_iter, train_cfg, extra_info)

        return adaptive_stats

    def _check_texture_freeze(self, cur_iter):
        """
        检查是否需要在 Stage 0 内提前冻结全局纹理
        
        由 model_cfg.texture_freeze_iter 控制。
        当 cur_iter == texture_freeze_iter 时，冻结 _global_texture_rgb 并
        将 optimizer_tex 替换为 dummy，后续步骤不再更新全局纹理。
        
        注意：Stage 1 转换时也会冻结全局纹理，此功能允许在 Stage 0 内更早冻结。
        """
        if self._stage != 0:
            return
        if not self._global_texture_rgb.requires_grad:
            return  # 已经冻结
        
        freeze_iter = getattr(self.cfg, 'texture_freeze_iter', -1)
        if not isinstance(freeze_iter, int) or freeze_iter <= 0:
            return
        if cur_iter != freeze_iter:
            return
        
        self._global_texture_rgb.requires_grad_(False)
        self.optimizer_tex = torch.optim.Adam(
            [{'params': [torch.zeros(1, device='cuda', requires_grad=True)], 'lr': 0.0, 'name': 'dummy'}],
            lr=0.0, eps=1e-15
        )
        self.log.info(f"[Iter {cur_iter}] Global texture FROZEN (texture_freeze_iter={freeze_iter})")

    def visual_step(self, cur_iter, total_iter, viewpoint, render):
        """
        可视化步骤 - 返回多种可视化结果
        
        包括：
        - 原始渲染图像、深度图、alpha 图、法向量图
        - 纹理图
        - 分解渲染：rgb_only, rgb_shaded, shading_vis, residual
        - 棋盘格编辑后的纹理和渲染（用于验证纹理编辑是否正常传播）
        """
        render_pkg = render(
            viewpoint_camera=viewpoint,
            gaussians=self
        )

        texture_map = self.get_texture_map()

        rgb_only = render_pkg.get('rgb_only', None)
        rgb_shaded = render_pkg.get('rgb_shaded', None)
        shading_vis = render_pkg.get('shading_vis', None)
        residual_vis = render_pkg.get('residual_vis', None)

        if rgb_only is None:
            rgb_only = torch.zeros_like(render_pkg['render'])
        if rgb_shaded is None:
            rgb_shaded = torch.zeros_like(render_pkg['render'])
        if shading_vis is None:
            shading_vis = torch.ones_like(render_pkg['render']) * 0.5
        if residual_vis is None:
            residual_vis = torch.ones_like(render_pkg['render']) * 0.5

        # === 棋盘格纹理编辑可视化 ===
        try:
            edited_texture = self.generate_chessboard_texture(
                num_cells=24,
                color1=(1.0, 1.0, 1.0),  # 白色
                color2=(1.0, 0.0, 0.0)   # 红色
            )
            
            edited_result = self.render_with_edited_texture(viewpoint, render, edited_texture)
            edited_render = edited_result['image']
            # edited_texture 是 [0, 1] 颜色空间，直接可视化
            edited_texture_vis = edited_texture.squeeze(0).clamp(0.0, 1.0)  # (3, H, W)
            
            # 渲染差异（放大显示）
            render_diff = (edited_render - render_pkg['render']).abs() * 5
            render_diff = render_diff.clamp(0, 1)
            
        except Exception as e:
            edited_render = torch.zeros_like(render_pkg['render'])
            edited_texture_vis = texture_map.clone()
            render_diff = torch.zeros_like(render_pkg['render'])

        result = {
            # 基础渲染输出
            'image': render_pkg['render'],
            'depth': render_pkg['depth'],
            'alpha': render_pkg['alpha'],
            'norm': render_pkg.get('normal', torch.zeros_like(render_pkg['render'])),
            'texture_map': texture_map,
            # 分解渲染输出
            'rgb_only': rgb_only,
            'rgb_shaded': rgb_shaded,
            'shading_vis': shading_vis,
            'residual_vis': residual_vis,
            # 纹理编辑测试
            'edited_texture': edited_texture_vis,
            'edited_render': edited_render,
            'render_diff': render_diff,
        }

        # === 双层分离渲染可视化（Stage 1 only）===
        # 分别渲染 Layer 0 (texture surfels) 和 Layer 1 (non-texture surfels)
        # 用于观察 Layer 1 学到的渲染残差
        if self._stage == 1:
            try:
                # 从 render partial 提取 cfg 和 bg_color
                render_cfg = render.keywords.get('cfg', None)
                bg_color = render.keywords.get('bg_color', None)
                if render_cfg is not None and bg_color is not None:
                    # Layer 1 (non-texture surfels) only
                    layer1_render = puzzle_gs_v3_render_layer(
                        viewpoint_camera=viewpoint,
                        gaussians=self,
                        cfg=render_cfg,
                        bg_color=bg_color,
                        layer='nt',
                    )
                    if layer1_render is not None:
                        result['layer1_nt_only'] = layer1_render.clamp(0.0, 1.0)
                        # Layer 1 与完整渲染的差异
                        diff_nt = (render_pkg['render'] - layer1_render).abs() * 3
                        result['layer1_nt_diff'] = diff_nt.clamp(0.0, 1.0)

                    # Layer 0 (texture surfels) only
                    layer0_render = puzzle_gs_v3_render_layer(
                        viewpoint_camera=viewpoint,
                        gaussians=self,
                        cfg=render_cfg,
                        bg_color=bg_color,
                        layer='tex',
                    )
                    if layer0_render is not None:
                        result['layer0_tex_only'] = layer0_render.clamp(0.0, 1.0)
            except Exception as e:
                self.log.warning(f"Layer-only render failed: {e}")

        return result

    def get_texture_map(self):
        """
        获取全局纹理图用于可视化。
        
        _global_texture_rgb 存储 logit 值，通过 sigmoid 映射到 (0, 1)。
        
        Returns:
            texture_map: (3, H, W) 纹理图，值域 (0, 1)
        """
        texture_rgb = self._global_texture_rgb.squeeze(0)  # (3, H, W)
        return torch.sigmoid(texture_rgb).detach()

    def set_texture_map(self, new_texture):
        """
        设置新的纹理图（接受 [0, 1] 的颜色值，转换为 logit 空间存储）
        
        Args:
            new_texture: (3, H, W) 或 (1, 3, H, W) RGB 纹理值 [0, 1]
        """
        if new_texture.dim() == 4:
            new_texture = new_texture.squeeze(0)
        # 将 [0, 1] 颜色值转换为 logit 空间: sigmoid^-1(x) = log(x / (1-x))
        new_texture = new_texture.clamp(1e-6, 1 - 1e-6).to(self._global_texture_rgb.device)
        self._global_texture_rgb.data[0] = torch.log(new_texture / (1 - new_texture))

    # ========== 纹理编辑与可视化 ==========

    def generate_chessboard_texture(self, num_cells=24, color1=(1.0, 1.0, 1.0), color2=(1.0, 0.0, 0.0)):
        """
        生成棋盘格纹理用于纹理编辑可视化
        
        Args:
            num_cells: 每条边上的格子数
            color1: 第一种颜色 RGB [0, 1]
            color2: 第二种颜色 RGB [0, 1]
            
        Returns:
            chessboard_texture: (1, 3, H, W) 棋盘格 RGB 纹理（颜色值 [0, 1]）
        """
        H, W = self.global_texture_size, self.global_texture_size
        device = self._global_texture_rgb.device
        
        cell_size = H / num_cells
        
        y = torch.arange(H, device=device)
        x = torch.arange(W, device=device)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        
        cell_x = (xx / cell_size).long()
        cell_y = (yy / cell_size).long()
        pattern = (cell_x + cell_y) % 2  # 0 或 1
        
        texture = torch.zeros(H, W, 3, device=device)
        color1_tensor = torch.tensor(color1, device=device)
        color2_tensor = torch.tensor(color2, device=device)
        
        for c in range(3):
            texture[:, :, c] = torch.where(pattern == 0, color1_tensor[c], color2_tensor[c])
        
        # 返回 [0, 1] 颜色值，render_with_edited_texture 会通过 set_texture_map 转为 logit 空间
        texture = texture.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
        
        return texture

    def render_with_edited_texture(self, viewpoint, render, edited_texture=None):
        """
        使用编辑后的纹理进行渲染（不改变原始纹理）
        
        Args:
            viewpoint: 相机视角
            render: 渲染函数
            edited_texture: (1, 3, H, W) 编辑后的 RGB 纹理（颜色值 [0, 1]），
                          如果为 None 则使用当前纹理
            
        Returns:
            dict: 包含 'image', 'depth', 'alpha'
        """
        if edited_texture is not None:
            # 临时替换纹理（保存 logit 空间原始值）
            original_texture = self._global_texture_rgb.data.clone()
            # 通过 set_texture_map 将 [0,1] 颜色值转换为 logit 空间
            self.set_texture_map(edited_texture)
            
            # 渲染
            render_pkg = render(
                viewpoint_camera=viewpoint,
                gaussians=self
            )
            
            # 恢复原始纹理
            self._global_texture_rgb.data.copy_(original_texture)
        else:
            render_pkg = render(
                viewpoint_camera=viewpoint,
                gaussians=self
            )
        
        return {
            'image': render_pkg['render'],
            'depth': render_pkg['depth'],
            'alpha': render_pkg['alpha'],
        }

    # ========== 保存和加载 ==========

    def state_dict(self):
        state = {
            'params': (
                self._xyz,
                self._scaling,
                self._rotation,
                self._opacity,
                self._texture_alpha,
                self._global_texture_rgb,
            ),
            'texture_shading': self._texture_shading,
            'sh_params': (
                self._features_dc,
                self._features_rest,
            ),
            'sh_degree': (
                self.active_sh_degree,
                self.max_sh_degree,
            ),
            'net_state': (
                self.uv_net.state_dict(),
                self.inv_uv_net.state_dict() if self.inv_uv_net is not None else {},
                self.geo_emb.state_dict(),
            ),
            'grid_deforming': (
                self.grid_deforming.state_dict() if self.grid_deforming is not None else None
            ),
            'uv_normalization': (
                self._uv_normalization_center.detach(),
                self._uv_normalization_radius.detach(),
            ),
            'uv_anchor': self._uv_anchor.detach(),
            'uv_anchor_gradient': self._uv_anchor_gradient.detach(),
            'optimizer': self.optimizer.state_dict() if self.optimizer else None,
            'optimizer_tex': self.optimizer_tex.state_dict() if self.optimizer_tex else None,
            # 双层训练状态
            'stage': self._stage,
            'n_layer0': self._n_layer0,
        }
        # Layer 1 参数（仅在 stage 1 时有数据）
        if self._stage == 1 and self._xyz_nt.numel() > 0:
            state['layer1_params'] = (
                self._xyz_nt,
                self._scaling_nt,
                self._rotation_nt,
                self._opacity_nt,
                self._texture_alpha_nt,
            )
            state['layer1_shading'] = self._texture_shading_nt
            state['layer1_sh'] = (
                self._features_dc_nt,
                self._features_rest_nt,
            )
        return state

    def load_state_dict(self, state_dict, optim_cfg=None):
        (
            self._xyz,
            self._scaling,
            self._rotation,
            self._opacity,
            self._texture_alpha,
            global_texture,
        ) = state_dict['params']

        self._xyz = nn.Parameter(self._xyz)
        self._scaling = nn.Parameter(self._scaling)
        self._rotation = nn.Parameter(self._rotation)
        self._opacity = nn.Parameter(self._opacity)
        self._texture_alpha = nn.Parameter(self._texture_alpha)

        if global_texture.shape[1] == 3:
            # 检测是否为旧版 clamp 模型保存的直接颜色值（值域 [0,1]）
            # 新版 sigmoid 模型存储 logit 空间值，通常范围远超 [0,1]
            if global_texture.min() >= 0 and global_texture.max() <= 1:
                # Legacy checkpoint: 将 [0,1] 颜色值转换为 logit 空间
                self.log.info("load_state_dict: 检测到旧版直接颜色值纹理，转换为 logit 空间")
                global_texture = global_texture.clamp(1e-6, 1 - 1e-6)
                global_texture = torch.log(global_texture / (1 - global_texture))
            self._global_texture_rgb = nn.Parameter(global_texture)
        else:
            H, W = global_texture.shape[2], global_texture.shape[3]
            sh0_rgb = global_texture[0, :3]
            rgb = sh0_rgb * C0 + 0.5
            rgb = rgb.clamp(1e-6, 1 - 1e-6)
            # SH → RGB → logit 空间
            logit_rgb = torch.log(rgb / (1 - rgb))
            self._global_texture_rgb = nn.Parameter(logit_rgb.unsqueeze(0))

        # Shading texture — 统一转为 (N, 1, H, W) 灰度存储
        if 'texture_shading' in state_dict:
            loaded_shading = state_dict['texture_shading']
            if loaded_shading.dim() == 3:
                # Legacy format (N, H, W) -> (N, 1, H, W)
                loaded_shading = loaded_shading.unsqueeze(1)
            elif loaded_shading.shape[1] == 3:
                # Legacy format (N, 3, H, W) -> 取均值转为 (N, 1, H, W)
                loaded_shading = loaded_shading.mean(dim=1, keepdim=True)
            # 检测是否为旧版直接颜色值（值域 [0,1]）
            # 新版 sigmoid 模型存储 logit 空间值
            if loaded_shading.min() >= 0 and loaded_shading.max() <= 1:
                self.log.info("load_state_dict: 检测到旧版直接颜色值 shading，转换为 logit 空间")
                loaded_shading = loaded_shading.clamp(1e-6, 1 - 1e-6)
                loaded_shading = torch.log(loaded_shading / (1 - loaded_shading))
            self._texture_shading = nn.Parameter(loaded_shading)
        else:
            num_points = self._xyz.shape[0]
            self._texture_shading = nn.Parameter(
                torch.zeros(num_points, 1, self.patch_size, self.patch_size, device='cuda')
            )

        # SH
        if 'sh_params' in state_dict:
            self._features_dc, self._features_rest = state_dict['sh_params']
            self._features_dc = nn.Parameter(self._features_dc)
            self._features_rest = nn.Parameter(self._features_rest)
        else:
            num_points = self._xyz.shape[0]
            self._features_dc = nn.Parameter(torch.zeros(num_points, 1, 3, device='cuda'))
            self._features_rest = nn.Parameter(torch.zeros(num_points, 0, 3, device='cuda'))

        if 'sh_degree' in state_dict:
            self.active_sh_degree, self.max_sh_degree = state_dict['sh_degree']

        # Networks
        uv_net_state, inv_uv_net_state, geo_emb_state = state_dict['net_state']
        self.uv_net.load_state_dict(uv_net_state)
        self.geo_emb.load_state_dict(geo_emb_state)
        if self.inv_uv_net is not None and inv_uv_net_state:
            self.inv_uv_net.load_state_dict(inv_uv_net_state)
        if self.grid_deforming is not None:
            grid_state = state_dict.get('grid_deforming')
            if not grid_state:
                raise KeyError(
                    "FAM PuzzleGS checkpoint is missing its frozen grid_deforming state"
                )
            self.grid_deforming.load_state_dict(grid_state)

        normalization_state = state_dict.get('uv_normalization')
        if normalization_state is not None:
            center, radius = normalization_state
            self._uv_normalization_center.copy_(center.to(self._uv_normalization_center))
            self._uv_normalization_radius.copy_(radius.to(self._uv_normalization_radius))
        elif self.normalize_uv_for_texture:
            # Compatibility for an early FAM PuzzleGS checkpoint that did not
            # persist normalization parameters.
            self._initialize_uv_normalization()

        if self.use_uv_anchor:
            if 'uv_anchor' not in state_dict or 'uv_anchor_gradient' not in state_dict:
                raise KeyError(
                    "UV-locked PuzzleGS checkpoint is missing uv_anchor state"
                )
            self._uv_anchor = state_dict['uv_anchor'].to(
                device=self._xyz.device, dtype=self._xyz.dtype
            ).detach()
            self._uv_anchor_gradient = state_dict['uv_anchor_gradient'].to(
                device=self._xyz.device, dtype=self._xyz.dtype
            ).detach()
            if self._uv_anchor.shape[0] != self._xyz.shape[0]:
                raise ValueError(
                    "Loaded UV anchors do not match Layer-0 points: "
                    f"{self._uv_anchor.shape[0]} vs {self._xyz.shape[0]}"
                )

        # Freeze networks
        for param in self.uv_net.parameters():
            param.requires_grad = False
        for param in self.geo_emb.parameters():
            param.requires_grad = False
        if self.inv_uv_net is not None:
            for param in self.inv_uv_net.parameters():
                param.requires_grad = False
        if self.grid_deforming is not None:
            for param in self.grid_deforming.parameters():
                param.requires_grad = False

        # Optimizer
        if optim_cfg is not None:
            self.training_setup(optim_cfg)
            if state_dict.get('optimizer'):
                try:
                    self.optimizer.load_state_dict(state_dict['optimizer'])
                except Exception as e:
                    self.log.warning(f"Failed to load optimizer state: {e}")
            if state_dict.get('optimizer_tex'):
                try:
                    self.optimizer_tex.load_state_dict(state_dict['optimizer_tex'])
                except Exception as e:
                    self.log.warning(f"Failed to load optimizer_tex state: {e}")

        # ========== 双层训练状态恢复 ==========
        self._stage = state_dict.get('stage', 0)
        self._n_layer0 = state_dict.get('n_layer0', 0)

        if self._stage == 1 and 'layer1_params' in state_dict:
            (
                self._xyz_nt,
                self._scaling_nt,
                self._rotation_nt,
                self._opacity_nt,
                self._texture_alpha_nt,
            ) = state_dict['layer1_params']
            self._xyz_nt = nn.Parameter(self._xyz_nt)
            self._scaling_nt = nn.Parameter(self._scaling_nt)
            self._rotation_nt = nn.Parameter(self._rotation_nt)
            self._opacity_nt = nn.Parameter(self._opacity_nt)
            self._texture_alpha_nt = nn.Parameter(self._texture_alpha_nt)

            if 'layer1_shading' in state_dict:
                self._texture_shading_nt = nn.Parameter(state_dict['layer1_shading'])
            else:
                M = self._xyz_nt.shape[0]
                self._texture_shading_nt = nn.Parameter(
                    torch.zeros(M, 3, self.patch_size, self.patch_size, device='cuda')
                )

            if 'layer1_sh' in state_dict:
                self._features_dc_nt, self._features_rest_nt = state_dict['layer1_sh']
                self._features_dc_nt = nn.Parameter(self._features_dc_nt)
                self._features_rest_nt = nn.Parameter(self._features_rest_nt)
            else:
                M = self._xyz_nt.shape[0]
                self._features_dc_nt = nn.Parameter(torch.zeros(M, 1, 3, device='cuda'))
                num_sh_rest = (self.max_sh_degree + 1) ** 2 - 1
                self._features_rest_nt = nn.Parameter(torch.zeros(M, max(num_sh_rest, 0), 3, device='cuda'))

            if self.stage1_freeze_layer0:
                self._xyz.requires_grad_(False)
                self._scaling.requires_grad_(False)
                self._rotation.requires_grad_(False)
                self._opacity.requires_grad_(False)
                self._texture_alpha.requires_grad_(False)
                self._texture_shading.requires_grad_(False)
                self._features_dc.requires_grad_(False)
                self._features_rest.requires_grad_(False)
                self._global_texture_rgb.requires_grad_(False)
            else:
                self._xyz.requires_grad_(True)
                self._scaling.requires_grad_(True)
                self._rotation.requires_grad_(True)
                self._opacity.requires_grad_(True)
                self._texture_alpha.requires_grad_(self.alpha_mode == 'texture')
                self._texture_shading.requires_grad_(True)
                self._features_dc.requires_grad_(self.use_color_residual)
                self._features_rest.requires_grad_(self.use_color_residual)
                self._global_texture_rgb.requires_grad_(True)

            # 重建 Stage 1 优化器
            if optim_cfg is not None:
                self._setup_stage1_optimizer()

            self.log.info(f"Loaded stage 1 checkpoint: Layer 0={self._n_layer0}, Layer 1={self._xyz_nt.shape[0]}")

    def save_point_cloud(self, path):
        xyz = self.get_xyz.detach().cpu().numpy()
        np.save(path.replace('.ply', '.npy'), xyz)
        self.log.info(f"Saved {len(xyz)} points to {path}")

    # ========== 自适应控制（基于 2DGS 风格）==========

    def _get_patch_importance(self):
        if self.alpha_mode == 'scalar':
            if self._stage == 1:
                return self.opacity_activation(self._opacity_nt).squeeze(-1)
            return self.opacity_activation(self._opacity).squeeze(-1)
        if self._stage == 1:
            N_nt = self._texture_alpha_nt.shape[0]
            importance = self.opacity_activation(self._texture_alpha_nt).view(N_nt, -1).mean(dim=1)
        else:
            N = self._xyz.shape[0]
            importance = self.get_texture_alpha[:N].view(N, -1).mean(dim=1)
        return importance

    def _identify_dead_patches(self, dead_threshold=0.005):
        importance = self._get_patch_importance()
        return importance < dead_threshold

    def relocate_patches(self, dead_mask):
        """将死亡 patch 重新定位到活跃 patch 位置（带扰动）"""
        if dead_mask.sum() == 0:
            return

        alive_mask = ~dead_mask
        dead_indices = dead_mask.nonzero(as_tuple=True)[0]
        alive_indices = alive_mask.nonzero(as_tuple=True)[0]

        if alive_indices.shape[0] <= 0:
            return

        num_dead = dead_indices.shape[0]

        # 基于重要性采样
        importance = self._get_patch_importance()
        probs = importance[alive_indices]
        probs = probs / (probs.sum() + 1e-8)
        sampled_idx = torch.multinomial(probs, num_dead, replacement=True)
        reinit_idx = alive_indices[sampled_idx]

        if self._stage == 1:
            # Stage 1: 操作 Layer 1 参数
            self._xyz_nt.data[dead_indices] = self._xyz_nt.data[reinit_idx] + (torch.rand_like(self._xyz_nt.data[dead_indices]) - 0.5) * 0.01
            self._scaling_nt.data[dead_indices] = self._scaling_nt.data[reinit_idx]
            self._rotation_nt.data[dead_indices] = self._rotation_nt.data[reinit_idx]
            self._opacity_nt.data[dead_indices] = self._opacity_nt.data[reinit_idx]
            self._texture_alpha_nt.data[dead_indices] = self._texture_alpha_nt.data[reinit_idx]
            self._texture_shading_nt.data[dead_indices] = self._texture_shading_nt.data[reinit_idx]
            self._features_dc_nt.data[dead_indices] = self._features_dc_nt.data[reinit_idx]
            self._features_rest_nt.data[dead_indices] = self._features_rest_nt.data[reinit_idx]
        else:
            # Stage 0: 操作 Layer 0 参数
            self._xyz.data[dead_indices] = self._xyz.data[reinit_idx] + (torch.rand_like(self._xyz.data[dead_indices]) - 0.5) * 0.01
            self._scaling.data[dead_indices] = self._scaling.data[reinit_idx]
            self._rotation.data[dead_indices] = self._rotation.data[reinit_idx]
            self._opacity.data[dead_indices] = self._opacity.data[reinit_idx]
            self._texture_alpha.data[dead_indices] = self._texture_alpha.data[reinit_idx]
            self._texture_shading.data[dead_indices] = self._texture_shading.data[reinit_idx]
            self._features_dc.data[dead_indices] = self._features_dc.data[reinit_idx]
            self._features_rest.data[dead_indices] = self._features_rest.data[reinit_idx]
            if self.use_uv_anchor:
                # Relocation changes the patch identity.  Move its canonical
                # coordinate and local chart differential with the donor.
                self._uv_anchor[dead_indices] = self._uv_anchor[reinit_idx]
                self._uv_anchor_gradient[dead_indices] = self._uv_anchor_gradient[reinit_idx]

        # 重置优化器状态
        self._reset_optimizer_state(dead_indices)

        self.log.info(f"Relocated {num_dead} dead patches (stage={self._stage})")

    def add_new_patches(self, cap_max):
        """添加新 patch"""
        if self._stage == 1:
            return self._add_new_patches_nt(cap_max)
        
        current_num = self._xyz.shape[0]
        target_num = min(cap_max, int(1.05 * current_num))
        num_to_add = max(0, target_num - current_num)

        if num_to_add <= 0:
            return 0

        importance = self._get_patch_importance()
        probs = importance / (importance.sum() + 1e-8)
        add_idx = torch.multinomial(probs, num_to_add, replacement=True)

        # 新参数
        new_xyz = self._xyz.data[add_idx] + (torch.rand(num_to_add, 3, device='cuda') - 0.5) * 0.01
        new_scaling = self._scaling.data[add_idx].clone()
        new_rotation = self._rotation.data[add_idx].clone()
        new_opacity = self._opacity.data[add_idx].clone()

        # Alpha 调整
        old_alpha = self.opacity_activation(self._texture_alpha[add_idx])
        new_alpha = 1.0 - torch.pow(1.0 - old_alpha, 0.5)
        new_texture_alpha = self.inverse_opacity_activation(new_alpha)

        if self.alpha_mode == 'scalar':
            old_opacity = self.opacity_activation(self._opacity[add_idx])
            split_opacity = 1.0 - torch.pow(1.0 - old_opacity, 0.5)
            new_opacity = self.inverse_opacity_activation(split_opacity)

        new_texture_shading = self._texture_shading.data[add_idx].clone()
        new_features_dc = self._features_dc.data[add_idx].clone()
        new_features_rest = self._features_rest.data[add_idx].clone()
        new_uv_anchor = self._uv_anchor[add_idx].clone() if self.use_uv_anchor else None
        new_uv_anchor_gradient = (
            self._uv_anchor_gradient[add_idx].clone() if self.use_uv_anchor else None
        )

        # 更新源 patch
        unique_idx = torch.unique(add_idx)
        self._texture_alpha.data[unique_idx] = self.inverse_opacity_activation(
            1.0 - torch.pow(1.0 - self.opacity_activation(self._texture_alpha[unique_idx]), 0.5)
        )
        if self.alpha_mode == 'scalar':
            self._opacity.data[unique_idx] = self.inverse_opacity_activation(
                1.0 - torch.pow(1.0 - self.opacity_activation(self._opacity[unique_idx]), 0.5)
            )

        # 追加
        self._append_patches(
            new_xyz, new_scaling, new_rotation, new_opacity,
            new_texture_alpha,
            new_texture_shading, new_features_dc, new_features_rest,
            new_uv_anchor, new_uv_anchor_gradient,
        )

        self.log.info(f"Added {num_to_add} patches, total: {self._xyz.shape[0]}")
        return num_to_add

    def _add_new_patches_nt(self, cap_max):
        """Stage 1: 添加新的 non-texture patch"""
        current_num = self._xyz_nt.shape[0]
        target_num = min(cap_max, int(1.05 * current_num))
        num_to_add = max(0, target_num - current_num)

        if num_to_add <= 0:
            return 0

        importance = self._get_patch_importance()
        probs = importance / (importance.sum() + 1e-8)
        add_idx = torch.multinomial(probs, num_to_add, replacement=True)

        new_xyz = self._xyz_nt.data[add_idx] + (torch.rand(num_to_add, 3, device='cuda') - 0.5) * 0.01
        new_scaling = self._scaling_nt.data[add_idx].clone()
        new_rotation = self._rotation_nt.data[add_idx].clone()
        new_opacity = self._opacity_nt.data[add_idx].clone()

        old_alpha = self.opacity_activation(self._texture_alpha_nt[add_idx])
        new_alpha = 1.0 - torch.pow(1.0 - old_alpha, 0.5)
        new_texture_alpha = self.inverse_opacity_activation(new_alpha)

        if self.alpha_mode == 'scalar':
            old_opacity = self.opacity_activation(self._opacity_nt[add_idx])
            split_opacity = 1.0 - torch.pow(1.0 - old_opacity, 0.5)
            new_opacity = self.inverse_opacity_activation(split_opacity)

        new_texture_shading = self._texture_shading_nt.data[add_idx].clone()
        new_features_dc = self._features_dc_nt.data[add_idx].clone()
        new_features_rest = self._features_rest_nt.data[add_idx].clone()

        # 更新源 patch
        unique_idx = torch.unique(add_idx)
        self._texture_alpha_nt.data[unique_idx] = self.inverse_opacity_activation(
            1.0 - torch.pow(1.0 - self.opacity_activation(self._texture_alpha_nt[unique_idx]), 0.5)
        )
        if self.alpha_mode == 'scalar':
            self._opacity_nt.data[unique_idx] = self.inverse_opacity_activation(
                1.0 - torch.pow(1.0 - self.opacity_activation(self._opacity_nt[unique_idx]), 0.5)
            )

        # 追加到 Layer 1
        self._append_patches_nt(
            new_xyz, new_scaling, new_rotation, new_opacity,
            new_texture_alpha,
            new_texture_shading, new_features_dc, new_features_rest
        )

        self.log.info(f"Added {num_to_add} non-texture patches, Layer 1 total: {self._xyz_nt.shape[0]}")
        return num_to_add

    def prune_patches(self, prune_mask):
        """剪枝"""
        if prune_mask.sum() == 0:
            return

        keep_mask = ~prune_mask
        num_pruned = prune_mask.sum().item()

        if self._stage == 1:
            # Stage 1: 剪枝 Layer 1
            self._xyz_nt = nn.Parameter(self._xyz_nt.data[keep_mask])
            self._scaling_nt = nn.Parameter(self._scaling_nt.data[keep_mask])
            self._rotation_nt = nn.Parameter(self._rotation_nt.data[keep_mask])
            self._opacity_nt = nn.Parameter(self._opacity_nt.data[keep_mask])
            self._texture_alpha_nt = nn.Parameter(self._texture_alpha_nt.data[keep_mask])
            self._texture_shading_nt = nn.Parameter(self._texture_shading_nt.data[keep_mask])
            self._features_dc_nt = nn.Parameter(self._features_dc_nt.data[keep_mask])
            self._features_rest_nt = nn.Parameter(self._features_rest_nt.data[keep_mask])
            self._setup_stage1_optimizer()
            self.log.info(f"Pruned {num_pruned} non-texture patches, Layer 1 remaining: {self._xyz_nt.shape[0]}")
        else:
            # Stage 0: 剪枝 Layer 0
            self._xyz = nn.Parameter(self._xyz.data[keep_mask])
            self._scaling = nn.Parameter(self._scaling.data[keep_mask])
            self._rotation = nn.Parameter(self._rotation.data[keep_mask])
            self._opacity = nn.Parameter(self._opacity.data[keep_mask])
            self._texture_alpha = nn.Parameter(self._texture_alpha.data[keep_mask])
            self._texture_shading = nn.Parameter(self._texture_shading.data[keep_mask])
            self._features_dc = nn.Parameter(self._features_dc.data[keep_mask])
            self._features_rest = nn.Parameter(self._features_rest.data[keep_mask])
            if self.use_uv_anchor:
                self._uv_anchor = self._uv_anchor[keep_mask]
                self._uv_anchor_gradient = self._uv_anchor_gradient[keep_mask]
            self.training_setup(self.optim_cfg)
            self.log.info(f"Pruned {num_pruned} patches, remaining: {self._xyz.shape[0]}")

    def _append_patches(self, new_xyz, new_scaling, new_rotation, new_opacity,
                        new_texture_alpha,
                        new_texture_shading=None,
                        new_features_dc=None,
                        new_features_rest=None,
                        new_uv_anchor=None,
                        new_uv_anchor_gradient=None):
        """追加新 patch（Layer 0）"""
        num_new = new_xyz.shape[0]

        self._xyz = nn.Parameter(torch.cat([self._xyz.data, new_xyz], dim=0))
        self._scaling = nn.Parameter(torch.cat([self._scaling.data, new_scaling], dim=0))
        self._rotation = nn.Parameter(torch.cat([self._rotation.data, new_rotation], dim=0))
        self._opacity = nn.Parameter(torch.cat([self._opacity.data, new_opacity], dim=0))
        self._texture_alpha = nn.Parameter(torch.cat([self._texture_alpha.data, new_texture_alpha], dim=0))

        if new_texture_shading is None:
            new_texture_shading = torch.zeros(num_new, 1, self.patch_size, self.patch_size, device='cuda')
        self._texture_shading = nn.Parameter(torch.cat([self._texture_shading.data, new_texture_shading], dim=0))

        if new_features_dc is None:
            new_features_dc = torch.zeros(num_new, 1, 3, device='cuda')
        if new_features_rest is None:
            num_sh_rest = (self.max_sh_degree + 1) ** 2 - 1
            new_features_rest = torch.zeros(num_new, max(num_sh_rest, 0), 3, device='cuda')
        self._features_dc = nn.Parameter(torch.cat([self._features_dc.data, new_features_dc], dim=0))
        self._features_rest = nn.Parameter(torch.cat([self._features_rest.data, new_features_rest], dim=0))

        if self.use_uv_anchor:
            if new_uv_anchor is None or new_uv_anchor_gradient is None:
                raise ValueError("UV-locked patch append requires anchor state")
            self._uv_anchor = torch.cat([self._uv_anchor, new_uv_anchor], dim=0)
            self._uv_anchor_gradient = torch.cat(
                [self._uv_anchor_gradient, new_uv_anchor_gradient], dim=0
            )

        self.training_setup(self.optim_cfg)

    def _append_patches_nt(self, new_xyz, new_scaling, new_rotation, new_opacity,
                           new_texture_alpha,
                           new_texture_shading=None,
                           new_features_dc=None,
                           new_features_rest=None):
        """追加新 patch（Layer 1, non-texture）"""
        num_new = new_xyz.shape[0]

        self._xyz_nt = nn.Parameter(torch.cat([self._xyz_nt.data, new_xyz], dim=0))
        self._scaling_nt = nn.Parameter(torch.cat([self._scaling_nt.data, new_scaling], dim=0))
        self._rotation_nt = nn.Parameter(torch.cat([self._rotation_nt.data, new_rotation], dim=0))
        self._opacity_nt = nn.Parameter(torch.cat([self._opacity_nt.data, new_opacity], dim=0))
        self._texture_alpha_nt = nn.Parameter(torch.cat([self._texture_alpha_nt.data, new_texture_alpha], dim=0))

        if new_texture_shading is None:
            # Layer 1 shading texture 是 3 通道 RGB
            new_texture_shading = torch.zeros(num_new, 3, self.patch_size, self.patch_size, device='cuda')
        self._texture_shading_nt = nn.Parameter(torch.cat([self._texture_shading_nt.data, new_texture_shading], dim=0))

        if new_features_dc is None:
            new_features_dc = torch.zeros(num_new, 1, 3, device='cuda')
        if new_features_rest is None:
            num_sh_rest = (self.max_sh_degree + 1) ** 2 - 1
            new_features_rest = torch.zeros(num_new, max(num_sh_rest, 0), 3, device='cuda')
        self._features_dc_nt = nn.Parameter(torch.cat([self._features_dc_nt.data, new_features_dc], dim=0))
        self._features_rest_nt = nn.Parameter(torch.cat([self._features_rest_nt.data, new_features_rest], dim=0))

        self._setup_stage1_optimizer()

    def _reset_optimizer_state(self, indices):
        if self.optimizer is None:
            return
        for group in self.optimizer.param_groups:
            if len(group['params']) == 1:
                param = group['params'][0]
                state = self.optimizer.state.get(param, None)
                if state is not None:
                    if 'exp_avg' in state:
                        state['exp_avg'][indices] = 0
                    if 'exp_avg_sq' in state:
                        state['exp_avg_sq'][indices] = 0

    def adaptive_control(self, cur_iter, train_cfg, extra_info=None):
        """自适应控制（支持双层训练）"""
        if self._stage == 1:
            active_count = self._xyz_nt.shape[0]
        else:
            active_count = self._xyz.shape[0]
        
        stats = {
            'num_relocated': 0,
            'num_added': 0,
            'num_pruned': 0,
            'total_patches': self.get_num_points,
            'active_patches': active_count,
            'stage': self._stage,
        }

        def _cfg_val(key, default):
            """安全获取 addict.Dict 配置值（addict 对不存在的 key 返回空 Dict 而非 default）"""
            v = getattr(train_cfg, key, default)
            if isinstance(v, dict) and len(v) == 0:
                return default
            return v

        # Stage 1 使用独立的自适应控制参数（可选，未指定时继承 Stage 0）
        if self._stage == 1:
            densify_start = _cfg_val('stage1_densify_start', _cfg_val('densify_start', 500))
            densify_end = _cfg_val('stage1_densify_end', _cfg_val('densify_end', 15000))
            densify_interval = _cfg_val('stage1_densify_interval', _cfg_val('densify_interval', 100))
            cap_max = _cfg_val('stage1_cap_max', _cfg_val('cap_max', 100000))
            dead_threshold = _cfg_val('stage1_dead_threshold', _cfg_val('dead_threshold', 0.005))
            prune_threshold = _cfg_val('stage1_prune_threshold', _cfg_val('prune_threshold', 0.002))
            enable_prune = _cfg_val('stage1_enable_prune', _cfg_val('enable_prune', True))
            relocate_end = _cfg_val('stage1_relocate_end', _cfg_val('relocate_end', -1))
            if relocate_end < 0:
                relocate_end = densify_end
        
        else:
            densify_start = _cfg_val('densify_start', 500)
            densify_end = _cfg_val('densify_end', 15000)
            densify_interval = _cfg_val('densify_interval', 100)
            cap_max = _cfg_val('cap_max', 100000)
            dead_threshold = _cfg_val('dead_threshold', 0.005)
            prune_threshold = _cfg_val('prune_threshold', 0.002)
            enable_prune = _cfg_val('enable_prune', True)

            relocate_end = _cfg_val('relocate_end', -1)
            if relocate_end < 0:
                relocate_end = densify_end

        if cur_iter < densify_start:
            return stats
        if cur_iter % densify_interval != 0:
            return stats

        # Relocate dead patches
        if cur_iter <= relocate_end:
            dead_mask = self._identify_dead_patches(dead_threshold)
            if dead_mask.sum() > 0:
                stats['num_relocated'] = dead_mask.sum().item()
                self.relocate_patches(dead_mask)

        # Add new patches
        if cur_iter <= densify_end and active_count < cap_max:
            stats['num_added'] = self.add_new_patches(cap_max)

        # Prune
        if enable_prune and cur_iter > densify_end * 0.8:
            prune_mask = self._get_patch_importance() < prune_threshold
            num_to_prune = prune_mask.sum().item()
            max_prune = int(active_count * 0.5)
            if num_to_prune > 0 and num_to_prune < max_prune:
                stats['num_pruned'] = num_to_prune
                self.prune_patches(prune_mask)

        if self._stage == 1:
            stats['active_patches'] = self._xyz_nt.shape[0]
        else:
            stats['active_patches'] = self._xyz.shape[0]
        stats['total_patches'] = self.get_num_points
        return stats
