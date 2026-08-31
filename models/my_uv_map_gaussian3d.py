import torch
import numpy as np
from torch import nn
import torch.nn.functional as F
from .base import BaseModel
from utils.graphics import BasicPointCloud
from plyfile import PlyData, PlyElement
from utils.general import inverse_sigmoid
from losses import *
from pytorch3d.loss import chamfer_distance
import nvdiffrast.torch as dr

from .modules.my_uv_net import UVNet, InvUVNet, GridDeforming, NormalNet, NormalMap
from .my_uv_utils import distortion_loss, svd_distortion_loss_with_jacobian_computation, batch_normalize_uv_points, repulsion_loss


# ========== SH0 和 RGB 转换函数 ==========
def rgb2sh0(rgb):
    """将 RGB 颜色转换为 SH0 系数"""
    return (rgb - 0.5) / 0.28209479177387814

def sh02rgb(sh0):
    """将 SH0 系数转换为 RGB 颜色"""
    rgb = 0.28209479177387814 * sh0 + 0.5
    return torch.clamp(rgb, 0.0, 1.0)


class MYUVMapGaussian3D(BaseModel):

    def _build_inv_uv_net(self, cfg):
        """Network factory hook used by independent Stage-1 variants."""
        return InvUVNet(cfg)

    def _build_uv_net(self, cfg):
        """Network factory hook used by independent Stage-1 variants."""
        return UVNet(cfg)

    def _build_grid_deforming(self, cfg):
        """Network factory hook used by independent Stage-1 variants."""
        return GridDeforming(cfg)

    def setup_functions(self):
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log
        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid
        self.rotation_activation = F.normalize


    def __init__(self, cfg, log, work_dir, debug=False):
        self.cfg = cfg
        self.log = log
        self._xyz = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.setup_functions()

        self.pcd = torch.empty(0)

        self.inv_uv_net = self._build_inv_uv_net(cfg.inv_uv_net_cfg).cuda()
        self.uv_net = self._build_uv_net(cfg.uv_net_cfg).cuda()
        self.geo_emb = nn.Embedding(1, cfg.geo_emb_dim).cuda()
        self.sigma = nn.Parameter(torch.tensor(1.0, device='cuda', requires_grad=True))
        self.optimizer_uv = None
        self.scheduler_uv = None
        
        # ========== Texture Map 和 Shading MLP ==========
        self.texture_resolution = getattr(cfg, 'texture_resolution', 512)
        # 纹理存储为 SH0 系数，初始化为灰色 (RGB=0.5 对应 SH0=0)
        self._texture = nn.Parameter(
            torch.zeros(self.texture_resolution, self.texture_resolution, 3, device='cuda').requires_grad_(True)
        )
        
        # Shading MLP: 输入 3D 坐标 (经过位置编码)，输出 3D shading (0,1)
        # 使用简单的 MLP，输入是归一化的 3D 坐标
        shading_hidden_dim = getattr(cfg, 'shading_hidden_dim', 64)
        self.shading_mlp = nn.Sequential(
            nn.Linear(3, shading_hidden_dim),
            nn.ReLU(True),
            nn.Linear(shading_hidden_dim, shading_hidden_dim),
            nn.ReLU(True),
            nn.Linear(shading_hidden_dim, 3),
            nn.Sigmoid()  # 输出范围 (0, 1)
        ).cuda()
        
        # 是否启用 texture/shading 训练
        self.enable_texture_shading = getattr(cfg, 'enable_texture_shading', False)
        
        # ========== Grid Deforming 网络 ==========
        # 用于学习 UV 空间的变形，使得 loss232 使用 deformed UV 计算
        grid_deforming_cfg = getattr(cfg, 'grid_deforming_cfg', None)
        # 安全检查：OmegaConf 可能返回空 dict 或 DictConfig
        if grid_deforming_cfg is not None:
            if hasattr(grid_deforming_cfg, 'get'):
                self.enable_grid_deforming = grid_deforming_cfg.get('enable', False)
            elif isinstance(grid_deforming_cfg, dict):
                self.enable_grid_deforming = grid_deforming_cfg.get('enable', False)
            else:
                self.enable_grid_deforming = False
        else:
            self.enable_grid_deforming = False
        
        if self.enable_grid_deforming:
            self.grid_deforming = self._build_grid_deforming(grid_deforming_cfg).cuda()
        else:
            self.grid_deforming = None
        
        # ========== Normal Prediction ==========
        # 从 UV 坐标获取 3D 法向量
        # 两种模式:
        #   1. 'mlp': 使用 NormalNet MLP 预测
        #   2. 'map': 使用 NormalMap 采样（类似 texture_map）
        normal_net_cfg = getattr(cfg, 'normal_net_cfg', None)
        if normal_net_cfg is not None:
            if hasattr(normal_net_cfg, 'get'):
                self.enable_normal_net = normal_net_cfg.get('enable', False)
                self.normal_mode = normal_net_cfg.get('mode', 'mlp')  # 'mlp' or 'map'
            elif isinstance(normal_net_cfg, dict):
                self.enable_normal_net = normal_net_cfg.get('enable', False)
                self.normal_mode = normal_net_cfg.get('mode', 'mlp')
            else:
                self.enable_normal_net = False
                self.normal_mode = 'mlp'
        else:
            self.enable_normal_net = False
            self.normal_mode = 'mlp'
        
        if self.enable_normal_net:
            if self.normal_mode == 'map':
                # 使用 NormalMap 采样模式
                normal_map_res = normal_net_cfg.get('resolution', 256) if hasattr(normal_net_cfg, 'get') else 256
                self.normal_net = NormalMap(normal_net_cfg, resolution=normal_map_res).cuda()
            else:
                # 使用 NormalNet MLP 模式（架构与 InvUVNet 一致）
                # 如果 normal_net_cfg 中有 pre_mlp_cfg 和 mlp_cfg，使用完整架构
                # 否则使用旧的简单 MLP 架构（兼容性）
                self.normal_net = NormalNet(normal_net_cfg, cfg.geo_emb_dim).cuda()
        else:
            self.normal_net = None
        
    def initialize(self, pcd : BasicPointCloud, spatial_lr_scale : float):
        (state_dict, _) = torch.load(self.cfg.init_from)
        (
            self._xyz,
            _,
            _,
            self._scaling,
            self._rotation,
            self._opacity,
            _,
            _,
            _,
        ) = state_dict['params']
        
        
        self.log.info("Number of points at initialisation : {}".format(len(self._xyz)))

        self._xyz = self._xyz.cuda().requires_grad_(False)
        self._scaling = self._scaling.cuda().requires_grad_(False)
        self._rotation = self._rotation.cuda().requires_grad_(False)
        self._opacity = self._opacity.cuda().requires_grad_(False)

        if self.cfg.pcd_load_from:
            self.pcd = torch.tensor(np.load(self.cfg.pcd_load_from)).float().requires_grad_(False).cuda()        
        
    def setup_optim(self, optim_cfg):
        # 安全获取学习率，确保是 float 类型
        def safe_lr(val, default=0.001):
            if val is None or (hasattr(val, '__len__') and len(val) == 0):
                return float(default)
            if isinstance(val, (int, float)):
                return float(val)
            if hasattr(val, 'item'):
                return float(val.item())
            try:
                return float(val)
            except:
                return float(default)
        
        uv_net_lr = safe_lr(getattr(optim_cfg, 'uv_net_lr', 0.0001), 0.0001)
        inv_uv_net_lr = safe_lr(getattr(optim_cfg, 'inv_uv_net_lr', 0.0001), 0.0001)
        
        # 检查 uv_net 是否有 cutting_net，如果有，需要分开设置学习率
        if hasattr(self.uv_net, 'cutting_net') and self.uv_net.cutting_net is not None:
            cutting_net_lr = safe_lr(getattr(optim_cfg, 'cutting_net_lr', 0.0001), 0.0001)
            # 获取 uv_net 中除了 cutting_net 之外的参数
            uv_net_params = []
            cutting_net_params = []
            for name, param in self.uv_net.named_parameters():
                if 'cutting_net' in name:
                    cutting_net_params.append(param)
                else:
                    uv_net_params.append(param)
            l = [
                {'params': uv_net_params, 'lr': uv_net_lr},
                {'params': cutting_net_params, 'lr': cutting_net_lr},
                {'params': self.inv_uv_net.parameters(), 'lr': inv_uv_net_lr},
                {'params': self.geo_emb.parameters(), 'lr': uv_net_lr},
                {'params': [self.sigma], 'lr': 1e-4},
            ]
        else:
            l = [
                {'params': self.uv_net.parameters(), 'lr': uv_net_lr},
                {'params': self.inv_uv_net.parameters(), 'lr': inv_uv_net_lr},
                {'params': self.geo_emb.parameters(), 'lr': uv_net_lr},
                {'params': [self.sigma], 'lr': 1e-4},
            ]
        
        # 添加 texture 和 shading_mlp 到优化器
        if self.enable_texture_shading:
            texture_lr = safe_lr(getattr(optim_cfg, 'texture_lr', 0.01), 0.01)
            shading_lr = safe_lr(getattr(optim_cfg, 'shading_lr', 0.001), 0.001)
            l.append({'params': [self._texture], 'lr': texture_lr})
            l.append({'params': self.shading_mlp.parameters(), 'lr': shading_lr})
        
        # 添加 grid_deforming 到优化器
        if self.enable_grid_deforming and self.grid_deforming is not None:
            grid_deforming_lr = safe_lr(getattr(optim_cfg, 'grid_deforming_lr', 0.001), 0.001)
            l.append({'params': self.grid_deforming.parameters(), 'lr': grid_deforming_lr})
        
        # 添加 normal_net 到优化器
        if self.enable_normal_net and self.normal_net is not None:
            normal_net_lr = safe_lr(getattr(optim_cfg, 'normal_net_lr', 0.0001), 0.0001)
            l.append({'params': self.normal_net.parameters(), 'lr': normal_net_lr})

        self.optimizer_uv = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.scheduler_uv = torch.optim.lr_scheduler.ChainedScheduler(
            [
                torch.optim.lr_scheduler.LinearLR(
                    self.optimizer_uv, start_factor=0.01, total_iters=100
                ),
                torch.optim.lr_scheduler.MultiStepLR(
                    self.optimizer_uv,
                    milestones=list(optim_cfg.uv_net_milestones),
                    gamma=float(optim_cfg.uv_net_gamma),
                ),
            ])
    def state_dict(self):
        state = dict(
            optim_state=(
                self.optimizer_uv.state_dict(),
                self.scheduler_uv.state_dict(),
            ),
            net_state=(
                self.uv_net.state_dict(), 
                self.inv_uv_net.state_dict(),
                self.geo_emb.state_dict()
            ),
        )
        # 保存 texture 和 shading_mlp
        if self.enable_texture_shading:
            state['texture'] = self._texture.data
            state['shading_mlp'] = self.shading_mlp.state_dict()
        # 保存 grid_deforming
        if self.enable_grid_deforming and self.grid_deforming is not None:
            state['grid_deforming'] = self.grid_deforming.state_dict()
        # 保存 normal_net
        if self.enable_normal_net and self.normal_net is not None:
            state['normal_net'] = self.normal_net.state_dict()
        return state

    def load_state_dict(self, state_dict, optim_cfg):
        self.initialize(None, None)
        (
            uv_net_state_dict,
            inverse_uv_net_state_dict,
            geo_emb_state_dict
        ) = state_dict['net_state']
        self.uv_net.load_state_dict(uv_net_state_dict)
        self.inv_uv_net.load_state_dict(inverse_uv_net_state_dict)
        self.geo_emb.load_state_dict(geo_emb_state_dict)
        # 加载 texture 和 shading_mlp
        if self.enable_texture_shading and 'texture' in state_dict:
            self._texture.data = state_dict['texture']
        if self.enable_texture_shading and 'shading_mlp' in state_dict:
            self.shading_mlp.load_state_dict(state_dict['shading_mlp'])
        # 加载 grid_deforming
        if self.enable_grid_deforming and self.grid_deforming is not None and 'grid_deforming' in state_dict:
            self.grid_deforming.load_state_dict(state_dict['grid_deforming'])
        # 加载 normal_net
        if self.enable_normal_net and self.normal_net is not None and 'normal_net' in state_dict:
            self.normal_net.load_state_dict(state_dict['normal_net'])
        self.setup_optim(optim_cfg)
        self.optimizer_uv.load_state_dict(state_dict['optim_state'][0])
        self.scheduler_uv.load_state_dict(state_dict['optim_state'][1])

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    @property
    def get_texture(self):
        """获取 RGB 纹理 [H, W, 3]"""
        return sh02rgb(self._texture)
    
    def get_texture_map(self):
        """获取 RGB 纹理贴图 [3, H, W]，用于 TensorBoard 可视化"""
        return self.get_texture.permute(2, 0, 1)  # [H, W, 3] -> [3, H, W]
    
    def sample_texture(self, uv):
        """
        从 2D 纹理中采样颜色
        
        Args:
            uv: [N, 2] UV 坐标，范围 [-1, 1]
        
        Returns:
            color: [N, 3] RGB 颜色
        """
        if self._texture is None or self._texture.numel() == 0:
            return torch.ones(uv.shape[0], 3, device=uv.device) * 0.5
        
        # 获取 RGB 纹理 [H, W, 3]
        texture = self.get_texture
        
        # 转换为 grid_sample 格式 [1, C, H, W]
        tex = texture.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
        
        # UV 坐标范围 [-1, 1]，grid_sample 使用相同范围
        # grid_sample 的坐标系是 (x, y)，其中 x 对应 W，y 对应 H
        # 翻转 v 轴以匹配图像坐标系
        grid = torch.stack([uv[:, 0], -uv[:, 1]], dim=-1)  # [N, 2]
        grid = grid.unsqueeze(0).unsqueeze(0)  # [1, 1, N, 2]
        
        # 采样
        sampled = F.grid_sample(
            tex,
            grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        )  # [1, 3, 1, N]
        
        colors = sampled.squeeze(0).squeeze(1).permute(1, 0)  # [N, 3]
        return torch.clamp(colors, 0.0, 1.0)
    
    def compute_shading(self, xyz):
        """
        计算 3D 点的 shading
        
        Args:
            xyz: [N, 3] 3D 坐标 (已归一化到 [-1, 1])
        
        Returns:
            shading: [N, 3] shading 值，范围 (0, 1)
        """
        # 直接使用 shading_mlp
        shading = self.shading_mlp(xyz)  # [N, 3], 范围 (0, 1)
        return shading
    
    def predict_normal(self, uv, geo_emb):
        """
        从 UV 坐标预测 3D 法向量
        
        Args:
            uv: [N, 2] UV 坐标，范围 [-1, 1]
            geo_emb: [emb_dim] 几何嵌入向量
        
        Returns:
            normal: [N, 3] 归一化的 3D 法向量
        """
        if self.normal_net is None:
            raise RuntimeError("NormalNet is not enabled. Set normal_net_cfg.enable=True in config.")
        
        # 直接调用 NormalNet 的 forward 方法
        return self.normal_net(uv, geo_emb)
    
    def train(self):
        self.uv_net.train()
        self.inv_uv_net.train()
        self.geo_emb.train()
        self.sigma.requires_grad = True
        if self.enable_texture_shading:
            self.shading_mlp.train()
        if self.enable_grid_deforming and self.grid_deforming is not None:
            self.grid_deforming.train()
        if self.enable_normal_net and self.normal_net is not None:
            self.normal_net.train()

    def eval(self):
        self.uv_net.eval()
        self.inv_uv_net.eval()
        self.geo_emb.eval()
        self.sigma.requires_grad = False
        if self.enable_texture_shading:
            self.shading_mlp.eval()
        if self.enable_grid_deforming and self.grid_deforming is not None:
            self.grid_deforming.eval()
        if self.enable_normal_net and self.normal_net is not None:
            self.normal_net.eval()

    @torch.no_grad()
    def save_point_cloud(self, path):
        geo_emb = self.geo_emb(torch.zeros(1, dtype=torch.long, device=self._xyz.device)).squeeze()
        sample_uvs = self.inv_uv_net.sample(8192, self._xyz.device)
        sample_inv_xyzs = self.inv_uv_net(sample_uvs, geo_emb)
        xyz = sample_inv_xyzs.detach().cpu().numpy()
        
        dtype_full = [(attribute, 'f4') for attribute in ['x', 'y', 'z']]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz,), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def depth2world(self, depth, full_proj_transform, zfar, znear):
        H, W = depth.shape
        pix_x = torch.arange(W, device=depth.device)
        pix_y = torch.arange(H, device=depth.device)
        ndc_x = (pix_x * 2 + 1 ) / W - 1.0  # range [-1, 1]
        ndc_y = (pix_y * 2 + 1 ) / H - 1.0  # range [-1, 1]
        ndc_y, ndc_x = torch.meshgrid(ndc_y, ndc_x)
        xyz = torch.stack([ndc_x*depth, ndc_y*depth, zfar*depth/(zfar-znear)-zfar*znear/(zfar-znear)], dim=-1).reshape(-1, 3)  # range [-1, 1]
        xyz = torch.cat([xyz, depth.reshape(-1, 1)], dim=-1) @ torch.linalg.inv(full_proj_transform)
        xyz = xyz[:, :3].reshape(H, W, 3)
        return xyz
    
    def normal2world(self, normal, world_view_transform):
        # normal shape: (3, h, w),

        w2c = world_view_transform.T
        c2w = torch.inverse(w2c)  # [4, 4], camera postion in world

        rot = torch.eye(3).to(c2w.device)  # do nothing
        
        # Reshape normal: (3, h, w) -> (h, w, 3)
        C, H, W = normal.shape
        normal = normal.permute(1, 2, 0)  # [H, W, 3]
        normal = normal.reshape(-1, 3) @ rot.T
        normal = normal.reshape(H, W, 3)
        return normal


    def compute_loss(self, cur_iter, total_iter, viewpoint, render, loss_cfg):
        
        self.train()

        render_pkg = render(
            viewpoint_camera=viewpoint, 
            gaussians=self,
            override_color=torch.zeros_like(self._xyz)
        )
        depth, norm, alpha = render_pkg["depth"], render_pkg["norm"], render_pkg["alpha"]
        # depth shape: (1, h, w), norm shape: (3, h, w), alpha shape: (1, h, w)


        geo_emb = self.geo_emb(torch.zeros(1, dtype=torch.long, device=depth.device)).squeeze()
        world_xyz = self.depth2world(depth.squeeze(0), viewpoint.full_proj_transform, viewpoint.zfar, viewpoint.znear)  # (h, w, 3)
        H,W = depth.shape[-2:]
        
        # 使用 gt_alpha 和渲染 alpha 的交集作为 mask
        # 原因: gt_alpha 可能在某些位置有值，但渲染的 depth 在这些位置为0（高斯未覆盖）
        # 这会导致 depth2world 计算出无效的 world_xyz
        gt_alpha = viewpoint.alpha_mask.cuda() if viewpoint.alpha_mask is not None else alpha
        if gt_alpha.dim() == 3:
            gt_alpha = gt_alpha.squeeze(0)  # [H, W]
        render_alpha = alpha.squeeze(0) if alpha.dim() == 3 else alpha  # [H, W]
        
        # # 同时满足: gt_alpha 有效 且 渲染的 alpha 有效（确保 depth 有效）
        # valid_mask = (gt_alpha.reshape(-1) > 0.5) & (render_alpha.reshape(-1) > 0.5)  # H*W
        
        valid_mask = render_alpha.reshape(-1) > 0.5
        
        loss = 0.0
        loss_stats = dict()
        
        # 如果没有有效的点，直接返回零损失
        if valid_mask.sum() == 0:
            print("Warning: No valid points for UV loss computation.")
            return loss, loss_stats
        
        world_xyz = world_xyz.reshape(-1, 3)[valid_mask].contiguous().detach()
        uv = self.uv_net(world_xyz, geo_emb)  # xyz normalized in [-1, 1] whithin this model, uv (shape: (B, 2)) output is whithin [-1, 1]

        # uv unwarping loss
        uv_bbox = batch_normalize_uv_points(uv)
        num_grids = 512 * 512
        repul_threshold = (2.0 / (np.ceil(np.sqrt(num_grids)) - 1.0)) * 0.25
        loss += repulsion_loss(uv, 8, repul_threshold)

        # distortion loss
        world_norm = self.normal2world(norm.squeeze(0), viewpoint.world_view_transform)  # (h, w, 3)
        world_norm = world_norm.reshape(-1, 3)[valid_mask].contiguous().detach()
        # Keep seam handling reproducible from the experiment config.  The
        # warm-up avoids treating the initially noisy UV map as a collection
        # of seams.  Defaulting to True preserves the behavior of older
        # configs that predate these explicit options.
        edge_mask_enabled = getattr(loss_cfg, 'use_edge_mask', True)
        edge_mask_start_iter = getattr(loss_cfg, 'edge_mask_start_iter', 3000)
        edge_neighbors = getattr(loss_cfg, 'edge_neighbors', 3)
        edge_threshold = getattr(loss_cfg, 'edge_threshold', 0.02)
        use_edge_mask = edge_mask_enabled and cur_iter >= edge_mask_start_iter
        
        # 选择使用哪种 distortion loss: 'original' 或 'svd'
        distortion_loss_type = getattr(loss_cfg, 'distortion_loss_type', 'original')
        
        if distortion_loss_type == 'svd':
            # 使用 SVD distortion loss
            svd_target_sigma = getattr(loss_cfg, 'svd_target_sigma', 1.0)
            svd_max_sigma = getattr(loss_cfg, 'svd_max_sigma', 10.0)
            svd_conformal_weight = getattr(loss_cfg, 'svd_conformal_weight', 1.0)
            svd_stretch_weight = getattr(loss_cfg, 'svd_stretch_weight', 0.1)
            
            loss += svd_distortion_loss_with_jacobian_computation(
                self.uv_net, geo_emb, 
                world_xyz, world_norm, 
                sigma=self.sigma, 
                epsilon=0.01,
                target_sigma=svd_target_sigma,
                max_sigma=svd_max_sigma,
                conformal_weight=svd_conformal_weight,
                stretch_weight=svd_stretch_weight,
                edge_neighbors=edge_neighbors,
                edge_threshold=edge_threshold,
                use_edge_mask=use_edge_mask
            )
        else:
            # 使用原始 distortion loss (默认)
            loss += distortion_loss(
                self.uv_net, geo_emb, 
                world_xyz, world_norm, 
                sigma=self.sigma, epsilon=0.01, reg=1e-4,
                edge_neighbors=edge_neighbors,
                edge_threshold=edge_threshold,
                use_edge_mask=use_edge_mask)


        if loss_cfg.lambda_inverse and self.in_range(cur_iter, loss_cfg.inverse_range):
            world_xyz_inv = self.inv_uv_net(uv, geo_emb)  # whitin this model, the uv range from [-1, 1] to  [0, 1]
            Linv = ((world_xyz - world_xyz_inv) ** 2).sum(-1)
            Linv = Linv.mean()
            loss += loss_cfg.lambda_inverse * Linv
            loss_stats.update(Linv=Linv)

        # ========== Normal Alignment Loss for inv_uv_net ==========
        # 让 inv_uv_net 的 Jacobian 叉乘结果（法向量）与渲染法向量对齐
        # 这确保了 surfel 的朝向与物体表面一致
        lambda_normal_align = getattr(loss_cfg, 'lambda_normal_align', 0)
        if lambda_normal_align > 0 and self.in_range(cur_iter, getattr(loss_cfg, 'normal_align_range', [0, None])):
            # 计算 inv_uv_net 的 Jacobian（使用批量有限差分，只需 1 次前向传播）
            # uv: (N, 2), world_norm: (N, 3)
            eps = 1e-4
            N = uv.shape[0]
            uv_detached = uv.detach()
            
            # 构造 3 个 UV 输入：center, +eps_u, +eps_v
            uv_plus_u = uv_detached.clone()
            uv_plus_u[:, 0] += eps
            uv_plus_v = uv_detached.clone()
            uv_plus_v[:, 1] += eps
            
            # 合并成一个大 batch，一次前向传播
            uv_batch = torch.cat([uv_detached, uv_plus_u, uv_plus_v], dim=0)  # (3N, 2)
            xyz_batch = self.inv_uv_net(uv_batch, geo_emb)  # (3N, 3)
            
            # 拆分结果
            xyz_center = xyz_batch[:N]      # (N, 3)
            xyz_plus_u = xyz_batch[N:2*N]   # (N, 3)
            xyz_plus_v = xyz_batch[2*N:]    # (N, 3)
            
            # 切向量
            t_u = (xyz_plus_u - xyz_center) / eps  # (N, 3)
            t_v = (xyz_plus_v - xyz_center) / eps  # (N, 3)
            
            # 计算预测法向量 = t_u × t_v
            pred_normal = torch.cross(t_u, t_v, dim=-1)  # (N, 3)
            pred_normal = F.normalize(pred_normal, dim=-1, eps=1e-8)  # 归一化到单位向量
            
            # GT 法向量也归一化到单位向量
            gt_normal = F.normalize(world_norm, dim=-1, eps=1e-8)
            
            # 使用 cosine similarity loss
            # cosine_similarity = dot(pred, gt)，对于单位向量范围 [-1, 1]
            # loss = 1 - cos_sim，当完全对齐时 loss = 0，反向时 loss = 2
            cos_sim = (pred_normal * gt_normal).sum(dim=-1)  # (N,)
            # L_normal_align = ( -1 - cos_sim).mean()
            L_normal_align = (1 - cos_sim.abs()).mean()
            
            loss += lambda_normal_align * L_normal_align
            loss_stats.update(L_normal_align=L_normal_align)

        # ========== NormalNet Supervision Loss ==========
        # 训练 NormalNet 使其从 UV 坐标预测出与渲染法向量一致的法向量
        lambda_normal_net = getattr(loss_cfg, 'lambda_normal_net', 0)
        if lambda_normal_net > 0 and self.enable_normal_net and self.normal_net is not None:
            normal_net_range = getattr(loss_cfg, 'normal_net_range', [0, None])
            if self.in_range(cur_iter, normal_net_range):
                # 使用 NormalNet 预测法向量
                # 使用 uv.detach() 因为我们只想训练 NormalNet，不影响 uv_net
                pred_normal_from_net = self.predict_normal(uv.detach(), geo_emb)  # (N, 3)
                
                # world_norm 已经是 [-1, 1] 范围，直接作为 GT
                # 将 normal 当作 RGB 直接使用 L1 loss
                L_normal_net = F.l1_loss(pred_normal_from_net, world_norm)
                
                loss += lambda_normal_net * L_normal_net
                loss_stats.update(L_normal_net=L_normal_net)

        sample_uvs, sample_inv_xyzs = None, None

        if loss_cfg.lambda_chamfer and self.in_range(cur_iter, loss_cfg.chamfer_range):
            if sample_uvs is None:
                sample_uvs = self.inv_uv_net.sample(device=depth.device)
            if sample_inv_xyzs is None:
                sample_inv_xyzs = self.inv_uv_net(sample_uvs, geo_emb)
                sample_uvs_inv = self.uv_net(sample_inv_xyzs, geo_emb) 

        
            Lchamfer, _ = chamfer_distance(sample_inv_xyzs.unsqueeze(0), self.pcd.unsqueeze(0))
            # npts,
            loss += loss_cfg.lambda_chamfer * Lchamfer
            loss_stats.update(Lchamfer=Lchamfer)

            # 2-3-2 loss (使用 deformed UV 计算)
            # 如果启用 grid_deforming，使用 deformed_sample_uvs 计算 loss_232
            if self.enable_grid_deforming and self.grid_deforming is not None:
                deformed_sample_uvs = self.grid_deforming(sample_uvs)  # [N, 2]
                deformed_sample_uvs_inv = self.grid_deforming(sample_uvs_inv)  # [N, 2]
                loss_232 = ((deformed_sample_uvs - deformed_sample_uvs_inv) ** 2).sum(-1)
                
                # Deformed UV repulsion loss: 防止 deformed UV 坍缩到一点
                lambda_deform_repulsion = getattr(loss_cfg, 'lambda_deform_repulsion', 0.1)
                L_deform_repulsion = repulsion_loss(deformed_sample_uvs, 8, repul_threshold)
                loss += lambda_deform_repulsion * L_deform_repulsion
                loss_stats.update(L_deform_repulsion=L_deform_repulsion)
            else:
                loss_232 = ((sample_uvs - sample_uvs_inv) ** 2).sum(-1)
            
            factor = 1.0
            loss += factor * loss_232.mean()
            loss_stats.update(loss_232=loss_232.mean())
            
        
        if loss_cfg.lambda_patch_chamfer and self.in_range(cur_iter, loss_cfg.patch_chamfer_range):
            if sample_uvs is None:
                sample_uvs = self.inv_uv_net.patch_sample(device=depth.device)
            if sample_inv_xyzs is None:
                sample_inv_xyzs = self.inv_uv_net(sample_uvs, geo_emb)
                sample_uvs_inv = self.uv_net(sample_inv_xyzs, geo_emb)
        
            Lpatch_chamfer, _ = chamfer_distance(sample_inv_xyzs.unsqueeze(0), self.pcd.unsqueeze(0), single_directional=True)
            # npts,
            loss += loss_cfg.lambda_patch_chamfer * Lpatch_chamfer
            loss_stats.update(Lpatch_chamfer=Lpatch_chamfer)

            # 2-3-2 loss (使用 deformed UV 计算)
            if self.enable_grid_deforming and self.grid_deforming is not None:
                deformed_sample_uvs = self.grid_deforming(sample_uvs)  # [N, 2]
                deformed_sample_uvs_inv = self.grid_deforming(sample_uvs_inv)  # [N, 2]
                patch_loss_232 = ((deformed_sample_uvs - deformed_sample_uvs_inv) ** 2).sum(-1)
                
                # Deformed UV repulsion loss: 防止 deformed UV 坍缩到一点
                lambda_deform_repulsion = getattr(loss_cfg, 'lambda_deform_repulsion', 0.1)
                L_patch_deform_repulsion = repulsion_loss(deformed_sample_uvs, 8, repul_threshold)
                loss += lambda_deform_repulsion * L_patch_deform_repulsion
                loss_stats.update(L_patch_deform_repulsion=L_patch_deform_repulsion)
            else:
                patch_loss_232 = ((sample_uvs - sample_uvs_inv) ** 2).sum(-1)
            
            factor = 1.0
            loss += factor * patch_loss_232.mean()
            loss_stats.update(patch_loss_232=patch_loss_232.mean())
        
        # ========== PCD 3-2-3 Loss ==========
        # pcd xyz -> uv_net -> uv -> inv_uv_net -> xyz'
        # 要求 xyz' 接近原始 pcd xyz
        if getattr(loss_cfg, 'lambda_pcd323', 0) > 0 and self.pcd.numel() > 0:
            lambda_pcd323 = loss_cfg.lambda_pcd323
            
            # 随机采样 pcd 中的点
            n_pcd_samples = getattr(loss_cfg, 'n_pcd323_samples', 2048)
            pcd_size = self.pcd.shape[0]
            if pcd_size > n_pcd_samples:
                pcd_indices = torch.randperm(pcd_size, device=self.pcd.device)[:n_pcd_samples]
                pcd_xyz = self.pcd[pcd_indices]  # [n_pcd_samples, 3]
            else:
                pcd_xyz = self.pcd  # [pcd_size, 3]
            
            # pcd xyz -> uv
            pcd_uv = self.uv_net(pcd_xyz, geo_emb)  # [N, 2]
            
            # uv -> inv_uv_net -> xyz'
            pcd_xyz_recon = self.inv_uv_net(pcd_uv, geo_emb)  # [N, 3]
            
            # L2 loss: xyz' 应该接近原始 pcd xyz
            L_pcd323 = ((pcd_xyz - pcd_xyz_recon) ** 2).sum(-1).mean()
            loss += lambda_pcd323 * L_pcd323
            loss_stats.update(L_pcd323=L_pcd323)
        
        # ========== Texture RGB Loss (L1 + SSIM) ==========
        # 直接使用 texture 采样颜色，不使用 shading
        # 注意: 使用 detach() 断开梯度，texture loss 不会影响 uv_net 和 inv_uv_net 的训练
        if self.enable_texture_shading and getattr(loss_cfg, 'lambda_texture', 0) > 0:
            lambda_texture = loss_cfg.lambda_texture
            lambda_dssim = getattr(loss_cfg, 'lambda_dssim', 0.2)
            
            # 获取 GT 图像
            gt_image = viewpoint.original_image  # [3, H, W]
            
            # 从 texture 采样颜色 (基于 UV)
            # 使用 detach() 断开梯度，texture loss 只训练 texture，不影响 uv_net
            texture_colors = self.sample_texture(uv.detach())  # [N, 3]，N 是 valid_mask 内的点数
            
            # 重建预测图像：将 texture_colors 填回完整图像
            background = torch.zeros(3, device=gt_image.device)
            pred_image = background.reshape(3, 1, 1).expand(3, H, W).clone()  # [3, H, W]
            
            # 将预测颜色填入有效像素位置
            pred_flat = pred_image.permute(1, 2, 0).reshape(-1, 3)  # [H*W, 3]
            pred_flat[valid_mask] = texture_colors
            pred_image = pred_flat.reshape(H, W, 3).permute(2, 0, 1)  # [3, H, W]
            
            # RGB 损失
            Ll1 = l1_loss(pred_image, gt_image)
            Lssim = 1.0 - ssim_loss(pred_image, gt_image)
            L_rgb = (1.0 - lambda_dssim) * Ll1 + lambda_dssim * Lssim
            loss += lambda_texture * L_rgb
            loss_stats.update(Ll1=Ll1, Lssim=Lssim, L_rgb=L_rgb)
 
        loss_stats.update(total_loss=loss)

        loss.backward()
        
        extra_info = dict()

        return loss, loss_stats, extra_info

    @torch.no_grad()
    def optimize_step(self, cur_iter, total_iter, train_cfg, extra_info):

        # Optimizer step
        self.optimizer_uv.step()
        self.optimizer_uv.zero_grad(set_to_none = True)
        self.scheduler_uv.step()
        torch.cuda.empty_cache()
    
    @torch.no_grad()
    def chessboard_texture(self, uv, resolution=24):
        """
        Generate chessboard texture for planar UV mapping.
        Args:
            uv: [N, 2] - UV coordinates in range [-1, 1] or [0, 1]
            resolution: number of checkers per dimension (default 6x6 grid)
        Returns:
            rgb: [N, 3] - RGB colors for each UV coordinate
        """
        # Create a single planar checkerboard texture
        # Shape: [resolution*16, resolution*16, 3]
        chessboard = torch.zeros(resolution*16, resolution*16, 3).float().to(uv.device)
        
        # Fill checkerboard pattern
        for i in range(resolution):
            for j in range(resolution):
                if (i + j) % 2 == 0:
                    # Cyan color for even squares
                    chessboard[i*16:(i+1)*16, j*16:(j+1)*16, :] = torch.tensor([0.0, 1.0, 1.0], device=uv.device)
                else:
                    # Red color for odd squares
                    chessboard[i*16:(i+1)*16, j*16:(j+1)*16, :] = torch.tensor([1.0, 0.0, 0.0], device=uv.device)
        
        # Normalize UV coordinates from [-1, 1] to [0, 1] if needed
        uv_normalized = uv.clone()
        if uv.min() < 0:  # If UV is in range [-1, 1]
            uv_normalized = (uv + 1.0) / 2.0
        
        # Clamp UV to [0, 1] range
        uv_normalized = torch.clamp(uv_normalized, 0.0, 1.0)
        
        # Convert UV to pixel coordinates
        # uv_normalized: [N, 2], values in [0, 1]
        H, W = chessboard.shape[0], chessboard.shape[1]
        
        # Get pixel coordinates (using bilinear interpolation)
        u_coords = uv_normalized[:, 0] * (W - 1)  # [N]
        v_coords = uv_normalized[:, 1] * (H - 1)  # [N]
        
        # Get integer pixel coordinates for nearest neighbor sampling
        u_int = torch.clamp(u_coords.long(), 0, W - 1)
        v_int = torch.clamp(v_coords.long(), 0, H - 1)
        
        # Sample RGB values from checkerboard
        rgb = chessboard[v_int, u_int, :]  # [N, 3]
        
        return rgb

    def prepare_uv_for_visualization(self, uv):
        """Hook for models whose learned UV domain is not already normalized."""
        return uv


    def visual_step(self, cur_iter, total_iter, viewpoint, render):
        self.eval()
        render_pkg = render(
            viewpoint_camera=viewpoint, 
            gaussians=self,
            override_color=torch.zeros_like(self._xyz)
        )
        image, depth, norm, alpha = render_pkg["render"], render_pkg["depth"], render_pkg["norm"], render_pkg["alpha"]
        world_xyz = self.depth2world(depth.squeeze(0), viewpoint.full_proj_transform, viewpoint.zfar, viewpoint.znear)
        H,W = depth.shape[-2:]
        # H, W, 3
        
        # 使用 gt_alpha 和渲染 alpha 的交集作为 mask
        gt_alpha = viewpoint.alpha_mask.cuda() if viewpoint.alpha_mask is not None else alpha
        if gt_alpha.dim() == 3:
            gt_alpha = gt_alpha.squeeze(0)  # [H, W]
        render_alpha = alpha.squeeze(0) if alpha.dim() == 3 else alpha  # [H, W]
        valid_mask = (gt_alpha.reshape(-1) > 0.5) & (render_alpha.reshape(-1) > 0.1)  # H*W
        
        index = torch.arange(H * W, device=depth.device)
        index = index[valid_mask]
        world_xyz_valid = world_xyz.reshape(-1, 3)[valid_mask]

        background = torch.tensor([0, 0, 0], device=depth.device).float()
        geo_emb = self.geo_emb(torch.zeros(1, dtype=torch.long, device=depth.device)).squeeze()
        uv = self.uv_net(world_xyz_valid, geo_emb)
        visual_uv = self.prepare_uv_for_visualization(uv)
        
        # Chessboard texture 可视化
        sample_rgb = self.chessboard_texture(visual_uv)
        sample_rgb = alpha.reshape(-1)[valid_mask][:, None] * sample_rgb
        chess_image:torch.Tensor = background.reshape(1,3).repeat(H*W, 1) * (1-alpha).reshape(-1, 1) # H*W, 3
        chess_image = chess_image.scatter_add(dim=0, index=index[:, None].repeat(1, 3), src=sample_rgb) 
        chess_image = chess_image.reshape(H, W, 3).permute(2, 0, 1)
        
        ret = dict(
            image=image,
            chess_image=chess_image,
            depth=depth,
            norm=norm,
            alpha=alpha,
        )
        
        # 如果启用了 texture，添加可视化 (不使用 shading)
        if self.enable_texture_shading:
            # Texture 颜色可视化 (直接作为最终颜色)
            texture_colors = self.sample_texture(visual_uv)  # [N, 3]
            texture_rgb = alpha.reshape(-1)[valid_mask][:, None] * texture_colors
            texture_image = background.reshape(1,3).repeat(H*W, 1) * (1-alpha).reshape(-1, 1)
            texture_image = texture_image.scatter_add(dim=0, index=index[:, None].repeat(1, 3), src=texture_rgb)
            texture_image = texture_image.reshape(H, W, 3).permute(2, 0, 1)
            ret['texture_image'] = texture_image
            
            # 纹理贴图可视化
            ret['texture_map'] = self.get_texture.permute(2, 0, 1)  # [3, H, W]
        
        # 如果启用了 Normal 预测，添加 normal_map 可视化
        if self.enable_normal_net and self.normal_net is not None:
            with torch.no_grad():
                if self.normal_mode == 'map':
                    # NormalMap 模式：直接获取可视化
                    ret['normal_map'] = self.normal_net.get_normal_map_visualization()  # [3, H, W]
                else:
                    # NormalNet MLP 模式：在 UV grid 上采样
                    normal_map_res = min(self.texture_resolution, 256)
                    
                    # 在 [-1, 1] 范围内生成 UV grid
                    u_coords = torch.linspace(-1, 1, normal_map_res, device=depth.device)
                    v_coords = torch.linspace(-1, 1, normal_map_res, device=depth.device)
                    grid_v, grid_u = torch.meshgrid(v_coords, u_coords, indexing='ij')  # [H, W]
                    uv_grid = torch.stack([grid_u, grid_v], dim=-1).reshape(-1, 2)  # [H*W, 2]
                    
                    # 使用 NormalNet 预测法向量
                    normals = self.predict_normal(uv_grid, geo_emb)  # [H*W, 3]
                    
                    # 将法向量转换为 RGB 颜色可视化
                    normal_rgb = (normals + 1.0) / 2.0  # [H*W, 3]
                    normal_rgb = torch.clamp(normal_rgb, 0.0, 1.0)
                    normal_map = normal_rgb.reshape(normal_map_res, normal_map_res, 3).permute(2, 0, 1)  # [3, H, W]
                    ret['normal_map'] = normal_map
        
        torch.cuda.empty_cache()
        return ret
