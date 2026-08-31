import math
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from addict import Dict
from .utils import build_mlp

# 尝试导入 nvdiffrast，如果失败则设为 None
try:
    import nvdiffrast.torch as dr
    NVDIFFRAST_AVAILABLE = True
except ImportError:
    dr = None
    NVDIFFRAST_AVAILABLE = False


def positional_encoding(x, degree=1):
    """
    Apply positional encoding to the input tensor x (Nuvo style).
    
    :param x: Input tensor of shape (batch_size, D).
    :param degree: Degree of positional encoding.
    :return: Positional encoded tensor of shape (batch_size, D * (2*degree + 1)).
    """
    if degree < 1:
        return x
    
    pe = [x]
    for d in range(degree):
        for fn in [torch.sin, torch.cos]:
            pe.append(fn(2.0**d * math.pi * x))
    return torch.cat(pe, dim=-1)


class CuttingNet(nn.Module):
    """
    Cutting Network - 基于 FlattenAnything 的思想
    
    对于无法无切割展平的曲面（如球面、环面），需要引入 cutting（切割）来创建 seam。
    Cutting Net 判断输入的 xyz 是否在 seam 区域，如果是，则输出一个偏移量，
    使得这些点在 UV 映射前先被"切开"。
    
    工作原理:
    1. 输入 3D 点坐标
    2. 网络判断该点是否需要 cutting（通过 soft gate，可选）
    3. 如果需要，输出一个偏移量，将点沿着 seam 方向移动
    4. 这样在 UV 映射时，seam 两侧的点会被映射到不同位置
    
    输出: xyz_cut = xyz + offset * gate (gate 可选)
    """
    def __init__(self, cfg=None):
        super(CuttingNet, self).__init__()
        
        # 默认配置
        if cfg is None:
            cfg = Dict({
                'hidden_dim': 64,
                'num_layers': 3,
                'use_gate': False,  # 是否使用 gate 来决定是否 cut
            })
        
        self.cfg = cfg
        
        # 安全获取配置值
        def safe_get(cfg, key, default):
            val = getattr(cfg, key, None)
            if val is None:
                val = cfg.get(key, default) if hasattr(cfg, 'get') else default
            if hasattr(val, 'item'):
                return val.item()
            return val if val is not None else default
        
        self.use_gate = safe_get(cfg, 'use_gate', False)
        hidden_dim = int(safe_get(cfg, 'hidden_dim', 64))
        n_layers = safe_get(cfg, 'num_layers', None)
        if n_layers is None:
            n_layers = safe_get(cfg, 'n_layers', 3)
        n_layers = int(n_layers)
        
        # 主 MLP: 输入 xyz [N, 3]，输出 offset [N, 3]
        # 最后一层无激活函数，直接输出偏移量
        layers = []
        in_dim = 3
        for i in range(n_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU(True))
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, 3))  # 无激活函数
        self.mlp = nn.Sequential(*layers)
        
        # Gate MLP: 判断是否需要 cut（可选）
        if self.use_gate:
            gate_layers = []
            in_dim = 3
            for i in range(2):  # 简单的 2 层 MLP
                gate_layers.append(nn.Linear(in_dim, hidden_dim // 2))
                gate_layers.append(nn.ReLU(True))
                in_dim = hidden_dim // 2
            gate_layers.append(nn.Linear(hidden_dim // 2, 1))
            self.gate_mlp = nn.Sequential(*gate_layers)
        
        # 初始化: 使输出接近零，初始时不进行 cutting
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        if self.use_gate:
            # 初始化 gate 输出为负值，使得 sigmoid 接近 0
            nn.init.zeros_(self.gate_mlp[-1].weight)
            nn.init.constant_(self.gate_mlp[-1].bias, -2.0)
    
    def forward(self, xyz):
        """
        Args:
            xyz: [N, 3]，3D 点坐标
        
        Returns:
            xyz_cut: [N, 3]，经过 cutting 处理后的坐标
            gate: [N, 1]，cutting gate（用于可视化或 loss 计算）
        """
        # 计算 gate
        if self.use_gate:
            gate = torch.sigmoid(self.gate_mlp(xyz))  # [N, 1]，范围 (0, 1)
        else:
            gate = torch.ones(xyz.shape[0], 1, device=xyz.device)
        
        # 计算偏移量（无激活函数，直接输出）
        offset = self.mlp(xyz)  # [N, 3]
        xyz_cut = xyz + offset * gate
        
        return xyz_cut, gate
    
    def get_offset(self, xyz):
        """获取 cutting 偏移量"""
        offset = self.mlp(xyz)  # [N, 3]，无激活函数
        if self.use_gate:
            gate = torch.sigmoid(self.gate_mlp(xyz))
            offset = offset * gate
        return offset
    
    def get_gate(self, xyz):
        """获取 cutting gate"""
        if self.use_gate:
            return torch.sigmoid(self.gate_mlp(xyz))
        else:
            return torch.ones(xyz.shape[0], 1, device=xyz.device)


class ShadingNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pre_mlp = build_mlp(cfg.pre_mlp_cfg, 5, cfg.emb_dim)
        self.mlp = build_mlp(cfg.mlp_cfg, cfg.emb_dim, 1)
        # self.aabb_min = torch.tensor(cfg.aabb_min) if cfg.aabb_min else None
        # self.aabb_max = torch.tensor(cfg.aabb_max) if cfg.aabb_max else None
        # self.xyz_offset = torch.tensor(cfg.xyz_offset) if cfg.xyz_offset else None
        # self.xyz_scale = torch.tensor(cfg.xyz_scale) if cfg.xyz_scale else None
        self.cfg = cfg
    
    def forward(self, xyz, emb):
        # xyz: npts, 3
        # emb: emb_dim,
        # if self.xyz_offset is not None and self.xyz_scale is not None:
        #     xyz_offset = self.xyz_offset.to(xyz.device)
        #     xyz_scale = self.xyz_scale.to(xyz.device)
        #     xyz = (xyz - xyz_offset) / xyz_scale

        # if self.cfg.pre_mlp_cfg.hash_grid_cfg:
        #     aabb_min = self.aabb_min.to(xyz.device)
        #     aabb_max = self.aabb_max.to(xyz.device)
        #     xyz = (xyz - aabb_min) / (aabb_max - aabb_min)
        x = self.pre_mlp(xyz)
        x = x.float()
        x = F.relu(x+emb[None, :])
        x = self.mlp(x)
        x = x.float()
        x = torch.sigmoid(x)  # shape (N, 2), in [-1, 1]
        return x
    

class ResidualNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pre_mlp = build_mlp(cfg.pre_mlp_cfg, 5, cfg.emb_dim)
        self.mlp = build_mlp(cfg.mlp_cfg, cfg.emb_dim, 3)
        # self.aabb_min = torch.tensor(cfg.aabb_min) if cfg.aabb_min else None
        # self.aabb_max = torch.tensor(cfg.aabb_max) if cfg.aabb_max else None
        # self.xyz_offset = torch.tensor(cfg.xyz_offset) if cfg.xyz_offset else None
        # self.xyz_scale = torch.tensor(cfg.xyz_scale) if cfg.xyz_scale else None
        self.cfg = cfg
    
    def forward(self, xyz, emb):
        # xyz: npts, 3
        # emb: emb_dim,
        # if self.xyz_offset is not None and self.xyz_scale is not None:
        #     xyz_offset = self.xyz_offset.to(xyz.device)
        #     xyz_scale = self.xyz_scale.to(xyz.device)
        #     xyz = (xyz - xyz_offset) / xyz_scale

        # if self.cfg.pre_mlp_cfg.hash_grid_cfg:
        #     aabb_min = self.aabb_min.to(xyz.device)
        #     aabb_max = self.aabb_max.to(xyz.device)
        #     xyz = (xyz - aabb_min) / (aabb_max - aabb_min)
        x = self.pre_mlp(xyz)
        x = x.float()
        x = F.relu(x+emb[None, :])
        x = self.mlp(x)
        x = x.float()
        x = torch.sigmoid(x)  # shape (N, 2), in [-1, 1]
        return x
    
class GridDeforming(nn.Module):
    """
    UV 空间变形网络
    
    输入: uv 坐标 [N, 2]，范围 [-1, 1]
    输出: 变形后的 uv 坐标 [N, 2]，范围 [-1, 1]
    
    两种模式:
    1. offset 模式: deformed_uv = uv + offset(uv)，offset 受限制以保证输出在 [-1, 1]
    2. direct 模式: deformed_uv = tanh(network(uv))，直接输出 [-1, 1]
    """
    def __init__(self, cfg=None):
        super(GridDeforming, self).__init__()
        
        # 默认配置
        if cfg is None:
            cfg = Dict({
                'hidden_dim': 64,
                'num_layers': 3,
                'mode': 'direct',  # 'offset' or 'direct'
                'max_offset': 0.1,  # offset 模式下的最大偏移量
            })
        
        self.cfg = cfg
        
        # 安全获取配置值，处理 OmegaConf DictConfig
        def safe_get(cfg, key, default):
            val = getattr(cfg, key, None)
            if val is None:
                val = cfg.get(key, default) if hasattr(cfg, 'get') else default
            # 确保返回的是 Python 原生类型
            if hasattr(val, 'item'):  # 如果是 tensor
                return val.item()
            return val if val is not None else default
        
        self.mode = safe_get(cfg, 'mode', 'direct')
        self.max_offset = float(safe_get(cfg, 'max_offset', 0.1))
        hidden_dim = int(safe_get(cfg, 'hidden_dim', 64))
        # 支持 num_layers 和 n_layers 两种配置名
        n_layers = safe_get(cfg, 'num_layers', None)
        if n_layers is None:
            n_layers = safe_get(cfg, 'n_layers', 3)
        n_layers = int(n_layers)
        
        # 构建 MLP
        # 输入: uv [N, 2]
        # 输出: offset [N, 2] 或 deformed_uv [N, 2]
        layers = []
        in_dim = 2
        for i in range(n_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU(True))
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, 2))
        
        self.mlp = nn.Sequential(*layers)
        
        # 初始化最后一层为接近零，使初始变形接近恒等映射
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, uv):
        """
        Args:
            uv: [N, 2]，UV 坐标，范围 [-1, 1]
        
        Returns:
            deformed_uv: [N, 2]，变形后的 UV 坐标，范围 [-1, 1]
        """
        if self.mode == 'offset':
            # Offset 模式: deformed_uv = uv + offset
            # offset 通过 tanh 限制在 [-max_offset, max_offset]
            offset = self.mlp(uv)  # [N, 2]
            offset = torch.tanh(offset) * self.max_offset  # 限制偏移量
            deformed_uv = uv + offset
            # 裁剪到 [-1, 1] 范围
            deformed_uv = torch.clamp(deformed_uv, -1.0, 1.0)
        else:
            # Direct 模式: 直接输出变形后的 UV
            deformed_uv = self.mlp(uv)
            deformed_uv = torch.tanh(deformed_uv)  # 输出范围 [-1, 1]
        
        return deformed_uv
    
    def get_offset(self, uv):
        """
        获取 UV 变形的偏移量（仅 offset 模式有意义）
        
        Args:
            uv: [N, 2]，UV 坐标
        
        Returns:
            offset: [N, 2]，偏移量
        """
        offset = self.mlp(uv)
        offset = torch.tanh(offset) * self.max_offset
        return offset

class UVNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pre_mlp = build_mlp(cfg.pre_mlp_cfg, 3, cfg.emb_dim)
        self.mlp = build_mlp(cfg.mlp_cfg, cfg.emb_dim, 2)
        self.aabb_min = torch.tensor(cfg.aabb_min) if cfg.aabb_min else None
        self.aabb_max = torch.tensor(cfg.aabb_max) if cfg.aabb_max else None
        self.xyz_offset = torch.tensor(cfg.xyz_offset) if cfg.xyz_offset else None
        self.xyz_scale = torch.tensor(cfg.xyz_scale) if cfg.xyz_scale else None
        self.cfg = cfg
        
        # ========== Cutting Net 集成 ==========
        # 用于处理无法无切割展平的曲面（如球面、环面）
        cutting_net_cfg = getattr(cfg, 'cutting_net_cfg', None)
        if cutting_net_cfg is not None:
            # 安全检查：OmegaConf 可能返回空 dict 或 DictConfig
            if hasattr(cutting_net_cfg, 'get'):
                self.enable_cutting = cutting_net_cfg.get('enable', False)
            elif isinstance(cutting_net_cfg, dict):
                self.enable_cutting = cutting_net_cfg.get('enable', False)
            else:
                self.enable_cutting = False
        else:
            self.enable_cutting = False
        
        if self.enable_cutting:
            self.cutting_net = CuttingNet(cutting_net_cfg)
        else:
            self.cutting_net = None
    
    def forward(self, xyz, emb, return_cut_info=False):
        """
        Args:
            xyz: [N, 3] - 3D 点坐标
            emb: [emb_dim] - geometry embedding
            return_cut_info: bool - 是否返回 cutting 信息（用于可视化或 loss 计算）
        
        Returns:
            uv: [N, 2] - UV 坐标，范围 [-1, 1]
            (可选) cut_info: dict - cutting 信息
        """
        # ========== Cutting 处理 ==========
        cut_gate = None
        xyz_original = xyz
        if self.enable_cutting and self.cutting_net is not None:
            xyz, cut_gate = self.cutting_net(xyz)  # xyz_cut, gate
        
        # ========== 原始 UV 映射逻辑 ==========
        if self.xyz_offset is not None and self.xyz_scale is not None:
            xyz_offset = self.xyz_offset.to(xyz.device)
            xyz_scale = self.xyz_scale.to(xyz.device)
            xyz = (xyz - xyz_offset) / xyz_scale

        if self.cfg.pre_mlp_cfg.hash_grid_cfg:
            aabb_min = self.aabb_min.to(xyz.device)
            aabb_max = self.aabb_max.to(xyz.device)
            xyz = (xyz - aabb_min) / (aabb_max - aabb_min)
        x = self.pre_mlp(xyz)
        x = x.float()
        x = F.relu(x+emb[None, :])
        x = self.mlp(x)
        x = x.float()
        uv = torch.tanh(x)  # shape (N, 2), in [-1, 1]
        
        if return_cut_info:
            cut_info = {
                'cut_gate': cut_gate,  # [N, 1] 或 None
                'xyz_original': xyz_original,  # [N, 3]
                'xyz_cut': xyz if self.enable_cutting else None,  # [N, 3] 或 None
            }
            return uv, cut_info
        return uv
    
    def get_cutting_gate(self, xyz):
        """获取 cutting gate（用于可视化）"""
        if self.enable_cutting and self.cutting_net is not None:
            return self.cutting_net.get_gate(xyz)
        return None
        
    
class InvUVNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pre_mlp = build_mlp(cfg.pre_mlp_cfg, 2, cfg.emb_dim)
        self.mlp = build_mlp(cfg.mlp_cfg, cfg.emb_dim, 3)
        self.n_sample_points = cfg.n_sample_points
        self.patch_scale = cfg.patch_scale
        self.cfg = cfg
        self.xyz_offset = torch.tensor(cfg.xyz_offset) if cfg.xyz_offset else None
        self.xyz_scale = torch.tensor(cfg.xyz_scale) if cfg.xyz_scale else None

    def sample(self, n_sample_points=None, device='cuda'):
        if n_sample_points is None:
            n_sample_points = self.n_sample_points
        with torch.no_grad():
            points = torch.rand(n_sample_points, 2).to(device).float()  # range (0, 1), uniform sampling
            points = points * 2.0 - 1.0  # to range (-1, 1)
        return points

    def patch_sample(self, n_sample_points=None, device='cuda', patch_size=0.3):
        """
        在 UV 平面上随机选一个中心点，在其附近局部采样
        
        Args:
            n_sample_points: 采样点数
            device: 设备
            patch_size: patch 半径，控制采样区域大小
        
        Returns:
            points: [N, 2]，范围 [-1, 1]
        """
        if n_sample_points is None:
            n_sample_points = self.n_sample_points
        with torch.no_grad():
            # 随机选一个中心点
            center = torch.rand(2).to(device).float() * 2.0 - 1.0  # [-1, 1]
            # 在中心点附近均匀采样
            offsets = (torch.rand(n_sample_points, 2).to(device).float() * 2.0 - 1.0) * patch_size
            points = center + offsets
            # 确保在 [-1, 1] 范围内
            points = torch.clamp(points, -1.0, 1.0)
        return points

    def forward(self, xyz, emb):
        # xyz: npts, 3
        # emb: emb_dim,
        if self.cfg.pre_mlp_cfg.hash_grid_cfg:
            xyz = xyz / 2 + 0.5
        x = self.pre_mlp(xyz)
        x = x.float()
        x = F.relu(x+emb[None, :])
        x = self.mlp(x)
        x = x.float()
        
        if self.xyz_offset is not None and self.xyz_scale is not None:
            xyz_offset = self.xyz_offset.to(xyz.device)
            xyz_scale = self.xyz_scale.to(xyz.device)
            x =  x * xyz_scale + xyz_offset
        return x


class NormalNet(nn.Module):
    """
    Normal Prediction Network
    
    从 UV 坐标预测 3D 法向量，架构与 InvUVNet 一致。
    
    输入：UV (2D) + geo_emb
    输出：3D 法向量 (范围 [-1, 1])
    
    架构:
        pre_mlp: UV (2D) -> emb_dim
        + geo_emb, ReLU
        mlp: emb_dim -> normal (3D)
        tanh: 限制输出到 [-1, 1]
    """
    
    def __init__(self, cfg, geo_emb_dim=None):
        """
        Args:
            cfg: 配置对象，需要包含 pre_mlp_cfg 和 mlp_cfg
                 如果没有这些配置，会使用默认的简单 MLP
            geo_emb_dim: 几何嵌入向量维度（用于兼容旧接口，如果 cfg 中有 emb_dim 则忽略）
        """
        super(NormalNet, self).__init__()
        
        self.cfg = cfg
        
        # 检查是否有完整的配置（pre_mlp_cfg, mlp_cfg）
        has_full_cfg = (cfg is not None and 
                        hasattr(cfg, 'pre_mlp_cfg') and 
                        hasattr(cfg, 'mlp_cfg') and
                        hasattr(cfg, 'emb_dim'))
        
        if has_full_cfg:
            # 使用与 InvUVNet 相同的架构
            self.pre_mlp = build_mlp(cfg.pre_mlp_cfg, 2, cfg.emb_dim)
            self.mlp = build_mlp(cfg.mlp_cfg, cfg.emb_dim, 3)
            self.emb_dim = cfg.emb_dim
            self.use_full_arch = True
        else:
            # 兼容旧接口：使用简单的 MLP
            self.use_full_arch = False
            
            # 安全获取配置值
            def safe_get(cfg, key, default):
                if cfg is None:
                    return default
                val = getattr(cfg, key, None)
                if val is None and hasattr(cfg, 'get'):
                    val = cfg.get(key, default)
                if val is None:
                    return default
                if hasattr(val, 'item'):
                    return val.item()
                return val
            
            hidden_dim = int(safe_get(cfg, 'hidden_dim', 64))
            num_layers = int(safe_get(cfg, 'num_layers', 3))
            self.emb_dim = geo_emb_dim if geo_emb_dim is not None else int(safe_get(cfg, 'emb_dim', 32))
            
            # 构建简单 MLP: UV (2) + geo_emb -> hidden -> ... -> normal (3)
            layers = []
            in_dim = 2 + self.emb_dim
            
            for i in range(num_layers - 1):
                layers.append(nn.Linear(in_dim if i == 0 else hidden_dim, hidden_dim))
                layers.append(nn.ReLU(True))
            
            layers.append(nn.Linear(hidden_dim, 3))
            self.simple_mlp = nn.Sequential(*layers)
    
    def forward(self, uv, geo_emb):
        """
        从 UV 坐标预测 3D 法向量
        
        Args:
            uv: [N, 2] UV 坐标，范围 [-1, 1]
            geo_emb: [emb_dim] 几何嵌入向量
        
        Returns:
            normal: [N, 3] 法向量，范围 [-1, 1]
        """
        if self.use_full_arch:
            # 使用与 InvUVNet 相同的架构
            # 检查是否需要对 UV 进行预处理 (hash grid)
            if hasattr(self.cfg, 'pre_mlp_cfg') and hasattr(self.cfg.pre_mlp_cfg, 'hash_grid_cfg') and self.cfg.pre_mlp_cfg.hash_grid_cfg:
                uv = uv / 2 + 0.5  # [-1, 1] -> [0, 1]
            
            x = self.pre_mlp(uv)
            x = x.float()
            x = F.relu(x + geo_emb[None, :])
            x = self.mlp(x)
            x = x.float()
        else:
            # 使用简单 MLP（兼容旧接口）
            N = uv.shape[0]
            if geo_emb.dim() == 1:
                geo_emb_expanded = geo_emb.unsqueeze(0).expand(N, -1)
            else:
                geo_emb_expanded = geo_emb
            
            inputs = torch.cat([uv, geo_emb_expanded], dim=-1)
            x = self.simple_mlp(inputs)
        
        # 使用 tanh 限制输出到 [-1, 1] 范围
        normal = torch.tanh(x)
        
        return normal


class NormalMap(nn.Module):
    """
    Normal Map - 基于纹理采样的法向量预测
    
    类似于 texture_map 的设计，使用一个可学习的 2D 法向量贴图，
    通过 UV 坐标采样获取对应的法向量。
    
    优点：
    1. 更直接、更高效（无需 MLP 前向传播）
    2. 可视化更直观
    3. 与 texture_map 设计一致
    
    输入：UV (2D)
    输出：归一化的 3D 法向量 (3D)
    
    配置选项：
    - resolution: 法向量贴图分辨率 (默认 256)
    - sampler: 采样方式，'grid_sample' 或 'nvdiffrast' (默认 'grid_sample')
    """
    
    def __init__(self, cfg, resolution=None):
        """
        Args:
            cfg: 配置对象，包含:
                - resolution: 法向量贴图分辨率 (默认 256)
                - sampler: 采样方式，'grid_sample' 或 'nvdiffrast' (默认 'grid_sample')
            resolution: 可直接指定分辨率（优先于 cfg）
        """
        super(NormalMap, self).__init__()
        
        self.cfg = cfg
        
        # 安全获取配置值
        def safe_get(cfg, key, default):
            if cfg is None:
                return default
            if hasattr(cfg, 'get'):
                val = cfg.get(key, default)
            elif hasattr(cfg, key):
                val = getattr(cfg, key)
            else:
                val = default
            return val if val is not None else default
        
        # 获取分辨率
        if resolution is not None:
            self.resolution = resolution
        else:
            self.resolution = safe_get(cfg, 'resolution', 256)
        self.resolution = int(self.resolution)
        
        # 获取采样方式
        self.sampler = safe_get(cfg, 'sampler', 'grid_sample')
        if self.sampler == 'nvdiffrast' and not NVDIFFRAST_AVAILABLE:
            print("Warning: nvdiffrast not available, falling back to grid_sample")
            self.sampler = 'grid_sample'
        
        # 初始化 nvdiffrast context（如果使用）
        self.glctx = None
        if self.sampler == 'nvdiffrast':
            try:
                self.glctx = dr.RasterizeCudaContext()
            except Exception as e:
                print(f"Warning: Failed to create nvdiffrast context: {e}, falling back to grid_sample")
                self.sampler = 'grid_sample'
        
        # 初始化法向量贴图 [H, W, 3]
        # 初始化为 (0, 0, 1) - 朝向 +Z 方向
        normal_map = torch.zeros(self.resolution, self.resolution, 3)
        normal_map[:, :, 2] = 1.0  # z = 1
        self._normal_map = nn.Parameter(normal_map)
    
    @property
    def normal_map(self):
        """获取法向量贴图 [H, W, 3]，范围 [-1, 1]"""
        # 直接返回，不归一化，作为 RGB 值使用
        return self._normal_map
    
    def get_normal_map_visualization(self):
        """
        获取法向量贴图的可视化 [3, H, W]
        法向量 [-1, 1] -> RGB [0, 1]
        """
        normal = self.normal_map  # [H, W, 3]
        rgb = (normal + 1.0) / 2.0  # [H, W, 3]
        return rgb.permute(2, 0, 1)  # [3, H, W]
    
    def forward(self, uv, geo_emb=None):
        """
        从 UV 坐标采样法向量
        
        Args:
            uv: [N, 2] UV 坐标，范围 [-1, 1]
            geo_emb: 未使用，保持接口一致
        
        Returns:
            normal: [N, 3] 法向量，范围 [-1, 1]
        """
        # 获取法向量贴图
        normal_map = self.normal_map  # [H, W, 3]
        
        # 翻转 v 轴以匹配图像坐标系
        # UV 空间中 v 向上为正，但图像/纹理坐标系中 y 向下为正
        uv_flipped = torch.stack([uv[:, 0], -uv[:, 1]], dim=-1)  # [N, 2]
        
        if self.sampler == 'nvdiffrast' and self.glctx is not None:
            # 使用 nvdiffrast 采样
            # 坐标转换: [-1, 1] -> [0, 1]
            uv_nvdiff = (uv_flipped + 1.0) / 2.0  # [N, 2]
            
            # 纹理格式转换: [H, W, 3] -> [1, H, W, 3]
            texture_nhwc = normal_map.unsqueeze(0).contiguous()  # [1, H, W, 3]
            
            # UV 格式转换: [N, 2] -> [1, 1, N, 2]
            uv_merged = uv_nvdiff.unsqueeze(0).unsqueeze(0).contiguous()  # [1, 1, N, 2]
            
            # 采样
            sampled = dr.texture(
                texture_nhwc,  # [1, H, W, C]
                uv_merged,     # [1, 1, N, 2]
                filter_mode='linear',
                boundary_mode='clamp'
            )  # [1, 1, N, 3]
            
            normals = sampled.squeeze(0).squeeze(0)  # [N, 3]
        else:
            # 使用 grid_sample 采样（默认）
            # 转换为 grid_sample 格式 [1, C, H, W]
            normal_tex = normal_map.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
            
            # grid_sample 需要 [1, H_out, W_out, 2] 格式
            grid = uv_flipped.unsqueeze(0).unsqueeze(0)  # [1, 1, N, 2]
            
            # 采样
            sampled = F.grid_sample(
                normal_tex,
                grid,
                mode='bilinear',
                padding_mode='border',
                align_corners=True
            )  # [1, 3, 1, N]
            
            normals = sampled.squeeze(0).squeeze(1).permute(1, 0)  # [N, 3]
        
        # 直接返回采样值，不归一化
        # normal 作为 [-1, 1] 范围的 RGB 值使用
        return normals

