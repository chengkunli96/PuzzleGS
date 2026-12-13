import torch
from torch import nn
import torch.nn.functional as F
from addict import Dict
from .utils import build_mlp, safe_get


try:
    import nvdiffrast.torch as dr
    NVDIFFRAST_AVAILABLE = True
except ImportError:
    dr = None
    NVDIFFRAST_AVAILABLE = False


class CuttingNet(nn.Module):
    """Predict a spatial offset and optional gate before UV projection."""
    def __init__(self, cfg=None):
        super(CuttingNet, self).__init__()

        if cfg is None:
            cfg = Dict({
                'hidden_dim': 64,
                'num_layers': 3,
                'use_gate': False,
            })

        self.cfg = cfg

        self.use_gate = safe_get(cfg, 'use_gate', False)
        hidden_dim = int(safe_get(cfg, 'hidden_dim', 64))
        n_layers = safe_get(cfg, 'num_layers', None)
        if n_layers is None:
            n_layers = safe_get(cfg, 'n_layers', 3)
        n_layers = int(n_layers)

        layers = []
        in_dim = 3
        for i in range(n_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU(True))
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, 3))
        self.mlp = nn.Sequential(*layers)

        if self.use_gate:
            gate_layers = []
            in_dim = 3
            for i in range(2):
                gate_layers.append(nn.Linear(in_dim, hidden_dim // 2))
                gate_layers.append(nn.ReLU(True))
                in_dim = hidden_dim // 2
            gate_layers.append(nn.Linear(hidden_dim // 2, 1))
            self.gate_mlp = nn.Sequential(*gate_layers)

        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        if self.use_gate:

            nn.init.zeros_(self.gate_mlp[-1].weight)
            nn.init.constant_(self.gate_mlp[-1].bias, -2.0)

    def forward(self, xyz):

        if self.use_gate:
            gate = torch.sigmoid(self.gate_mlp(xyz))
        else:
            gate = torch.ones(xyz.shape[0], 1, device=xyz.device)

        offset = self.mlp(xyz)  # [N, 3]
        return xyz + offset * gate


class GridDeforming(nn.Module):
    """Deform canonical UV points before inverse mapping."""
    def __init__(self, cfg=None):
        super(GridDeforming, self).__init__()

        if cfg is None:
            cfg = Dict({
                'hidden_dim': 64,
                'num_layers': 3,
                'mode': 'direct',  # 'offset' or 'direct'
                'max_offset': 0.1,
            })

        self.cfg = cfg

        self.mode = safe_get(cfg, 'mode', 'direct')
        self.max_offset = float(safe_get(cfg, 'max_offset', 0.1))
        hidden_dim = int(safe_get(cfg, 'hidden_dim', 64))

        n_layers = safe_get(cfg, 'num_layers', None)
        if n_layers is None:
            n_layers = safe_get(cfg, 'n_layers', 3)
        n_layers = int(n_layers)

        layers = []
        in_dim = 2
        for i in range(n_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU(True))
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, 2))

        self.mlp = nn.Sequential(*layers)

        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, uv):
        if self.mode == 'offset':

            offset = self.mlp(uv)  # [N, 2]
            offset = torch.tanh(offset) * self.max_offset
            deformed_uv = uv + offset

            deformed_uv = torch.clamp(deformed_uv, -1.0, 1.0)
        else:

            deformed_uv = self.mlp(uv)
            deformed_uv = torch.tanh(deformed_uv)

        return deformed_uv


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

        cutting = cfg.get('cutting_net_cfg') or {}
        self.cutting_net = CuttingNet(cutting) if cutting.get('enable', False) else None

    def forward(self, xyz, emb):
        if self.cutting_net is not None:
            xyz = self.cutting_net(xyz)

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
        return torch.tanh(x)


class InvUVNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pre_mlp = build_mlp(cfg.pre_mlp_cfg, 2, cfg.emb_dim)
        self.mlp = build_mlp(cfg.mlp_cfg, cfg.emb_dim, 3)
        self.n_sample_points = cfg.n_sample_points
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
        """Draw groups of nearby UV samples for local regularization."""
        if n_sample_points is None:
            n_sample_points = self.n_sample_points
        with torch.no_grad():

            center = torch.rand(2).to(device).float() * 2.0 - 1.0  # [-1, 1]

            offsets = (torch.rand(n_sample_points, 2).to(device).float() * 2.0 - 1.0) * patch_size
            points = center + offsets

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
    """Predict a surface normal from a UV coordinate and geometry embedding."""

    def __init__(self, cfg, geo_emb_dim=None):
        super(NormalNet, self).__init__()

        self.cfg = cfg

        has_full_cfg = (cfg is not None and
                        hasattr(cfg, 'pre_mlp_cfg') and
                        hasattr(cfg, 'mlp_cfg') and
                        hasattr(cfg, 'emb_dim'))

        if has_full_cfg:

            self.pre_mlp = build_mlp(cfg.pre_mlp_cfg, 2, cfg.emb_dim)
            self.mlp = build_mlp(cfg.mlp_cfg, cfg.emb_dim, 3)
            self.emb_dim = cfg.emb_dim
            self.use_full_arch = True
        else:

            self.use_full_arch = False

            hidden_dim = int(safe_get(cfg, 'hidden_dim', 64))
            num_layers = int(safe_get(cfg, 'num_layers', 3))
            self.emb_dim = geo_emb_dim if geo_emb_dim is not None else int(safe_get(cfg, 'emb_dim', 32))

            layers = []
            in_dim = 2 + self.emb_dim

            for i in range(num_layers - 1):
                layers.append(nn.Linear(in_dim if i == 0 else hidden_dim, hidden_dim))
                layers.append(nn.ReLU(True))

            layers.append(nn.Linear(hidden_dim, 3))
            self.simple_mlp = nn.Sequential(*layers)

    def forward(self, uv, geo_emb):
        if self.use_full_arch:

            if hasattr(self.cfg, 'pre_mlp_cfg') and hasattr(self.cfg.pre_mlp_cfg, 'hash_grid_cfg') and self.cfg.pre_mlp_cfg.hash_grid_cfg:
                uv = uv / 2 + 0.5  # [-1, 1] -> [0, 1]

            x = self.pre_mlp(uv)
            x = x.float()
            x = F.relu(x + geo_emb[None, :])
            x = self.mlp(x)
            x = x.float()
        else:

            N = uv.shape[0]
            if geo_emb.dim() == 1:
                geo_emb_expanded = geo_emb.unsqueeze(0).expand(N, -1)
            else:
                geo_emb_expanded = geo_emb

            inputs = torch.cat([uv, geo_emb_expanded], dim=-1)
            x = self.simple_mlp(inputs)

        normal = torch.tanh(x)

        return normal


class NormalMap(nn.Module):
    """Sample a learnable normal field in normalized UV coordinates."""

    def __init__(self, cfg, resolution=None):
        super(NormalMap, self).__init__()

        self.cfg = cfg

        if resolution is not None:
            self.resolution = resolution
        else:
            self.resolution = safe_get(cfg, 'resolution', 256)
        self.resolution = int(self.resolution)

        self.sampler = safe_get(cfg, 'sampler', 'grid_sample')
        if self.sampler == 'nvdiffrast' and not NVDIFFRAST_AVAILABLE:
            print("Warning: nvdiffrast not available, falling back to grid_sample")
            self.sampler = 'grid_sample'

        self.glctx = None
        if self.sampler == 'nvdiffrast':
            try:
                self.glctx = dr.RasterizeCudaContext()
            except Exception as e:
                print(f"Warning: Failed to create nvdiffrast context: {e}, falling back to grid_sample")
                self.sampler = 'grid_sample'

        normal_map = torch.zeros(self.resolution, self.resolution, 3)
        normal_map[:, :, 2] = 1.0  # z = 1
        self._normal_map = nn.Parameter(normal_map)

    @property
    def normal_map(self):
        """Return the HWC normal field in [-1, 1]."""

        return self._normal_map

    def get_normal_map_visualization(self):
        """Map normals to CHW display colors in [0, 1]."""
        normal = self.normal_map  # [H, W, 3]
        rgb = (normal + 1.0) / 2.0  # [H, W, 3]
        return rgb.permute(2, 0, 1)  # [3, H, W]

    def forward(self, uv, geo_emb=None):

        normal_map = self.normal_map  # [H, W, 3]

        uv_flipped = torch.stack([uv[:, 0], -uv[:, 1]], dim=-1)  # [N, 2]

        if self.sampler == 'nvdiffrast' and self.glctx is not None:

            uv_nvdiff = (uv_flipped + 1.0) / 2.0  # [N, 2]

            texture_nhwc = normal_map.unsqueeze(0).contiguous()  # [1, H, W, 3]

            uv_merged = uv_nvdiff.unsqueeze(0).unsqueeze(0).contiguous()  # [1, 1, N, 2]

            sampled = dr.texture(
                texture_nhwc,  # [1, H, W, C]
                uv_merged,     # [1, 1, N, 2]
                filter_mode='linear',
                boundary_mode='clamp'
            )  # [1, 1, N, 3]

            normals = sampled.squeeze(0).squeeze(0)  # [N, 3]
        else:

            normal_tex = normal_map.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]

            grid = uv_flipped.unsqueeze(0).unsqueeze(0)  # [1, 1, N, 2]

            sampled = F.grid_sample(
                normal_tex,
                grid,
                mode='bilinear',
                padding_mode='border',
                align_corners=True
            )  # [1, 3, 1, N]

            normals = sampled.squeeze(0).squeeze(1).permute(1, 0)  # [N, 3]

        return normals
