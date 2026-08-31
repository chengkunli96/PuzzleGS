import numpy as np
import random
import torch
import torch.nn as nn
import torch.autograd as autograd
import torch.nn.functional as F
from pytorch3d.ops import knn_points


def random_tangent_vectors(normals):
    """
    Generate random orthogonal tangent vectors given a normal vector.

    :param normal: The normal vector of shape (num_points, 3)
    :return: Two lists orthogonal tangent vectors of shape (num_points) each.
    """
    num_points = normals.shape[0]

    # Normalize the normal vectors
    normals = normals / torch.norm(normals, dim=1, keepdim=True)

    # Generate random vectors and ensure they are orthogonal to the normal vectors
    tangent1 = torch.rand((num_points, 3), device=normals.device)
    tangent1 -= (tangent1 * normals).sum(dim=1, keepdim=True) * normals
    tangent1 /= torch.norm(tangent1, dim=1, keepdim=True)

    # Compute the second tangent vector using the cross product
    tangent2 = torch.linalg.cross(normals, tangent1)
    tangent2 /= torch.norm(tangent2, dim=1, keepdim=True)

    return tangent1, tangent2


def extract_edge_points(points, uv_points, K, threshold):
    
    # Get K+1 nearest neighbors (including the point itself)
    knn_idx = get_knn_idx(points, points, K+1)[:, 1:]  # [N, K], exclude self
    
    # the corresponding uvs of the K nearest neighbors
    uvs_mapped = index_points(uv_points, knn_idx)  # [N, K, 2]

    dists = ((uv_points.unsqueeze(1) - uvs_mapped) ** 2).sum(dim=-1).sqrt() # [N, K]
    dists_max = dists.max(dim=-1)[0] # [N]
    
    edge_mask = (dists_max.squeeze(0) > threshold) # [N]
    return edge_mask


def compute_jacobian(mlp, emb, points, edge_neighbors=3, edge_threshold=0.02, max_norm_ratio=5.0):
    """
    Compute the Jacobian matrix of the MLP at point x using automatic differentiation.
    J[i] = [ ∂u/∂x  ∂v/∂x ]
           [ ∂u/∂y  ∂v/∂y ]
           [ ∂u/∂z  ∂v/∂z ]
    
    :param mlp: The MLP representing the texture coordinate mapping.
    :param points: The input point of shape (num_points, 3).
    :param edge_neighbors: Number of neighbors to check for edge detection.
    :param edge_threshold: UV distance threshold for edge detection.
    :param max_norm_ratio: Maximum allowed Jacobian norm ratio relative to median.
                           Used to clamp abnormally large Jacobians near seams.
    :return: The Jacobian matrix of shape (num_points, 3, 2), and edge_mask.
    """
    # Compute the gradient with respect to the input
    points.requires_grad_(True)
    y = mlp(points, emb)  # y shape (num_points, 2)

    jacobian = []
    for i in range(y.shape[1]):  # here y.shape[1] is 2, means (u, v)
        grads = autograd.grad(
            outputs=y[:, i],
            inputs=points,
            grad_outputs=torch.ones_like(y[:, i]),
            retain_graph=True,
            create_graph=True,
        )[0]
        jacobian.append(grads)

    jacobian = torch.stack(jacobian, dim=-1)  # (num_points, 3, 2)
    
    # ===== Jacobian 范数截断：防止 seam 附近梯度爆炸 =====
    # 计算每个点的 Jacobian Frobenius 范数
    jacobian_norm = torch.norm(jacobian, dim=(1, 2))  # [N]
    
    # 使用中位数作为基准（比均值更鲁棒）
    median_norm = jacobian_norm.median().detach()
    max_allowed = median_norm * max_norm_ratio
    
    # 计算缩放因子：对于范数超过 max_allowed 的点，进行缩放
    # scale = min(max_allowed / norm, 1.0)
    # 这样超过阈值的 Jacobian 会被缩放到 max_allowed，而正常的保持不变
    scale = torch.clamp(max_allowed / (jacobian_norm + 1e-8), max=1.0)  # [N]
    
    # 应用缩放（保持梯度流动）
    jacobian = jacobian * scale.unsqueeze(-1).unsqueeze(-1)

    # valide mask to avoid cutting seam (仍然保留用于监控)
    edge_mask = extract_edge_points(
        points, y, K=edge_neighbors, threshold=edge_threshold
    )  # (num_points, )

    return jacobian, edge_mask



def compute_uv_vectors(mlp, emb, points, normals, epsilon=1e-2):
    """
    Compute the UV vectors for given point x using the MLP and perturbations.

    :param mlp: The MLP representing the texture coordinate mapping.
    :param points: The input points of shape (num_points, 3).
    :param normal: The normal vector at point x of shape (num_points, 3).
    :param epsilon: Small perturbation value.
    :return: The UV vectors Dti(εpx) and Dti(εqx).
    """
    tangent1, tangent2 = random_tangent_vectors(normals)

    jacobian, edge_mask = compute_jacobian(mlp, emb, points, edge_neighbors=3, edge_threshold=0.02)

    # Transform the tangent vectors using the Jacobian matrix
    # jacobian.transpose(1, 2) shape is (num_points, 2, 3)
    # tangent1.unsqueeze(-1) shape is (num_points, 3, 1)
    # Dti_pxs.shape is (num_points, 2)
    Dti_pxs = torch.bmm(
        jacobian.transpose(1, 2), epsilon * tangent1.unsqueeze(-1)
    ).squeeze(-1)
    Dti_qxs = torch.bmm(
        jacobian.transpose(1, 2), epsilon * tangent2.unsqueeze(-1)
    ).squeeze(-1)

    return Dti_pxs, Dti_qxs


def conformal_loss(mlp, emb, points, normals, epsilon=0.01):
    loss = 0

    # pred_uv = model.texture_coordinate_mlp(points, chart_idx)
    # tangent1, tangent2 = random_tangent_vectors(normals)
    # pxs = points + epsilon * tangent1
    # qxs = points + epsilon * tangent2
    # Dti_pxs = (model.texture_coordinate_mlp(pxs, chart_idx) - pred_uv) / epsilon
    # Dti_qxs = (model.texture_coordinate_mlp(qxs, chart_idx) - pred_uv) / epsilon

    Dti_pxs, Dti_qxs = compute_uv_vectors(
        mlp, emb, points, normals, epsilon
    )
    cosine_similarity = torch.sum(Dti_pxs * Dti_qxs, dim=1) / (
        torch.norm(Dti_pxs, dim=1) * torch.norm(Dti_qxs, dim=1)
    )
    loss += (cosine_similarity**2).mean()
    return loss


def stretch_loss(mlp, emb, points, normals, sigma: nn.Parameter, epsilon=0.01):
    loss = 0

    # pred_uv = model.texture_coordinate_mlp(points, chart_idx)
    # tangent1, tangent2 = random_tangent_vectors(normals)
    # pxs = points + epsilon * tangent1
    # qxs = points + epsilon * tangent2
    # Dti_pxs = (model.texture_coordinate_mlp(pxs, chart_idx) - pred_uv) / epsilon
    # Dti_qxs = (model.texture_coordinate_mlp(qxs, chart_idx) - pred_uv) / epsilon

    Dti_pxs, Dti_qxs = compute_uv_vectors(
        mlp, emb, points, normals, epsilon
    )
    # pad with zeros to make the cross product work
    Dti_pxs = torch.cat(
        (Dti_pxs, torch.zeros(Dti_pxs.shape[0], 1, device=Dti_pxs.device)), 1
    )
    Dti_qxs = torch.cat(
        (Dti_qxs, torch.zeros(Dti_qxs.shape[0], 1, device=Dti_qxs.device)), 1
    )
    area = torch.norm(torch.linalg.cross(Dti_pxs, Dti_qxs), dim=1)
    loss += ((area - sigma) ** 2).mean()
    return loss


def isotropic_loss_rigid_stable(mlp, emb, points, reg=1e-4):
    """
    数值稳定版本的刚性各向同性损失
    添加正则化项避免矩阵接近奇异
    """
    jacobian, edge_mask = compute_jacobian(mlp, emb, points)
    
    # 度量张量 G = JᵀJ
    metric_tensor = torch.bmm(
        jacobian.transpose(1, 2), 
        jacobian
    )  # (num_points, 2, 2)
    
    # 添加正则化项，避免奇异矩阵
    identity = torch.eye(2, device=metric_tensor.device).unsqueeze(0)
    metric_tensor_reg = metric_tensor + reg * identity
    
    # 第一项: ‖G‖_F
    frob_norm = torch.norm(metric_tensor, p='fro', dim=(1, 2))
    term1 = frob_norm.mean()
    
    # 第二项: ‖G⁻¹‖_F
    metric_tensor_inv = torch.linalg.inv(metric_tensor_reg)
    frob_norm_inv = torch.norm(metric_tensor_inv, p='fro', dim=(1, 2))
    term2 = frob_norm_inv.mean()
    
    loss = term1 + term2
    
    return loss


def distortion_loss(mlp, emb, points, normals, sigma: nn.Parameter, epsilon=0.01, reg=1e-4, edge_neighbors=3, edge_threshold=0.02, use_edge_mask=True, max_norm_ratio=5.0):
    """
    计算 distortion loss，包含 conformal loss、stretch loss 和 isotropic loss
    
    Args:
        mlp: UV 网络
        emb: 几何嵌入
        points: 输入点 (num_points, 3)
        normals: 法向量 (num_points, 3)
        sigma: 可学习的面积参数
        epsilon: 扰动值
        reg: 正则化项
        use_edge_mask: 是否使用 edge mask 过滤边缘点，默认 True
        max_norm_ratio: Jacobian 范数截断比例，默认 5.0
                        超过中位数 * max_norm_ratio 的 Jacobian 会被截断
                        用于防止 seam 附近梯度爆炸，同时保持 distortion 约束
    
    Returns:
        loss: 总 distortion loss
    """
    loss = 0

    tangent1, tangent2 = random_tangent_vectors(normals)  # (num_points, 3), num_points is B
    jacobian, edge_mask = compute_jacobian(mlp, emb, points, edge_neighbors=edge_neighbors, edge_threshold=edge_threshold, max_norm_ratio=max_norm_ratio)  # (num_points, 3, 2), edge_mask: (num_points,)
    
    # 根据 use_edge_mask 参数决定是否使用边缘掩码
    if use_edge_mask:
        valid_mask = ~edge_mask  # (num_points,) Boolean mask, True for non-edge points
        
        # 如果所有点都是边缘点,返回0损失
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=points.device, requires_grad=True)
    else:
        # 不使用 edge mask，所有点都参与计算
        valid_mask = torch.ones(points.shape[0], dtype=torch.bool, device=points.device)
    
    Dti_pxs = torch.bmm(
        jacobian.transpose(1, 2), epsilon * tangent1.unsqueeze(-1)
    ).squeeze(-1)  # (num_points, 3, 2)
    Dti_qxs = torch.bmm(
        jacobian.transpose(1, 2), epsilon * tangent2.unsqueeze(-1)
    ).squeeze(-1)  # (num_points, 3, 2)

    # ===== Conformal Loss (只计算有效点) =====
    Dti_pxs_valid = Dti_pxs[valid_mask]  # (num_valid, 2)
    Dti_qxs_valid = Dti_qxs[valid_mask]  # (num_valid, 2)
    
    cosine_similarity = torch.sum(Dti_pxs_valid * Dti_qxs_valid, dim=1) / (
        torch.norm(Dti_pxs_valid, dim=1) * torch.norm(Dti_qxs_valid, dim=1) + 1e-8
    )
    conformal_loss = (cosine_similarity**2).mean()

    # ===== Stretch Loss (只计算有效点) =====
    # Pad with zeros to make the cross product work
    Dti_pxs_padded = torch.cat(
        (Dti_pxs_valid, torch.zeros(Dti_pxs_valid.shape[0], 1, device=Dti_pxs.device)), 1
    )  # (num_valid, 3)
    Dti_qxs_padded = torch.cat(
        (Dti_qxs_valid, torch.zeros(Dti_qxs_valid.shape[0], 1, device=Dti_qxs.device)), 1
    )  # (num_valid, 3)
    
    area = torch.norm(torch.linalg.cross(Dti_pxs_padded, Dti_qxs_padded), dim=1)
    stretch_loss = ((area - sigma) ** 2).mean()

    # ===== Isotropic Loss (只计算有效点) =====
    jacobian_valid = jacobian[valid_mask]  # (num_valid, 3, 2)
    
    JtJ = torch.bmm(
        jacobian_valid.transpose(1, 2), 
        jacobian_valid
    )  # (num_valid, 2, 2)
    
    identity = torch.eye(2, device=JtJ.device).unsqueeze(0)
    JtJ = JtJ + reg * identity
    
    # 第一项: ‖G‖_F
    frob_norm = torch.norm(JtJ, p='fro', dim=(1, 2))
    term1 = frob_norm.mean()
    
    # 第二项: ‖G⁻¹‖_F
    JtJ_inv = torch.linalg.inv(JtJ)
    frob_norm_inv = torch.norm(JtJ_inv, p='fro', dim=(1, 2))
    term2 = frob_norm_inv.mean()
    isoloss = term1 + term2

    # 总损失
    loss = 0.1 * isoloss + 0.4 * conformal_loss + 0.1 * stretch_loss

    return loss
    

def index_points(source, idx):
    """
    Index points from source using idx.
    Args:
        source: [N, C] - source points
        idx: [N, K] - indices
    Returns:
        source_fetched: [N, K, C] - indexed points
    """
    # Direct indexing: source[idx] automatically broadcasts
    # idx: [N, K] -> each value is an index into source's first dimension
    # source[idx]: [N, K, C]
    return source[idx]

def get_knn_idx(source, query, K):
    """
    Get K nearest neighbors using PyTorch3D's knn.
    Args:
        source: [N, C] - source points
        query: [M, C] - query points
        K: int - number of nearest neighbors
    Returns:
        knn_idx: [M, K] - indices of K nearest neighbors
    """

    # Detach for memory efficiency
    source_detached = source.detach()
    query_detached = query.detach()
    
    # knn_points expects [B, N, C] format
    # Add batch dimension
    source_batch = source_detached.unsqueeze(0)  # [1, N, C]
    query_batch = query_detached.unsqueeze(0)    # [1, M, C]
    
    # Compute kNN
    knn_result = knn_points(query_batch, source_batch, K=K, return_nn=False)
    
    # Extract indices and remove batch dimension
    knn_idx = knn_result.idx.squeeze(0)  # [M, K]
    
    return knn_idx.long()

def repulsion_loss(points, K, min_euc_dist):
    """
    Compute repulsion loss to prevent points from being too close.
    Args:
        points: [N, C] - input points (N points, C dimensions)
        K: int - number of nearest neighbors to consider
        min_euc_dist: float - minimum desired distance between points
    Returns:
        loss: scalar - repulsion loss
    """
    # Get K+1 nearest neighbors (including the point itself)
    knn_idx = get_knn_idx(points, points, K+1)[:, 1:]  # [N, K], exclude self
    
    # Get coordinates of K nearest neighbors
    knn_points = index_points(points, knn_idx)  # [N, K, C]
    
    # Calculate distances to K nearest neighbors
    # points: [N, C] -> [N, 1, C]
    # knn_points: [N, K, C]
    knn_distances = torch.sqrt(
        ((points.unsqueeze(1) - knn_points)**2).sum(dim=-1) + 1e-8
    )  # [N, K]
    
    # Penalize distances smaller than min_euc_dist
    loss = F.relu(min_euc_dist - knn_distances).mean()
    
    return loss


def batch_normalize_uv_points(uv_points):
    """
    Normalize UV points to [-1, 1] range.
    Args:
        uv_points: [N, 2] - UV coordinates
    Returns:
        uv_points_normalized: [N, 2] - normalized UV coordinates in [-1, 1]
    """
    # uv_points: [N, 2]
    points_min = uv_points.min(dim=0)[0]  # [2]
    points_max = uv_points.max(dim=0)[0]  # [2]
    
    # 计算中心点
    norm_c = (points_min + points_max) / 2.0  # [2]
    
    # 中心化
    uv_points_centralized = uv_points - norm_c.unsqueeze(0)  # [N, 2]
    
    # 计算最大范数(用于归一化到 [-1, 1])
    norm_scale = torch.norm(uv_points_centralized, p=2, dim=-1).max()  # scalar
    
    # 归一化
    uv_points_normalized = uv_points_centralized / (norm_scale + 1e-8)  # [N, 2]
    
    return uv_points_normalized


def svd_distortion_loss(
    jacobian: torch.Tensor,
    target_sigma: float = 1.0,
    max_sigma: float = 10.0,
    conformal_weight: float = 1.0,
    stretch_weight: float = 0.1,
    eps: float = 1e-8
):
    """
    基于 SVD 的 distortion loss，使用 Jacobian 的奇异值来衡量形变。
    
    相比于随机切向量方法，SVD 方法直接分析 Jacobian 的本征结构，
    能够准确捕捉最大和最小拉伸方向，避免采样随机性带来的噪声，
    且在 seam 边界处更加稳定（因为不需要在 UV 空间采样邻域点）。
    
    理论基础:
    - Jacobian J: 2x3 矩阵，描述从 UV(2D) 到 3D 空间的局部映射
    - SVD: J = U @ Σ @ V^T，其中 Σ 的对角元素 σ₁, σ₂ 是奇异值
    - 奇异值表示沿主轴方向的拉伸因子
    - 共形映射 (conformal): σ₁ = σ₂（各向同性拉伸）
    - 等距映射 (isometric): σ₁ = σ₂ = 1（保持距离）
    
    Loss 组成:
    1. Conformal loss: 惩罚 σ₁/σ₂ 偏离 1（各向异性形变）
    2. Stretch loss: 惩罚 σ 偏离 target_sigma（控制整体缩放）
    3. Truncation: 截断过大的奇异值，避免 seam 边界的数值爆炸
    
    Args:
        jacobian: [N, 2, 3] - Jacobian 矩阵，∂xyz/∂uv
        target_sigma: float - 目标奇异值，用于 stretch loss
        max_sigma: float - 最大允许奇异值，用于 seam 鲁棒性
        conformal_weight: float - conformal loss 权重
        stretch_weight: float - stretch loss 权重
        eps: float - 数值稳定性常数
    
    Returns:
        loss: scalar - 总 distortion loss
    """
    # jacobian: [N, 2, 3]
    # 计算 J^T @ J 得到 3x3 矩阵，但我们需要 2x2 的 metric tensor
    # 实际上我们有 J: 2x3，J @ J^T: 2x2，其特征值是 σ²
    
    # Method 1: 使用 torch.linalg.svdvals 直接计算奇异值
    # J: [N, 2, 3] -> svdvals: [N, 2]
    singular_values = torch.linalg.svdvals(jacobian)  # [N, 2], 按降序排列
    
    # 提取 σ₁ (大), σ₂ (小)
    sigma1 = singular_values[:, 0]  # [N], 最大奇异值
    sigma2 = singular_values[:, 1]  # [N], 最小奇异值
    
    # ========== Truncation for seam robustness ==========
    # 在 seam 边界，Jacobian 可能会很大（因为 UV 坐标跳变）
    # 截断过大的奇异值以提高鲁棒性
    sigma1_clipped = torch.clamp(sigma1, max=max_sigma)
    sigma2_clipped = torch.clamp(sigma2, min=eps, max=max_sigma)  # 避免除零
    
    # ========== Conformal loss ==========
    # 共形映射要求 σ₁ = σ₂
    # 使用 log 空间的差异更加对称: (log σ₁ - log σ₂)² = (log(σ₁/σ₂))²
    log_ratio = torch.log(sigma1_clipped + eps) - torch.log(sigma2_clipped + eps)
    conformal_loss = (log_ratio ** 2).mean()
    
    # 备选: 直接使用比值
    # ratio = sigma1_clipped / sigma2_clipped
    # conformal_loss = ((ratio - 1) ** 2).mean()
    
    # ========== Stretch loss ==========
    # 控制整体缩放因子接近 target_sigma
    # 使用几何平均值 sqrt(σ₁ * σ₂) 作为整体缩放的代表
    geometric_mean = torch.sqrt(sigma1_clipped * sigma2_clipped + eps)  # [N]
    
    # 在 log 空间衡量偏离
    log_stretch = torch.log(geometric_mean + eps) - torch.log(torch.tensor(target_sigma, device=jacobian.device) + eps)
    stretch_loss = (log_stretch ** 2).mean()
    
    # ========== 总损失 ==========
    loss = conformal_weight * conformal_loss + stretch_weight * stretch_loss
    
    return loss


def detect_uv_edge(uv: torch.Tensor, points: torch.Tensor, K: int = 3, threshold: float = 0.02):
    """
    检测 UV 空间中的 seam 边缘点。
    
    原理: 在 seam 边缘，3D 空间中相邻的点在 UV 空间中可能会有很大的跳变。
    通过比较 3D 邻域和 UV 邻域的一致性来检测这些边缘点。
    
    Args:
        uv: [N, 2] - UV 坐标
        points: [N, 3] - 3D 点坐标
        K: int - 邻居数量
        threshold: float - UV 跳变阈值
    
    Returns:
        edge_mask: [N] - bool 张量，True 表示边缘点
    """
    N = points.shape[0]
    device = points.device
    
    if N < K + 1:
        return torch.zeros(N, dtype=torch.bool, device=device)
    
    # 获取 3D 空间的 K 近邻
    knn_idx = get_knn_idx(points, points, K + 1)[:, 1:]  # [N, K], 排除自身
    
    # 获取邻居的 UV 坐标
    uv_neighbors = index_points(uv, knn_idx)  # [N, K, 2]
    
    # 计算 UV 距离
    uv_expanded = uv.unsqueeze(1)  # [N, 1, 2]
    uv_diff = torch.norm(uv_neighbors - uv_expanded, dim=-1)  # [N, K]
    
    # 计算 3D 距离
    points_neighbors = index_points(points, knn_idx)  # [N, K, 3]
    points_expanded = points.unsqueeze(1)  # [N, 1, 3]
    dist_3d = torch.norm(points_neighbors - points_expanded, dim=-1)  # [N, K]
    
    # 归一化 UV 距离（相对于 3D 距离）
    # 如果 UV 距离相对于 3D 距离过大，说明是边缘
    ratio = uv_diff / (dist_3d + 1e-8)  # [N, K]
    
    # 如果最大比值超过阈值，认为是边缘点
    max_ratio = ratio.max(dim=1)[0]  # [N]
    
    # 计算阈值：使用统计方法
    # 正常区域的 ratio 应该相对稳定，边缘区域的 ratio 会很大
    median_ratio = torch.median(max_ratio)
    dynamic_threshold = max(threshold, median_ratio.item() * 5)  # 至少是中位数的5倍
    
    edge_mask = max_ratio > dynamic_threshold
    
    return edge_mask


def svd_distortion_loss_with_jacobian_computation(
    mlp,
    emb,
    points: torch.Tensor,
    normals: torch.Tensor,
    sigma: torch.Tensor,
    epsilon: float = 0.01,
    target_sigma: float = 1.0,
    max_sigma: float = 10.0,
    conformal_weight: float = 1.0,
    stretch_weight: float = 0.1,
    edge_neighbors: int = 3,
    edge_threshold: float = 0.02,
    use_edge_mask: bool = True,
):
    """
    完整的 SVD distortion loss，包括 Jacobian 计算。
    
    这个函数结合了:
    1. 使用 MLP 从 3D 点映射到 UV 坐标
    2. 计算逆 Jacobian（从 UV 到 3D）
    3. 使用 SVD 分析形变
    
    与原始 distortion_loss 的区别:
    - 不使用随机切向量采样
    - 直接对 Jacobian 进行 SVD 分解
    - 在 seam 边界更加鲁棒
    
    Args:
        mlp: InvUVNet - UV 映射网络
        emb: 位置编码嵌入模块
        points: [N, 3] - 3D 点坐标
        normals: [N, 3] - 点法向量
        sigma: [N, 1] - 点的尺度参数
        epsilon: float - 有限差分步长（用于边缘检测）
        target_sigma: float - 目标奇异值
        max_sigma: float - 最大允许奇异值
        conformal_weight: float - conformal loss 权重
        stretch_weight: float - stretch loss 权重
        edge_neighbors: int - 边缘检测邻居数
        edge_threshold: float - 边缘检测阈值
        use_edge_mask: bool - 是否使用边缘掩码
    
    Returns:
        loss: scalar - distortion loss
    """
    device = points.device
    N = points.shape[0]
    
    # ========== 生成正交切向量 ==========
    # 创建与法向量正交的两个切向量，形成局部切平面
    t1, t2 = random_tangent_vectors(normals)  # 返回两个 [N, 3] 的 tensor
    
    # ========== 边缘检测（可选）==========
    if use_edge_mask:
        # 基于 UV 坐标的边缘检测
        with torch.no_grad():
            uv = mlp(points, emb)[:, :2]
            edge_mask = detect_uv_edge(uv, points, K=edge_neighbors, threshold=edge_threshold)
        valid_mask = ~edge_mask
    else:
        valid_mask = torch.ones(N, dtype=torch.bool, device=device)
    
    # 过滤有效点
    if valid_mask.sum() < 10:
        return torch.tensor(0.0, device=device, requires_grad=True)
    
    points_valid = points[valid_mask]
    t1_valid = t1[valid_mask]
    t2_valid = t2[valid_mask]
    
    # sigma 可能是标量或每个点的值
    if sigma.dim() == 0:
        # 标量 sigma，广播到所有有效点
        sigma_valid = sigma.expand(points_valid.shape[0])
    else:
        # 每个点的 sigma
        sigma_valid = sigma[valid_mask].squeeze(-1)
    
    N_valid = points_valid.shape[0]
    
    # ========== 计算 Jacobian（有限差分）==========
    # 在切平面上的两个方向采样
    delta = epsilon * sigma_valid.unsqueeze(-1)  # [N_valid, 1]，自适应步长
    
    # 沿 t1 方向的采样点
    points_t1_pos = points_valid + delta * t1_valid  # [N_valid, 3]
    points_t1_neg = points_valid - delta * t1_valid  # [N_valid, 3]
    
    # 沿 t2 方向的采样点
    points_t2_pos = points_valid + delta * t2_valid  # [N_valid, 3]
    points_t2_neg = points_valid - delta * t2_valid  # [N_valid, 3]
    
    # 合并所有采样点进行一次 forward pass
    all_points = torch.cat([points_t1_pos, points_t1_neg, points_t2_pos, points_t2_neg], dim=0)  # [4*N_valid, 3]
    # 注意：emb 是全局嵌入向量 [emb_dim]，在 mlp 内部会广播到所有点
    all_uv = mlp(all_points, emb)[:, :2]  # [4*N_valid, 2]
    
    # 分割结果
    uv_t1_pos = all_uv[:N_valid]
    uv_t1_neg = all_uv[N_valid:2*N_valid]
    uv_t2_pos = all_uv[2*N_valid:3*N_valid]
    uv_t2_neg = all_uv[3*N_valid:]
    
    # 计算 UV 空间的偏导数（中心差分）
    # ∂uv/∂t1 和 ∂uv/∂t2
    duv_dt1 = (uv_t1_pos - uv_t1_neg) / (2 * delta)  # [N_valid, 2]
    duv_dt2 = (uv_t2_pos - uv_t2_neg) / (2 * delta)  # [N_valid, 2]
    
    # 构造 Jacobian: ∂uv/∂(t1, t2) - 这是从切平面到 UV 的映射
    # J_uv: [N_valid, 2, 2]
    jacobian_uv = torch.stack([duv_dt1, duv_dt2], dim=-1)  # [N_valid, 2, 2]
    
    # 我们需要的是逆映射：从 UV 到切平面（即 3D）
    # 但计算逆矩阵可能不稳定，这里我们直接用 J_uv 的奇异值
    # 因为如果 J_uv 的奇异值是 σ，那么逆映射的奇异值是 1/σ
    
    # ========== SVD distortion loss ==========
    # 使用 J_uv 的奇异值
    singular_values = torch.linalg.svdvals(jacobian_uv)  # [N_valid, 2]
    
    sigma1 = singular_values[:, 0]  # 最大奇异值
    sigma2 = singular_values[:, 1]  # 最小奇异值
    
    # Truncation: 过滤掉奇异值异常的样本（可能在 seam 边界）
    # 使用软截断
    eps = 1e-8
    min_sigma_threshold = 1.0 / max_sigma
    
    sigma1_clipped = torch.clamp(sigma1, min=min_sigma_threshold, max=max_sigma)
    sigma2_clipped = torch.clamp(sigma2, min=min_sigma_threshold, max=max_sigma)
    
    # Conformal loss: log(σ₁/σ₂)²
    log_ratio = torch.log(sigma1_clipped + eps) - torch.log(sigma2_clipped + eps)
    conformal_loss = (log_ratio ** 2).mean()
    
    # Stretch loss: 控制整体缩放
    # 使用几何平均
    geometric_mean = torch.sqrt(sigma1_clipped * sigma2_clipped + eps)
    log_stretch = torch.log(geometric_mean + eps) - torch.log(torch.tensor(target_sigma, device=device) + eps)
    stretch_loss = (log_stretch ** 2).mean()
    
    # 总损失
    loss = conformal_weight * conformal_loss + stretch_weight * stretch_loss
    
    return loss

