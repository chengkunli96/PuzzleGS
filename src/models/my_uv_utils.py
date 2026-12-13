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


    jacobian_norm = torch.norm(jacobian, dim=(1, 2))  # [N]


    median_norm = jacobian_norm.median().detach()
    max_allowed = median_norm * max_norm_ratio


    # scale = min(max_allowed / norm, 1.0)

    scale = torch.clamp(max_allowed / (jacobian_norm + 1e-8), max=1.0)  # [N]


    jacobian = jacobian * scale.unsqueeze(-1).unsqueeze(-1)


    edge_mask = extract_edge_points(
        points, y, K=edge_neighbors, threshold=edge_threshold
    )  # (num_points, )

    return jacobian, edge_mask


def distortion_loss(mlp, emb, points, normals, sigma: nn.Parameter, epsilon=0.01, reg=1e-4, edge_neighbors=3, edge_threshold=0.02, use_edge_mask=True, max_norm_ratio=5.0):
    """Penalize distortion of tangent directions outside detected seams."""
    loss = 0

    tangent1, tangent2 = random_tangent_vectors(normals)  # (num_points, 3), num_points is B
    jacobian, edge_mask = compute_jacobian(mlp, emb, points, edge_neighbors=edge_neighbors, edge_threshold=edge_threshold, max_norm_ratio=max_norm_ratio)  # (num_points, 3, 2), edge_mask: (num_points,)


    if use_edge_mask:
        valid_mask = ~edge_mask  # (num_points,) Boolean mask, True for non-edge points


        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=points.device, requires_grad=True)
    else:

        valid_mask = torch.ones(points.shape[0], dtype=torch.bool, device=points.device)
    
    Dti_pxs = torch.bmm(
        jacobian.transpose(1, 2), epsilon * tangent1.unsqueeze(-1)
    ).squeeze(-1)  # (num_points, 3, 2)
    Dti_qxs = torch.bmm(
        jacobian.transpose(1, 2), epsilon * tangent2.unsqueeze(-1)
    ).squeeze(-1)  # (num_points, 3, 2)


    Dti_pxs_valid = Dti_pxs[valid_mask]  # (num_valid, 2)
    Dti_qxs_valid = Dti_qxs[valid_mask]  # (num_valid, 2)
    
    cosine_similarity = torch.sum(Dti_pxs_valid * Dti_qxs_valid, dim=1) / (
        torch.norm(Dti_pxs_valid, dim=1) * torch.norm(Dti_qxs_valid, dim=1) + 1e-8
    )
    conformal_loss = (cosine_similarity**2).mean()


    # Pad with zeros to make the cross product work
    Dti_pxs_padded = torch.cat(
        (Dti_pxs_valid, torch.zeros(Dti_pxs_valid.shape[0], 1, device=Dti_pxs.device)), 1
    )  # (num_valid, 3)
    Dti_qxs_padded = torch.cat(
        (Dti_qxs_valid, torch.zeros(Dti_qxs_valid.shape[0], 1, device=Dti_qxs.device)), 1
    )  # (num_valid, 3)
    
    area = torch.norm(torch.linalg.cross(Dti_pxs_padded, Dti_qxs_padded), dim=1)
    stretch_loss = ((area - sigma) ** 2).mean()


    jacobian_valid = jacobian[valid_mask]  # (num_valid, 3, 2)
    
    JtJ = torch.bmm(
        jacobian_valid.transpose(1, 2), 
        jacobian_valid
    )  # (num_valid, 2, 2)
    
    identity = torch.eye(2, device=JtJ.device).unsqueeze(0)
    JtJ = JtJ + reg * identity


    frob_norm = torch.norm(JtJ, p='fro', dim=(1, 2))
    term1 = frob_norm.mean()


    JtJ_inv = torch.linalg.inv(JtJ)
    frob_norm_inv = torch.norm(JtJ_inv, p='fro', dim=(1, 2))
    term2 = frob_norm_inv.mean()
    isoloss = term1 + term2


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


def detect_uv_edge(uv: torch.Tensor, points: torch.Tensor, K: int = 3, threshold: float = 0.02):
    """Flag candidate seams using distances between neighboring UV samples."""
    N = points.shape[0]
    device = points.device
    
    if N < K + 1:
        return torch.zeros(N, dtype=torch.bool, device=device)


    knn_idx = get_knn_idx(points, points, K + 1)[:, 1:]


    uv_neighbors = index_points(uv, knn_idx)  # [N, K, 2]


    uv_expanded = uv.unsqueeze(1)  # [N, 1, 2]
    uv_diff = torch.norm(uv_neighbors - uv_expanded, dim=-1)  # [N, K]


    points_neighbors = index_points(points, knn_idx)  # [N, K, 3]
    points_expanded = points.unsqueeze(1)  # [N, 1, 3]
    dist_3d = torch.norm(points_neighbors - points_expanded, dim=-1)  # [N, K]


    ratio = uv_diff / (dist_3d + 1e-8)  # [N, K]


    max_ratio = ratio.max(dim=1)[0]  # [N]


    median_ratio = torch.median(max_ratio)
    dynamic_threshold = max(threshold, median_ratio.item() * 5)
    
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
    """Estimate tangent-plane UV derivatives by central differences and regularize their singular values."""
    device = points.device
    N = points.shape[0]


    t1, t2 = random_tangent_vectors(normals)


    if use_edge_mask:

        with torch.no_grad():
            uv = mlp(points, emb)[:, :2]
            edge_mask = detect_uv_edge(uv, points, K=edge_neighbors, threshold=edge_threshold)
        valid_mask = ~edge_mask
    else:
        valid_mask = torch.ones(N, dtype=torch.bool, device=device)


    if valid_mask.sum() < 10:
        return torch.tensor(0.0, device=device, requires_grad=True)
    
    points_valid = points[valid_mask]
    t1_valid = t1[valid_mask]
    t2_valid = t2[valid_mask]


    if sigma.dim() == 0:

        sigma_valid = sigma.expand(points_valid.shape[0])
    else:

        sigma_valid = sigma[valid_mask].squeeze(-1)
    
    N_valid = points_valid.shape[0]


    delta = epsilon * sigma_valid.unsqueeze(-1)


    points_t1_pos = points_valid + delta * t1_valid  # [N_valid, 3]
    points_t1_neg = points_valid - delta * t1_valid  # [N_valid, 3]


    points_t2_pos = points_valid + delta * t2_valid  # [N_valid, 3]
    points_t2_neg = points_valid - delta * t2_valid  # [N_valid, 3]


    all_points = torch.cat([points_t1_pos, points_t1_neg, points_t2_pos, points_t2_neg], dim=0)  # [4*N_valid, 3]

    all_uv = mlp(all_points, emb)[:, :2]  # [4*N_valid, 2]


    uv_t1_pos = all_uv[:N_valid]
    uv_t1_neg = all_uv[N_valid:2*N_valid]
    uv_t2_pos = all_uv[2*N_valid:3*N_valid]
    uv_t2_neg = all_uv[3*N_valid:]


    duv_dt1 = (uv_t1_pos - uv_t1_neg) / (2 * delta)  # [N_valid, 2]
    duv_dt2 = (uv_t2_pos - uv_t2_neg) / (2 * delta)  # [N_valid, 2]


    # J_uv: [N_valid, 2, 2]
    jacobian_uv = torch.stack([duv_dt1, duv_dt2], dim=-1)  # [N_valid, 2, 2]


    # ========== SVD distortion loss ==========

    singular_values = torch.linalg.svdvals(jacobian_uv)  # [N_valid, 2]
    
    sigma1 = singular_values[:, 0]
    sigma2 = singular_values[:, 1]


    eps = 1e-8
    min_sigma_threshold = 1.0 / max_sigma
    
    sigma1_clipped = torch.clamp(sigma1, min=min_sigma_threshold, max=max_sigma)
    sigma2_clipped = torch.clamp(sigma2, min=min_sigma_threshold, max=max_sigma)
    
    # Conformal loss: log(σ₁/σ₂)²
    log_ratio = torch.log(sigma1_clipped + eps) - torch.log(sigma2_clipped + eps)
    conformal_loss = (log_ratio ** 2).mean()


    geometric_mean = torch.sqrt(sigma1_clipped * sigma2_clipped + eps)
    log_stretch = torch.log(geometric_mean + eps) - torch.log(torch.tensor(target_sigma, device=device) + eps)
    stretch_loss = (log_stretch ** 2).mean()


    loss = conformal_weight * conformal_loss + stretch_weight * stretch_loss
    
    return loss
