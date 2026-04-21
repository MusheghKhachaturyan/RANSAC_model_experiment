import torch


def normalize_points(pts: torch.Tensor):
    center = pts.mean(dim=0, keepdim=True)
    pts_centered = pts - center
    dist = torch.sqrt((pts_centered ** 2).sum(dim=1) + 1e-8)
    scale = torch.sqrt(torch.tensor(2.0, dtype=pts.dtype, device=pts.device)) / (dist.mean() + 1e-8)

    T = torch.tensor(
        [
            [scale, 0.0, -scale * center[0, 0]],
            [0.0, scale, -scale * center[0, 1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=pts.dtype,
        device=pts.device,
    )

    ones = torch.ones((pts.shape[0], 1), dtype=pts.dtype, device=pts.device)
    pts_h = torch.cat([pts, ones], dim=1)
    pts_n_h = pts_h @ T.T
    pts_n = pts_n_h[:, :2] / (pts_n_h[:, 2:3] + 1e-8)
    return pts_n, T


def build_dlt_matrix(pts1: torch.Tensor, pts2: torch.Tensor, weights: torch.Tensor):
    x = pts1[:, 0]
    y = pts1[:, 1]
    X = pts2[:, 0]
    Y = pts2[:, 1]

    z = torch.zeros_like(x)
    o = torch.ones_like(x)
    s = torch.sqrt(weights + 1e-8)

    row1 = torch.stack([x, y, o, z, z, z, -X * x, -X * y, -X], dim=1)
    row2 = torch.stack([z, z, z, x, y, o, -Y * x, -Y * y, -Y], dim=1)

    row1 = row1 * s.unsqueeze(1)
    row2 = row2 * s.unsqueeze(1)

    A = torch.cat([row1, row2], dim=0)
    return A


def weighted_homography_dlt(pts1: torch.Tensor, pts2: torch.Tensor, weights: torch.Tensor):
    pts1_n, T1 = normalize_points(pts1)
    pts2_n, T2 = normalize_points(pts2)

    A = build_dlt_matrix(pts1_n, pts2_n, weights)
    _, _, Vh = torch.linalg.svd(A, full_matrices=False)
    h = Vh[-1]
    Hn = h.view(3, 3)

    H = torch.linalg.inv(T2) @ Hn @ T1
    H = H / (H[2, 2] + 1e-8)
    return H


def apply_homography(H: torch.Tensor, pts: torch.Tensor):
    ones = torch.ones((pts.shape[0], 1), dtype=pts.dtype, device=pts.device)
    pts_h = torch.cat([pts, ones], dim=1)
    proj_h = pts_h @ H.T
    proj = proj_h[:, :2] / (proj_h[:, 2:3] + 1e-8)
    return proj


def symmetric_reprojection_error(H: torch.Tensor, pts1: torch.Tensor, pts2: torch.Tensor):
    proj12 = apply_homography(H, pts1)
    H_inv = torch.linalg.inv(H)
    proj21 = apply_homography(H_inv, pts2)

    err12 = torch.norm(proj12 - pts2, dim=1)
    err21 = torch.norm(proj21 - pts1, dim=1)
    return 0.5 * (err12 + err21)


def soft_inlier_weights(errors: torch.Tensor, tau: float = 3.0, mode: str = "cauchy"):
    if mode == "exp":
        w = torch.exp(-errors / (tau + 1e-8))
    elif mode == "gaussian":
        w = torch.exp(-(errors ** 2) / (2 * tau * tau + 1e-8))
    else:
        w = 1.0 / (1.0 + (errors / (tau + 1e-8)) ** 2)

    w = torch.clamp(w, min=1e-8)
    w = w / (w.sum() + 1e-8)
    return w


def hard_inlier_mask_from_errors(
    errors: torch.Tensor,
    max_error: float = 3.0,
):
    return errors <= max_error


def topk_mask_from_weights(
    weights: torch.Tensor,
    keep_ratio: float = 0.5,
    min_keep: int = 20,
):
    n = weights.shape[0]
    k = max(min_keep, int(round(n * keep_ratio)))
    k = min(k, n)
    idx = torch.topk(weights, k=k, largest=True).indices
    mask = torch.zeros(n, dtype=torch.bool, device=weights.device)
    mask[idx] = True
    return mask


def refine_homography_with_mask(
    pts1: torch.Tensor,
    pts2: torch.Tensor,
    mask: torch.Tensor,
):
    if int(mask.sum().item()) < 4:
        return None
    pts1_f = pts1[mask]
    pts2_f = pts2[mask]
    w = torch.ones(pts1_f.shape[0], dtype=pts1.dtype, device=pts1.device)
    w = w / (w.sum() + 1e-8)
    return weighted_homography_dlt(pts1_f, pts2_f, w)


def soft_ransac_homography(
    pts1: torch.Tensor,
    pts2: torch.Tensor,
    init_weights: torch.Tensor | None = None,
    num_iters: int = 5,
    tau: float = 3.0,
    mode: str = "cauchy",
    final_max_error: float = 3.0,
    final_keep_ratio: float = 0.5,
    final_min_keep: int = 20,
):
    if pts1.ndim != 2 or pts2.ndim != 2 or pts1.shape[1] != 2 or pts2.shape[1] != 2:
        raise ValueError("pts1 and pts2 must have shape [N, 2]")

    if pts1.shape[0] != pts2.shape[0]:
        raise ValueError("pts1 and pts2 must have the same number of points")

    n = pts1.shape[0]
    if n < 4:
        raise ValueError("Need at least 4 point correspondences")

    if init_weights is None:
        weights = torch.ones(n, dtype=pts1.dtype, device=pts1.device)
    else:
        weights = init_weights.to(dtype=pts1.dtype, device=pts1.device).clone()

    weights = torch.clamp(weights, min=1e-8)
    weights = weights / (weights.sum() + 1e-8)

    H = None
    errors = None

    for _ in range(num_iters):
        H = weighted_homography_dlt(pts1, pts2, weights)
        errors = symmetric_reprojection_error(H, pts1, pts2)
        weights = soft_inlier_weights(errors, tau=tau, mode=mode)

    hard_mask = hard_inlier_mask_from_errors(errors, max_error=final_max_error)
    topk_mask = topk_mask_from_weights(
        weights,
        keep_ratio=final_keep_ratio,
        min_keep=final_min_keep,
    )

    final_mask = hard_mask & topk_mask

    if int(final_mask.sum().item()) < 4:
        final_mask = topk_mask
    if int(final_mask.sum().item()) < 4:
        final_mask = hard_mask
    if int(final_mask.sum().item()) < 4:
        final_mask = torch.ones(n, dtype=torch.bool, device=pts1.device)

    H_refined = refine_homography_with_mask(pts1, pts2, final_mask)
    if H_refined is not None:
        H = H_refined
        errors = symmetric_reprojection_error(H, pts1, pts2)
        weights = soft_inlier_weights(errors, tau=tau, mode=mode)

    return H, weights, errors, final_mask


__all__ = [
    "apply_homography",
    "symmetric_reprojection_error",
    "soft_inlier_weights",
    "soft_ransac_homography",
    "weighted_homography_dlt",
]
