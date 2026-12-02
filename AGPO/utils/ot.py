import numpy as np
import torch

def pairwise_distance(src, dst, normalized=True,chunk_size=1):
    """Calculates squared Euclidean distance between each two points.
    Args:
        src (torch tensor): source data, [b, n, c]
        dst (torch tensor): target data, [b, m, c]
        normalized (bool): distance computation can be more efficient
    Returns:
        dist (torch tensor): per-point square distance, [b, n, m]
    """

    if len(src.shape) == 2:
        src = src.unsqueeze(0)
        dst = dst.unsqueeze(0)

    B, N, C = src.shape
    _, M, _ = dst.shape

    # Initialize distance tensor
    dist = src.new_zeros(B, N, M)

    # Process in chunks to reduce memory usage
    for i in range(0, N, chunk_size):
        for j in range(0, M, chunk_size):
            src_chunk = src[:, i:i + chunk_size, :]  # Take a chunk of src
            dst_chunk = dst[:, j:j + chunk_size, :]  # Take a chunk of dst

            # Compute pairwise distances for the chunks
            chunk_dist = -torch.matmul(src_chunk, dst_chunk.permute(0, 2, 1))

            # If inputs are not normalized, compute the norms
            if not normalized:
                chunk_dist *= 2
                chunk_dist += torch.sum(src_chunk ** 2, dim=-1)[:, :, None]
                chunk_dist += torch.sum(dst_chunk ** 2, dim=-1)[:, None, :]
            else:
                chunk_dist += 1.0

            # Update the distance tensor with computed chunk distances
            dist[:, i:i + chunk_size, j:j + chunk_size] = chunk_dist
            del src_chunk, dst_chunk, chunk_dist
            torch.cuda.empty_cache()
    # Distances can get negative due to numerical precision

    return torch.clamp(dist, min=0.0)

def log_sinkhorn_iterations(Z, log_mu, log_nu, iters: int, chunk_size=1):
    """ Perform Sinkhorn Normalization in Log-space for stability"""
    Z = Z.half()
    log_mu = log_mu.half()
    log_nu = log_nu.half()

    u, v = torch.zeros_like(log_mu, dtype=torch.float16), torch.zeros_like(log_nu, dtype=torch.float16)

    for _ in range(iters):
        # Compute u in chunks
        for i in range(0, Z.size(1), chunk_size):
            Z_chunk = Z[:, i:i + chunk_size, :]
            u[:, i:i + chunk_size] = log_mu[:, i:i + chunk_size] - torch.logsumexp(Z_chunk + v.unsqueeze(1), dim=2)

            del Z_chunk

        # Compute v in chunks
        for j in range(0, Z.size(2), chunk_size):
            Z_chunk = Z[:, :, j:j + chunk_size]
            v[:, j:j + chunk_size] = log_nu[:, j:j + chunk_size] - torch.logsumexp(Z_chunk + u.unsqueeze(2), dim=1)

        # Final calculation with memory-efficient broadcasting
    return Z + u.unsqueeze(2) + v.unsqueeze(1)

def log_optimal_transport(scores, alpha, iters):
    scores, alpha = scores.half(), alpha.half()
    b, m, n = scores.shape
    one = scores.new_tensor(1, dtype=torch.float16)
    ms, ns = (m * one).to(scores), (n * one).to(scores)

    bins0 = alpha.expand(b, m, 1)
    bins1 = alpha.expand(b, 1, n)
    alpha = alpha.expand(b, 1, 1)

    couplings = torch.cat([torch.cat([scores, bins0], -1),
                           torch.cat([bins1, alpha], -1)], 1)

    norm = -(ms + ns).log()
    log_mu = torch.cat([norm.expand(m), ns.log()[None] + norm])
    log_nu = torch.cat([norm.expand(n), ms.log()[None] + norm])
    log_mu, log_nu = log_mu[None].expand(b, -1), log_nu[None].expand(b, -1)

    Z = log_sinkhorn_iterations(couplings, log_mu, log_nu, iters)
    Z = Z - norm  # multiply probabilities by M+N
    return Z.float()
