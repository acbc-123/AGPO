import math
import os
import numpy as np
import torch.nn as nn
import torch
import MinkowskiEngine as ME
from scipy.spatial import cKDTree

def scipy_sparse_find(matrix):
    coo = matrix.tocoo()
    return coo.row.astype(np.int64, copy=False), coo.col.astype(np.int64, copy=False), coo.data.astype(np.float64, copy=False)

def _probability_rows(scores):
    """Return explicit probability rows without re-softmaxing probabilities."""
    if scores is None or scores.dim() != 2:
        return scores
    rows = scores.clamp_min(0.0)
    mass = rows.sum(dim=1, keepdim=True)
    normalized = rows / mass.clamp_min(1e-8)
    empty = (mass <= 1e-8).expand_as(normalized)
    if bool(empty.any()):
        uniform = torch.full_like(normalized, 1.0 / max(1, normalized.shape[1]))
        normalized = torch.where(empty, uniform, normalized)
    return normalized

PAPER_WCF_ENABLED = True
PAPER_WCF_BETA = float(os.environ.get("AGPO_WCF_BETA", "0.2"))
PAPER_WCF_KNN = int(os.environ.get("AGPO_WCF_KNN", "8"))
PAPER_WCF_SIM_EPS = float(os.environ.get("AGPO_WCF_SIM_EPS", "1e-6"))

PAPER_WCF_FLOW_DIR = os.environ.get("AGPO_WCF_FLOW_DIR", "curr_to_hist").strip().lower()
PAPER_WCF_FLOW_SIGN = os.environ.get("AGPO_WCF_FLOW_SIGN", "-1").strip().lower()

PAPER_WCF_R_SCALE = float(os.environ.get("AGPO_WCF_R_SCALE", "0.85"))
OBJECT_CLASSES = (1, 2, 3, 4, 5, 6, 7, 8)

class PesudoLabelGenerator_v1_8_ot_rev_o(nn.Module):
    def __init__(self, in_channels, out_channels, kp=1, dimension=3,memory_history = True):
        super(PesudoLabelGenerator_v1_8_ot_rev_o, self).__init__()
        self.dimension = dimension
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kp = kp
        self.memory_history = memory_history

        self.gamma0 = 1.0
        self.gamma1 = 1.0
        self.phi0 = 0.5
        self.phi1 = 0.3

        self.k_hsag = 16

        self.tau = float(os.environ.get("AGPO_HSAG_TAU", "0.95"))

        self.alpha = 0.2

        self.delta_rel = 0.05

        self.hsag_seed_anchor = float(os.environ.get("AGPO_HSAG_SEED_ANCHOR", "0.95"))

        self.hsag_seed_mode = os.environ.get("AGPO_HSAG_SEED_MODE", "soft").strip().lower()
        self.hsag_update_mode = os.environ.get("AGPO_HSAG_UPDATE_MODE", "eq7").strip().lower()
        self.hsag_clg_first = os.environ.get("AGPO_HSAG_CLG_FIRST", "1").strip().lower() in ("1", "true", "yes", "on")
        self.hsag_prototype_enabled = os.environ.get("AGPO_HSAG_PROTOTYPE_ENABLED", "1").strip().lower() in ("1", "true", "yes", "on")
        self.hsag_prototype_weight = float(os.environ.get("AGPO_HSAG_PROTOTYPE_WEIGHT", "0.20"))
        self.hsag_prototype_temperature = float(os.environ.get("AGPO_HSAG_PROTOTYPE_TEMPERATURE", "0.20"))
        if self.hsag_seed_mode not in ("hard", "soft"):
            raise ValueError("hsag_seed_mode must be hard or soft, got {}".format(self.hsag_seed_mode))
        if self.hsag_update_mode not in ("residual", "eq7", "fixed"):
            raise ValueError(
                "hsag_update_mode must be residual, eq7, or fixed, got {}".format(
                    self.hsag_update_mode
                )
            )
        self.hsag_source_threshold = float(os.environ.get("AGPO_HSAG_SOURCE_THRESHOLD", "0.20"))
        self.hsag_source_smooth = float(os.environ.get("AGPO_HSAG_SOURCE_SMOOTH", "2.0"))
        self.hsag_positive_residual = os.environ.get("AGPO_HSAG_POSITIVE_RESIDUAL", "1").strip().lower() in (
            "1", "true", "yes", "on"
        )
        self.hsag_beta_relax = float(os.environ.get("AGPO_HSAG_BETA_RELAX", "0.40"))
        self.hsag_beta_scale = float(os.environ.get("AGPO_HSAG_BETA_SCALE", "32.0"))

        self.hsag_iterations = 2

        self.sg_weight = 0.6
        self.cg_weight = 0.4

        self.gcn_q = nn.Linear(out_channels, out_channels, bias=False)
        self.gcn_x = nn.Linear(in_channels, in_channels, bias=False)

        self.freeze_gcn = os.environ.get("AGPO_FREEZE_GCN", "1").strip().lower() in (
            "1", "true", "yes", "on"
        )
        with torch.no_grad():
            q_dim = min(self.gcn_q.weight.shape[0], self.gcn_q.weight.shape[1])
            x_dim = min(self.gcn_x.weight.shape[0], self.gcn_x.weight.shape[1])
            self.gcn_q.weight.zero_()
            self.gcn_x.weight.zero_()
            self.gcn_q.weight[:q_dim, :q_dim].copy_(torch.eye(q_dim))
            self.gcn_x.weight[:x_dim, :x_dim].copy_(torch.eye(x_dim))
        if self.freeze_gcn:
            self.gcn_q.weight.requires_grad_(False)
            self.gcn_x.weight.requires_grad_(False)

        self.mllc_f_c = nn.Linear(out_channels * 2, out_channels, bias=True)
        self.mllc_f_s = nn.Linear(in_channels * 2, in_channels, bias=True)
        with torch.no_grad():
            self.mllc_f_c.weight.zero_()
            self.mllc_f_c.bias.zero_()
            self.mllc_f_c.weight[:, :out_channels].copy_(torch.eye(out_channels))
            self.mllc_f_s.weight.zero_()
            self.mllc_f_s.bias.zero_()
            self.mllc_f_s.weight[:, :in_channels].copy_(torch.eye(in_channels))

        self.train_loss_max_sv = 1024

    def alginment(self, coords, poses):
        with torch.no_grad():
            diff_one = torch.matmul(
                torch.inverse(poses[1]).cuda(),
                poses[0].cuda(),
            ).float()
            tmp = torch.ones([coords.shape[0], self.dimension + 1]).cuda()
            tmp[:, :3] = coords
            aligned_coords = torch.matmul(diff_one, tmp.T).T
        return aligned_coords[:, :3]
    def alginment_re(self, coords, poses):
        with torch.no_grad():
            diff_one = torch.matmul(
                torch.inverse(poses[0]).cuda(),
                poses[1].cuda(),
            )
            tmp = torch.ones([coords.shape[0], self.dimension + 1]).cuda()
            tmp[:, :3] = coords
            aligned_coords = torch.matmul(diff_one, tmp.T).T
        return aligned_coords[:, :3]

    def cosine_distance(self, x1, x2=None, eps=1e-8):
        x2 = x1 if x2 is None else x2
        w1 = x1.norm(p=2, dim=1, keepdim=True)
        w2 = w1 if x2 is x1 else x2.norm(p=2, dim=1, keepdim=True)
        return 1 - torch.mm(x1, x2.t()) / (w1 * w2.t()).clamp(min=eps)

    def pairwise_distances_l2(self, x, y):
        x_norm = (x ** 2).sum(1).view(-1, 1)
        y_t = torch.transpose(y, 0, 1)
        y_norm = (y ** 2).sum(1).view(1, -1)
        dist = x_norm + y_norm - 2.0 * torch.mm(x, y_t)
        return torch.clamp(dist, 0.0, np.inf)

    def sv_group(self, x, sv_info):
        with torch.no_grad():
            return (
                torch.zeros([sv_info[0][0].shape[0], x.shape[-1]])
                .cuda()
                .index_add_(0, sv_info[1][0].cuda(), x,)
            ) / sv_info[2][0].cuda().view(-1, 1)

    def sv_group_label(self, x, sv_info):
        with torch.no_grad():
            device = x.device if x.is_cuda else torch.device("cuda")
            x = x.to(device)
            idx = sv_info[1][0].to(device)
            return (
                torch.zeros(
                    [sv_info[0][0].shape[0], self.out_channels], device=device
                ).index_add_(
                    0,
                    idx,
                    torch.eye(self.out_channels, device=device)[x.flatten().long()],
                )
            ) / sv_info[2][0].to(device).view(-1, 1)

    def ot(self,p1,p2,f1,f2,):

        pass

    def _sym_norm_sparse_from_edges(self, edge_index, edge_weight, N):
        device = edge_weight.device
        dtype = edge_weight.dtype
        row = edge_index[0]
        col = edge_index[1]
        deg = torch.zeros(N, device=device, dtype=dtype)
        deg.scatter_add_(0, row, edge_weight)
        deg = deg.clamp(min=1e-8)
        nw = edge_weight * torch.rsqrt(deg[row]) * torch.rsqrt(deg[col])
        return torch.sparse_coo_tensor(
            edge_index.long(), nw, (N, N), device=device, dtype=dtype
        ).coalesce()

    def _coord_knn_topology(self, W, device):
        """Build coordinate kNN index once; reuse across HSAG iterations."""
        N = int(W.shape[0])
        if N == 0:
            return None
        coords_np = W.detach().cpu().numpy()
        k = min(self.k_hsag + 1, N)
        tree = cKDTree(coords_np)
        dists, idx = tree.query(coords_np, k=k)
        idx = np.clip(idx[:, 1:], 0, N - 1)
        dists = dists[:, 1:] ** 2
        return {
            "idx_t": torch.from_numpy(idx).long().to(device),
            "d_c": torch.from_numpy(dists).float().to(device),
            "N": N,
        }

    def _coord_knn_edges_from_topo(self, X, topo):
        """Refresh affinities on a cached coordinate topology."""
        device = X.device
        dtype = X.dtype
        idx_t = topo["idx_t"]
        d_c = topo["d_c"]
        N = topo["N"]
        if N == 0:
            return (
                torch.zeros((2, 0), device=device, dtype=torch.long),
                torch.zeros(0, device=device, dtype=dtype),
                0,
            )
        X_i = X.unsqueeze(1).expand(-1, idx_t.shape[1], -1)
        X_j = X[idx_t]
        d_f = (X_i - X_j).pow(2).sum(-1)

        a_ij = torch.exp(
            -self.gamma0 * d_c / (2.0 * (self.phi0 ** 2) + 1e-8)
            - self.gamma1 * d_f / (2.0 * (self.phi1 ** 2) + 1e-8)
        )
        xn = torch.nn.functional.normalize(X.float(), p=2, dim=1, eps=1e-8)
        cos = (xn.unsqueeze(1) * xn[idx_t]).sum(dim=-1).clamp(-1.0, 1.0)
        min_cos = float(os.environ.get("AGPO_HSAG_SG_MIN_COS", "-1.0"))
        min_aff = float(os.environ.get("AGPO_HSAG_SG_MIN_AFF", "0.0"))
        keep = (cos >= min_cos) & (a_ij >= min_aff)
        if not bool(keep.any()):
            keep = torch.zeros_like(a_ij, dtype=torch.bool)
            keep.scatter_(1, a_ij.argmax(dim=1, keepdim=True), True)

        row = torch.arange(N, device=device).unsqueeze(1).expand_as(idx_t)[keep]
        col = idx_t[keep]
        val = a_ij[keep]
        if row.numel() == 0:
            return (
                torch.zeros((2, 0), device=device, dtype=torch.long),
                torch.zeros(0, device=device, dtype=dtype),
                N,
            )
        ei = torch.stack(
            [torch.cat([row, col]), torch.cat([col, row])], dim=0
        )
        ev = torch.cat([val, val], dim=0)
        S = torch.sparse_coo_tensor(ei, ev, (N, N), device=device, dtype=dtype).coalesce()

        thr = 0.0 if min_aff <= 0.0 else max(min_aff * 0.5, 1e-6)
        mask = S.values() >= thr
        return S.indices()[:, mask], S.values()[mask], N

    def _knn_symmetric_edges(self, X, W):
        """
        Paper SG: coordinate kNN skeleton + dual-distance RBF (Eq.1-3).
        Optional cos/aff prune via AGPO_HSAG_SG_MIN_COS / MIN_AFF (off by default).
        """
        topo = self._coord_knn_topology(W, X.device)
        if topo is None:
            return (
                torch.zeros((2, 0), device=X.device, dtype=torch.long),
                torch.zeros(0, device=X.device, dtype=X.dtype),
                0,
            )
        return self._coord_knn_edges_from_topo(X, topo)

    def _feature_knn_edges(self, X):
        """MLLC semantic graph: k nearest neighbors in ReLU feature space.

        Edge weight is the cosine after ReLU. Neighbors are not chosen by coordinates.
        """
        device = X.device
        dtype = X.dtype
        N = int(X.shape[0])
        empty = (
            torch.zeros((2, 0), device=device, dtype=torch.long),
            torch.zeros(0, device=device, dtype=dtype),
            N,
        )
        if N <= 1:
            return empty
        xn = torch.nn.functional.normalize(torch.relu(X.float()), p=2, dim=1, eps=1e-8)
        k = min(int(self.k_hsag), N - 1)
        chunk = 1024
        rows, cols, vals = [], [], []
        for start in range(0, N, chunk):
            end = min(start + chunk, N)
            sim = xn[start:end] @ xn.t()
            local = torch.arange(end - start, device=device)
            sim[local, torch.arange(start, end, device=device)] = -1.0
            topv, topi = torch.topk(sim, k=k, dim=1, largest=True)
            keep = topv > 0
            if not bool(keep.any()):
                continue
            rows.append(torch.arange(start, end, device=device).unsqueeze(1).expand_as(topi)[keep])
            cols.append(topi[keep])
            vals.append(topv[keep])
        if not rows:
            return empty
        row = torch.cat(rows)
        col = torch.cat(cols)
        val = torch.cat(vals).to(dtype=dtype)
        ei = torch.stack([torch.cat([row, col]), torch.cat([col, row])], dim=0)
        ev = torch.cat([val, val], dim=0)
        S = torch.sparse_coo_tensor(ei, ev, (N, N), device=device, dtype=dtype).coalesce()
        mask = S.values() > 0
        if not bool(mask.any()):
            return empty
        return S.indices()[:, mask], S.values()[mask], N

    def _cg_raw_weights_on_edges(self, Q, edge_index):
        row, col = edge_index[0], edge_index[1]
        pred = Q.argmax(dim=1)
        mask = (pred[row] == pred[col]) & (row != col)
        aff = (Q[row] * Q[col]).sum(dim=1) * mask.to(Q.dtype)
        min_aff = float(os.environ.get("AGPO_HSAG_CG_MIN_AFF", "1e-4"))
        keep = aff > min_aff
        if not bool(keep.any()):

            return edge_index[:, :0], aff[:0]
        return edge_index[:, keep], aff[keep]

    def _mllc_mid_write_ok(self, R_c, pred_conf, pred_cls):
        """MLLC eta also has to pass before a corrected label is written to mid."""
        beta_mllc_i = self._mllc_flex_beta(R_c)[pred_cls]
        return (beta_mllc_i > 0) & (pred_conf >= beta_mllc_i)

    def pseudo_label_ce(self, logits, labels, conf):
        """CE on written pseudo labels, weighted by their corrected confidence."""
        labels = labels.view(-1).long()
        conf = conf.detach().view(-1).to(device=logits.device, dtype=logits.dtype)
        valid = (labels > 0) & (conf > 0)
        if not bool(valid.any()):
            return logits.sum() * 0.0
        per = torch.nn.functional.cross_entropy(
            logits[valid], labels[valid], reduction="none"
        )
        w = conf[valid].clamp(0.0, 1.0)
        return (per * w).sum() / w.sum().clamp_min(1e-8)

    def _mllc_flex_beta(self, R_c):
        """MLLC Eq.(16): eta_c = (delta_c / max_c delta) * sigma.

        A class with more confident predictions gets a higher threshold, so
        more of its nodes are treated as low-confidence and listen to neighbors.
        A rare class keeps a low threshold and stays with its own prediction.
        """
        denom = torch.clamp(R_c.max(), min=1.0)
        return (R_c / denom) * float(self.tau)

    def _mllc_class_aggregate(self, Q, X):
        """Neighbor sum on the full same-class graph, Eq.(13)(14)(18).

        Every pair with the same argmax is connected. The edge weight is the
        probability dot product, the self-loop weight is 1, and the matrix is
        symmetric-normalized. The sum is factored inside each class, so the
        N by N matrix is never built.
        """
        agg = torch.zeros_like(X)
        if Q is None or Q.shape[0] == 0:
            return agg
        qd = Q.detach()
        pred = qd.argmax(dim=1)
        for c in torch.unique(pred).tolist():
            idx = torch.nonzero(pred == int(c), as_tuple=False).view(-1)
            qc = qd.index_select(0, idx)
            xc = X.index_select(0, idx)
            sum_q = qc.sum(dim=0)
            degree = 1.0 + (qc @ sum_q) - (qc * qc).sum(dim=1)
            degree = degree.clamp(min=1e-8)
            inv_sqrt = degree.rsqrt()
            weighted_x = xc * inv_sqrt.unsqueeze(1)
            gathered = qc.transpose(0, 1) @ weighted_x
            others = qc @ gathered - (qc * qc).sum(dim=1, keepdim=True) * weighted_x
            agg[idx] = xc / degree.unsqueeze(1) + inv_sqrt.unsqueeze(1) * others
        return agg

    def _mllc_clg_loss(self, prob_steps):
        """MLLC Eq.(22)(23). Target is argmax of the sum over graph steps.

        Each step is trained toward that consensus label. The weight is the
        step's own confidence on the consensus label. Class 0 is ignored.
        """
        if not prob_steps:
            return None
        consensus = torch.stack(prob_steps, dim=0).sum(dim=0).argmax(dim=1)
        valid = consensus != 0
        loss = prob_steps[0].new_tensor(0.0)
        if not bool(valid.any()):
            return loss
        target = consensus[valid]
        for prob in prob_steps:
            picked = prob[valid, target]
            weight = picked.detach()
            loss = loss + (-(weight * torch.log(picked + 1e-8)).mean())
        return loss

    def _source_aware_beta(self, R_c):
        """Higher support lowers beta only for classes that actually have a source.

        The previous AGPO-style beta=(R_c/max R_c)*tau is inverted for rare classes:
        a class with almost no source gets a near-zero threshold and floods itself
        with low-confidence false positives. Classes without source are disabled.
        """
        support = R_c > 0
        supported_beta = self.tau * (
            1.0
            - self.hsag_beta_relax
            * (R_c / torch.clamp(R_c + self.hsag_beta_scale, min=1e-8))
        )
        return torch.where(support, supported_beta, torch.ones_like(R_c))

    def _seed_prototype_logits(self, X_prev, seed_mask, seed_prior):
        """Build per-class prototypes from reliable seed rows only.

        This is an AGPO-internal class-affinity prior. It does not use dense GT,
        TaccGT, pending votes, or any submission state.
        """
        if (
            (not self.hsag_prototype_enabled)
            or seed_mask is None
            or seed_prior is None
            or seed_mask.numel() == 0
            or not bool(seed_mask.any())
        ):
            return None

        x = torch.nn.functional.normalize(X_prev.detach().float(), dim=1)
        labels = seed_prior.detach().argmax(dim=1).long()
        C = int(seed_prior.shape[1])
        D = int(x.shape[1])
        protos = x.new_zeros((C, D))
        valid = x.new_zeros((C,), dtype=torch.bool)
        for c in range(1, C):
            mask = seed_mask & (labels == c)
            if bool(mask.any()):
                protos[c] = torch.nn.functional.normalize(x[mask].mean(dim=0), dim=0)
                valid[c] = True
        if not bool(valid.any()):
            return None

        logits = x @ protos.t()
        logits[:, ~valid] = -1.0e4
        logits[:, 0] = -1.0e4
        temperature = max(float(self.hsag_prototype_temperature), 1.0e-6)
        return torch.softmax(logits / temperature, dim=1)

    def _hsag_intra_frame(
        self,
        X_prev,
        W,
        Q_prev,
        Q_orig,
        pseudo_labels=None,
        seed_prior=None,
        seed_mask=None,
        edge_topo=None,
    ):
        """MLLC intra-frame step.

        Probabilities move on the SG (coord kNN + dual-distance RBF by default;
        feature kNN only when AGPO_HSAG_GRAPH=feature), then mix with Eq.(17) / eq7.
        The class graph is built from the updated probabilities and only aggregates
        same-class features. It does not change labels.
        """
        device = X_prev.device
        N = X_prev.shape[0]
        if N == 0:
            z = Q_prev.new_tensor(0.0)
            self.last_seed_prop_loss = z
            self.last_fc_seed_loss = z
            self.last_seed_support_cls = torch.zeros(0, dtype=torch.long, device=device)
            self.last_seed_listen = 0
            return X_prev, Q_prev, z, z, edge_topo

        C = Q_prev.shape[1]
        with torch.no_grad():
            max_Q0, pseudo0 = Q_orig.max(dim=1)
            R_c = []
            for c in range(C):
                R_c.append(((pseudo0 == c) & (max_Q0 > self.tau)).sum())
            R_c = torch.stack(R_c).float()
            beta_c = self._mllc_flex_beta(R_c)

            seed_count_c = torch.zeros(C, device=device, dtype=torch.float32)
            if seed_mask is not None and seed_prior is not None and seed_mask.any():
                seed_cls = seed_prior.detach().argmax(dim=1)
                seed_count_c = torch.bincount(
                    seed_cls[seed_mask].long(), minlength=C
                ).float()

            strong_source = (Q_orig > self.hsag_source_threshold).sum(dim=0).float()
            source_count = strong_source + seed_count_c
            gate_c = source_count / torch.clamp(
                source_count + self.hsag_source_smooth, min=1e-8
            )
            gate_c = torch.clamp(gate_c, 0.0, 1.0)

        q_proto = self._seed_prototype_logits(X_prev, seed_mask, seed_prior)

        graph_mode = os.environ.get("AGPO_HSAG_GRAPH", "coord").strip().lower()
        if graph_mode == "feature":
            edge_index, sg_w, N = self._feature_knn_edges(X_prev)
        else:

            if edge_topo is None:
                edge_topo = self._coord_knn_topology(W, device)
            if edge_topo is None:
                edge_index = torch.zeros((2, 0), device=device, dtype=torch.long)
                sg_w = torch.zeros(0, device=device, dtype=X_prev.dtype)
                N = 0
            else:
                edge_index, sg_w, N = self._coord_knn_edges_from_topo(X_prev, edge_topo)
        if sg_w.numel() == 0:
            eye_i = torch.arange(N, device=Q_prev.device, dtype=torch.long)
            edge_index = torch.stack([eye_i, eye_i], dim=0)
            sg_w = torch.ones(N, device=Q_prev.device, dtype=Q_prev.dtype)
        if not getattr(self, "_mllc_graph_logged", False):
            print(
                "[mllc] SLG={} k={} ; Q uses f_C ; CLG updates features only".format(
                    graph_mode, int(self.k_hsag)
                ),
                flush=True,
            )
            self._mllc_graph_logged = True

        B_sg = self._sym_norm_sparse_from_edges(edge_index, sg_w, N)
        Q_msg = Q_prev
        if seed_mask is not None and seed_prior is not None and bool(seed_mask.any()):
            Q_msg = Q_prev.clone()
            Q_msg[seed_mask] = seed_prior[seed_mask].to(dtype=Q_msg.dtype)
        agg_q = torch.sparse.mm(B_sg, Q_msg)
        raw_hat = self.mllc_f_c(torch.cat([Q_prev, agg_q], dim=1))
        Q_hat = _probability_rows(raw_hat)
        self.last_fc_seed_loss = raw_hat.sum() * 0.0
        self.last_fc_targets = 0
        self.last_fc_match = 0
        self.last_fc_truck_targets = 0
        self.last_fc_truck_match = 0

        fc_seed_on = (
            os.environ.get("AGPO_FC_TARGET", "").strip().lower() == "seed"
            and seed_mask is not None
            and seed_prior is not None
        )
        seed_prop_on = os.environ.get("AGPO_SEED_PROP", "0").strip().lower() in (
            "1", "true", "yes", "on"
        )
        supported = None
        target = None
        if (fc_seed_on or seed_prop_on) and seed_mask is not None and seed_prior is not None:
            seed_cls_i = seed_prior.detach().argmax(dim=1)
            supported, target = self._seed_neighbor_support(
                edge_index, N, seed_mask.detach(), seed_cls_i
            )
        if fc_seed_on and supported is not None:
            train_m = supported & (~seed_mask)
            if bool(train_m.any()):
                raw_loss = self.mllc_f_c(torch.cat([Q_prev.detach(), agg_q.detach()], dim=1))
                self.last_fc_seed_loss = torch.nn.functional.cross_entropy(
                    raw_loss[train_m], target[train_m]
                )
                pred_hat = raw_hat.argmax(dim=1)
                self.last_fc_targets = int(train_m.detach().sum())
                self.last_fc_match = int((pred_hat[train_m] == target[train_m]).detach().sum())
                truck_m = train_m & (target == 4)
                self.last_fc_truck_targets = int(truck_m.detach().sum())
                self.last_fc_truck_match = int((truck_m & (pred_hat == 4)).detach().sum())

        if self.hsag_update_mode == "eq7":

            max_q, pseudo_q = Q_orig.max(dim=1)
            beta_i = beta_c[pseudo_q]
            high_conf = max_q >= beta_i
            alpha_i = torch.where(high_conf, self.alpha, 1.0 - self.alpha)
            Q_new = (
                alpha_i.view(-1, 1) * Q_hat
                + (1.0 - alpha_i.view(-1, 1)) * Q_prev
            )
        elif self.hsag_update_mode == "fixed":
            Q_new = self.alpha * Q_hat + (1.0 - self.alpha) * Q_prev
        else:
            delta = Q_hat - Q_prev
            if self.hsag_positive_residual:
                delta = torch.clamp(delta, min=0.0)
            Q_new = Q_prev + gate_c.unsqueeze(0) * delta

        self.last_seed_prop_loss = Q_prev.sum() * 0.0
        self.last_seed_support_cls = torch.zeros(N, dtype=torch.long, device=device)
        self.last_seed_listen = 0
        self.last_seed_targets = 0
        self.last_seed_truck_targets = 0
        if seed_prop_on:
            zeros_q = torch.zeros_like(Q_prev)
            raw_nei = self.mllc_f_c(torch.cat([zeros_q, agg_q], dim=1))
            q_nei = torch.softmax(raw_nei, dim=1)
            if supported is None:
                supported = torch.zeros(N, dtype=torch.bool, device=device)
                target = torch.zeros(N, dtype=torch.long, device=device)
            train_m = supported & (
                ~seed_mask if seed_mask is not None else torch.ones(N, dtype=torch.bool, device=device)
            )
            if bool(train_m.any()):
                self.last_seed_prop_loss = torch.nn.functional.cross_entropy(
                    raw_nei[train_m], target[train_m]
                )
            conf_nei, pred_nei = q_nei.max(dim=1)
            listen = train_m & (pred_nei == target) & (conf_nei >= 0.5)
            if bool(listen.any()):
                Q_new = Q_new.clone()
                Q_new[listen] = q_nei[listen]
            support_cls = torch.zeros(N, dtype=torch.long, device=device)
            support_cls[supported] = target[supported]
            self.last_seed_support_cls = support_cls.detach()
            self.last_seed_listen = int(listen.detach().sum())
            self.last_seed_targets = int(train_m.detach().sum())
            self.last_seed_truck_targets = int((train_m & (target == 4)).detach().sum())

        if fc_seed_on and supported is not None:
            prob_hat = torch.softmax(raw_hat, dim=1)
            conf_hat, pred_hat = prob_hat.max(dim=1)
            adopt = supported & (~seed_mask) & (pred_hat == target) & (conf_hat >= 0.5)
            adopt_on = os.environ.get("AGPO_FC_ADOPT", "0").strip().lower() in (
                "1", "true", "yes", "on"
            )
            if adopt_on and bool(adopt.any()):
                Q_new = Q_new.clone()
                Q_new[adopt] = prob_hat[adopt].to(dtype=Q_new.dtype)
            if adopt_on:
                support_cls = torch.zeros(N, dtype=torch.long, device=device)
                support_cls[supported] = target[supported]
                self.last_seed_support_cls = support_cls.detach()

        if q_proto is not None:
            Q_new = (
                (1.0 - self.hsag_prototype_weight) * Q_new
                + self.hsag_prototype_weight * q_proto
            )

        if seed_mask is not None and seed_prior is not None and seed_mask.any():
            if self.hsag_seed_mode == "hard":
                Q_new[seed_mask] = seed_prior[seed_mask].to(Q_new.dtype)
            else:
                Q_new[seed_mask] = (
                    self.hsag_seed_anchor * seed_prior[seed_mask].to(Q_new.dtype)
                    + (1.0 - self.hsag_seed_anchor) * Q_new[seed_mask]
                )
        Q_new = _probability_rows(Q_new)

        agg_x = self._mllc_class_aggregate(Q_new, X_prev)
        X_new = torch.relu(self.mllc_f_s(torch.cat([X_prev, agg_x], dim=1)))
        X_new = torch.nn.functional.normalize(X_new, p=2, dim=1)

        if pseudo_labels is not None:
            yhat = pseudo_labels.view(-1).long()
            yhat = torch.clamp(yhat, 0, C - 1)
        else:
            yhat = Q_new.argmax(dim=1)

        l_cg = Q_new.new_tensor(0.0)

        _sg_part = os.environ.get("AGPO_SG_PARTICIPATION", "activated").strip().lower()
        _sg_beta_scale = float(os.environ.get("AGPO_SG_BETA_SCALE", "1.0"))
        with torch.no_grad():
            beta_y = beta_c[yhat.clamp(min=0, max=C - 1)] * max(
                0.0, min(1.0, _sg_beta_scale)
            )
        q_at_pseudo = Q_new[torch.arange(N, device=device), yhat]
        if _sg_part in ("activated", "all", "label"):
            sg_node_mask = yhat != 0
        else:
            sg_node_mask = (yhat != 0) & (q_at_pseudo >= beta_y)
        eligible = torch.nonzero(sg_node_mask).view(-1)
        if eligible.numel() < 2:
            l_sg = Q_new.new_tensor(0.0)
        else:

            pick = eligible
            X_loss = X_new[pick]
            y_loss = yhat[pick]
            sim = X_loss @ X_loss.t()
            eye = torch.eye(sim.shape[0], dtype=torch.bool, device=device)
            same = (y_loss.unsqueeze(1) == y_loss.unsqueeze(0)) & (~eye)
            diff = (y_loss.unsqueeze(1) != y_loss.unsqueeze(0)) & (~eye)
            l_same = ((sim[same] - 1.0) ** 2).mean() if same.any() else sim.new_tensor(0.0)
            l_diff = ((sim[diff]) ** 2).mean() if diff.any() else sim.new_tensor(0.0)
            l_sg = l_same + l_diff

        return X_new, Q_new, l_sg, l_cg, edge_topo

    def _hsag_iterative_optimization(
        self,
        X,
        W,
        Q_prev,
        Q_orig,
        pseudo_labels=None,
        seed_prior=None,
        seed_mask=None,
    ):
        """Iterative intra-frame SG/CG with optional sparse-seed anchoring."""
        X_current = X
        Q_current = Q_prev
        loss_sg_sum = Q_prev.new_tensor(0.0)
        loss_seed = Q_prev.new_tensor(0.0)
        loss_fc = Q_prev.new_tensor(0.0)
        prob_steps = []
        edge_topo = None
        for _ in range(self.hsag_iterations):
            X_current, Q_current, l_sg, _l_cg, edge_topo = self._hsag_intra_frame(
                X_current,
                W,
                Q_current,
                Q_orig,
                pseudo_labels=pseudo_labels,
                seed_prior=seed_prior,
                seed_mask=seed_mask,
                edge_topo=edge_topo,
            )
            loss_sg_sum = loss_sg_sum + l_sg
            loss_seed = loss_seed + self.last_seed_prop_loss
            loss_fc = loss_fc + self.last_fc_seed_loss
            prob_steps.append(Q_current)
        self.last_seed_prop_loss = loss_seed
        self.last_fc_seed_loss = loss_fc
        loss_cg_sum = self._mllc_clg_loss(prob_steps)
        if os.environ.get("AGPO_FC_TARGET", "").strip().lower() == "seed":
            loss_cg_sum = loss_fc
        return X_current, Q_current, loss_sg_sum, loss_cg_sum

    def compute_intra_frame_losses(self, X, W, sv_prob_logits, pseudo_labels=None):

        if X.shape[0] > self.train_loss_max_sv:
            with torch.no_grad():
                q0_tmp = torch.softmax(sv_prob_logits, dim=1)
                conf = q0_tmp.max(dim=1)[0]
                keep = torch.topk(conf, self.train_loss_max_sv, largest=True).indices
                keep = torch.sort(keep)[0]
            X = X[keep]
            W = W[keep]
            sv_prob_logits = sv_prob_logits[keep]
            if pseudo_labels is not None:
                pseudo_labels = pseudo_labels[keep]
        Q0 = torch.softmax(sv_prob_logits, dim=1)
        _, _, l_sg, l_cg = self._hsag_iterative_optimization(X, W, Q0, Q0, pseudo_labels=pseudo_labels)
        return l_sg, l_cg

    def compute_intra_frame_losses_activated(self, X, W, sv_prob_logits, pseudo_labels):
        device = X.device
        if pseudo_labels is None:
            return self.compute_intra_frame_losses(X, W, sv_prob_logits)

        pseudo_labels = pseudo_labels.view(-1).to(device).long()
        if pseudo_labels.numel() != X.shape[0]:

            N = min(pseudo_labels.numel(), X.shape[0])
            X = X[:N]
            W = W[:N]
            sv_prob_logits = sv_prob_logits[:N]
            pseudo_labels = pseudo_labels[:N]

        if X.shape[0] > self.train_loss_max_sv:
            with torch.no_grad():
                q0_tmp = torch.softmax(sv_prob_logits, dim=1)
                conf = q0_tmp.max(dim=1)[0]
                keep = torch.topk(conf, self.train_loss_max_sv, largest=True).indices
                keep = torch.sort(keep)[0]
            X = X[keep]
            W = W[keep]
            sv_prob_logits = sv_prob_logits[keep]
            pseudo_labels = pseudo_labels[keep]

        Q0 = torch.softmax(sv_prob_logits, dim=1)
        seed_mask = pseudo_labels != 0
        seed_prior = torch.nn.functional.one_hot(
            torch.clamp(pseudo_labels, min=0, max=Q0.shape[1] - 1),
            num_classes=Q0.shape[1],
        ).to(device=Q0.device, dtype=Q0.dtype)

        _X_new, _Q_new, l_sg, l_cg = self._hsag_iterative_optimization(
            X,
            W,
            Q0,
            Q0,
            pseudo_labels=pseudo_labels,
            seed_prior=seed_prior,
            seed_mask=seed_mask,
        )
        return l_sg, l_cg

    def _wcf_align_flow_to_n(flow, n_target, ref_coords):
        """Resize flow rows to n_target by nearest-neighbor on ref_coords if needed."""
        if flow is None:
            return None
        f = flow
        if f.dim() == 3:
            f = f.squeeze(0)
        elif f.dim() != 2:
            f = f.view(-1, 3)
        if int(f.shape[0]) == int(n_target):
            return f.to(device=ref_coords.device, dtype=ref_coords.dtype)
        tree = cKDTree(f.detach().float().cpu().numpy())
        _, ii = tree.query(ref_coords.detach().float().cpu().numpy(), k=1)
        ii = np.asarray(ii, dtype=np.int64).reshape(-1)
        return f[torch.as_tensor(ii, device=f.device, dtype=torch.long)].to(
            device=ref_coords.device, dtype=ref_coords.dtype
        )

    def _wcf_resolve_nn_index(
        self, curr_coords, hist_coords, flow=None, knn_k=8, flow_dir=None, flow_sign=None
    ):
        """Build [N,k] hist neighbor indices for each current SV.

        Audit rule: if ``flow`` is provided and mode is not forced to pose, the
        chosen geometry MUST be an SF warp (never silently fall back to pose).
        Pose is used only when flow is missing or ``flow_dir=pose``.

        SPFlowNet offline cache: ``predict_flow(curr, hist)`` → rows on *current*
        points. Empirically ``sign=-1`` matches this cache (curr - flow → hist).
        """
        N = int(curr_coords.shape[0])
        M = int(hist_coords.shape[0])
        knn_k = max(1, min(int(knn_k), M))
        flow_dir = (PAPER_WCF_FLOW_DIR if flow_dir is None else flow_dir).strip().lower()

        if flow_dir in ("auto", "mix"):
            flow_dir = "curr_to_hist"
        sign_raw = (
            PAPER_WCF_FLOW_SIGN if flow_sign is None else str(flow_sign)
        ).strip().lower()
        curr_np = curr_coords.detach().float().cpu().numpy()
        hist_np = hist_coords.detach().float().cpu().numpy()

        def _query(tree_pts, q_pts):
            tree = cKDTree(tree_pts)
            d, ix = tree.query(q_pts, k=knn_k)
            if knn_k == 1:
                d = np.asarray(d, dtype=np.float64).reshape(-1, 1)
                ix = np.asarray(ix, dtype=np.int64).reshape(-1, 1)
            else:
                d = np.asarray(d, dtype=np.float64)
                ix = np.asarray(ix, dtype=np.int64)
            ix = np.clip(ix, 0, M - 1)
            med = float(np.median(d[:, 0])) if d.size else 1e9
            return d, ix, med

        has_flow = flow is not None and int(flow.shape[0]) > 0
        force_pose = flow_dir in ("pose", "none", "off")

        if force_pose or (not has_flow):
            _d, ix, med = _query(hist_np, curr_np)
            return ix, {
                "mode": "pose",
                "sign": 0,
                "median_nn": round(float(med), 6),
                "flow_used": 0,
                "reason": "forced_pose" if force_pose else "no_flow",
            }

        f_curr = self._wcf_align_flow_to_n(flow, N, curr_coords)
        f_np = f_curr.detach().float().cpu().numpy()
        mode = (
            "hist_to_curr"
            if flow_dir in ("hist_to_curr", "forward", "paper", "hist")
            else "curr_to_hist"
        )

        def _eval_sign(sign):
            if mode == "curr_to_hist":
                q = curr_np + float(sign) * f_np
                return _query(hist_np, q)
            tree_c = cKDTree(curr_np)
            _, map_h = tree_c.query(hist_np, k=1)
            map_h = np.asarray(map_h, dtype=np.int64).reshape(-1)
            hat = hist_np + float(sign) * f_np[map_h]
            return _query(hat, curr_np)

        if sign_raw in ("auto", "a"):

            cands = []
            for s in (+1, -1):
                d, ix, med = _eval_sign(s)
                cands.append((s, med, ix))
            sign, med, ix = min(cands, key=lambda t: t[1])
        else:
            sign = -1 if sign_raw in ("-1", "neg", "minus", "flip") else +1
            _d, ix, med = _eval_sign(sign)

        return ix, {
            "mode": mode,
            "sign": int(sign),
            "median_nn": round(float(med), 6),
            "flow_used": 1,
            "reason": "sf",
        }

    def _paper_wcf_inter_frame(
        self,
        curr_coords,
        curr_feat,
        curr_Q,
        hist_coords,
        hist_feat,
        hist_Q,
        flow=None,
        beta=None,
        knn_k=None,
        sim_eps=None,
        flow_dir=None,
    ):
        """Paper inter-frame WCF: Eq.(13)-(16).

        Cosine similarities on ReLU-refined features (non-negative after ReLU+L2),
        direct normalization a_ij = rho / sum_j rho (not softmax). When the
        accumulated similarity is near zero, skip propagation and keep Q'.
        ``flow`` (optional) is adapted in sign/mode via ``_wcf_resolve_nn_index``.
        """
        stats = {
            "input": 0,
            "fused": 0,
            "skip_no_neighbor": 0,
            "skip_zero_sim": 0,
            "mean_sum_rho": 0.0,
            "flow_mode": "pose",
            "flow_sign": 0,
            "median_nn": None,
            "flow_used": 0,
            "flow_reason": None,
        }
        if (
            curr_coords is None
            or curr_feat is None
            or curr_Q is None
            or hist_coords is None
            or hist_feat is None
            or hist_Q is None
        ):
            return curr_Q, stats
        N = int(curr_Q.shape[0])
        M = int(hist_Q.shape[0])
        if N == 0 or M == 0:
            return curr_Q, stats
        stats["input"] = N
        device = curr_Q.device
        dtype = curr_Q.dtype
        beta = float(self.alpha if beta is None else beta)
        beta = max(0.0, min(1.0, beta))
        knn_k = int(PAPER_WCF_KNN if knn_k is None else knn_k)
        knn_k = max(1, min(knn_k, M))
        sim_eps = float(PAPER_WCF_SIM_EPS if sim_eps is None else sim_eps)
        r_scale = max(0.05, min(1.0, float(PAPER_WCF_R_SCALE)))

        with torch.no_grad():
            max_q, pred = curr_Q.max(dim=1)
            R_c_counts = []
            for c in range(curr_Q.shape[1]):
                R_c_counts.append(((pred == c) & (max_q > self.tau)).sum())
            R_c_counts = torch.stack(R_c_counts).float()
            beta_c = self._source_aware_beta(R_c_counts)
            R_hat = beta_c[pred] * r_scale

        cf = torch.nn.functional.normalize(curr_feat.float(), p=2, dim=1, eps=1e-8)

        hf = torch.nn.functional.normalize(
            torch.relu(hist_feat.float()), p=2, dim=1, eps=1e-8
        )
        nn_idx, geo = self._wcf_resolve_nn_index(
            curr_coords=curr_coords,
            hist_coords=hist_coords,
            flow=flow,
            knn_k=knn_k,
            flow_dir=flow_dir,
        )
        stats["flow_mode"] = geo.get("mode")
        stats["flow_sign"] = geo.get("sign")
        stats["median_nn"] = geo.get("median_nn")
        stats["flow_used"] = int(geo.get("flow_used") or 0)
        stats["flow_reason"] = geo.get("reason")
        nn_t = torch.from_numpy(nn_idx.astype(np.int64)).long().to(device)

        hist_max = hist_Q.max(dim=1).values
        out = curr_Q.clone()
        sum_rho_acc = 0.0
        sum_rho_n = 0

        chunk = 2048
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            idx = nn_t[s:e]
            B = e - s
            neigh_Q = hist_Q[idx.reshape(-1)].view(B, knn_k, -1)
            neigh_max = hist_max[idx.reshape(-1)].view(B, knn_k)

            reliable = neigh_max >= R_hat[s:e].unsqueeze(1)

            rho = (cf[s:e].unsqueeze(1) * hf[idx]).sum(dim=-1).clamp(min=0.0)
            rho = torch.where(reliable, rho, torch.zeros_like(rho))
            sum_rho = rho.sum(dim=1)
            skip = sum_rho <= sim_eps
            stats["skip_zero_sim"] += int(skip.sum().item())
            stats["skip_no_neighbor"] += int((~reliable.any(dim=1)).sum().item())

            a = rho / sum_rho.clamp_min(sim_eps).unsqueeze(1)
            a = torch.where(skip.unsqueeze(1), torch.zeros_like(a), a)
            agg = (a.unsqueeze(-1) * neigh_Q).sum(dim=1)
            high = max_q[s:e] >= R_hat[s:e]

            fused = torch.where(
                high.unsqueeze(1),
                (1.0 - beta) * curr_Q[s:e] + beta * agg,
                beta * curr_Q[s:e] + (1.0 - beta) * agg,
            )
            fused = torch.where(skip.unsqueeze(1), curr_Q[s:e], fused)
            out[s:e] = fused
            ok = ~skip
            if ok.any():
                sum_rho_acc += float(sum_rho[ok].sum().item())
                sum_rho_n += int(ok.sum().item())
        stats["fused"] = N - int(stats["skip_zero_sim"])
        stats["mean_sum_rho"] = (
            round(sum_rho_acc / max(sum_rho_n, 1), 6) if sum_rho_n else 0.0
        )
        return _probability_rows(out.to(dtype=dtype)), stats

    def forward(
        self,
        sur_sv_feature,
        sur_sv_coords,
        sur_sv_gt,
        sv_prob,
        mean_features,
        ori_coords,
        posses,
        sv_gt_idx,
        pred_flows,
        lg=None,
        val=False,
        tmp_flag=True,
        rev=1,
        dynamic_mask=None,
        hist_prob=None,
    ):

        if sur_sv_feature is None or sur_sv_coords is None or sur_sv_gt is None:
            sv_prob_curr = torch.softmax(sv_prob, dim=1)
            max_Q_orig, pseudo_label_orig = sv_prob_curr.max(dim=1)
            trust_svm = torch.nonzero(max_Q_orig >= 0.85).view(-1)
            if trust_svm.numel() == 0:
                trust_svm = torch.nonzero(max_Q_orig >= 0.7).view(-1)
            sur_sv_feature = mean_features
            sur_sv_coords = ori_coords
            sur_sv_gt = torch.eye(self.out_channels, device=ori_coords.device)[pseudo_label_orig]
            sv_prob_updated = sv_prob_curr
            sm_index = torch.arange(sv_prob_curr.shape[0], device=ori_coords.device)
            if not val:
                return trust_svm, sur_sv_feature, sur_sv_coords, sur_sv_gt, sv_prob_updated, sm_index
            else:
                return trust_svm, sur_sv_feature, sur_sv_coords, sur_sv_gt, None, sv_prob_updated, sm_index

        if not rev:

            ori_coords = self.alginment_re(ori_coords, posses)
            al_sur_sv_coords = sur_sv_coords
        else:

            ori_coords = ori_coords
            al_sur_sv_coords = self.alginment(sur_sv_coords, posses)

        Q_orig = torch.softmax(sv_prob, dim=1)
        seed_prior = None
        seed_mask = None
        if (
            sv_gt_idx is not None
            and sv_gt_idx.dim() == 2
            and sv_gt_idx.shape[0] == Q_orig.shape[0]
            and sv_gt_idx.shape[1] == Q_orig.shape[1]
        ):
            seed_raw = sv_gt_idx.to(device=Q_orig.device, dtype=Q_orig.dtype)
            seed_mass = seed_raw.sum(dim=1)
            seed_cls = seed_raw.argmax(dim=1).long()
            seed_mask = (seed_cls != 0) & (seed_mass > 0)

            seed_prior = torch.nn.functional.one_hot(
                seed_cls.clamp(min=0, max=Q_orig.shape[1] - 1),
                num_classes=Q_orig.shape[1],
            ).to(dtype=Q_orig.dtype)
            if seed_mask.any():
                Q_orig = Q_orig.clone()
                Q_orig[seed_mask] = (
                    self.hsag_seed_anchor * seed_prior[seed_mask]
                    + (1.0 - self.hsag_seed_anchor) * Q_orig[seed_mask]
                )
                Q_orig = _probability_rows(Q_orig)
        X_hsag, Q_hsag, loss_sg_sum, loss_cg_sum = self._hsag_iterative_optimization(
            X=mean_features,
            W=ori_coords,
            Q_prev=Q_orig,
            Q_orig=Q_orig,
            seed_prior=seed_prior,
            seed_mask=seed_mask,
        )
        sv_prob_updated = Q_hsag
        mean_features_refined = X_hsag
        cf_override_idx = None
        cf_override_label = None
        self.last_wcf_stats = {}
        _did_paper_wcf = False

        if PAPER_WCF_ENABLED:
            try:
                _lg_wcf = int(lg) if lg is not None else int(sur_sv_gt.shape[0])
                _lg_wcf = max(
                    0,
                    min(
                        _lg_wcf,
                        int(sur_sv_gt.shape[0]),
                        int(al_sur_sv_coords.shape[0]),
                        int(sur_sv_feature.shape[0]),
                    ),
                )
                if _lg_wcf > 0:
                    _flow_wcf = None
                    if pred_flows is not None and len(pred_flows) > 0:
                        _flow_wcf = pred_flows[-1]
                    if (
                        hist_prob is not None
                        and hist_prob.dim() == 2
                        and hist_prob.shape[0] >= _lg_wcf
                        and hist_prob.shape[1] == sv_prob_updated.shape[1]
                    ):
                        _hist_Q = _probability_rows(
                            hist_prob[:_lg_wcf].to(
                                device=sv_prob_updated.device,
                                dtype=sv_prob_updated.dtype,
                            )
                        )
                    else:
                        _hist_lab = torch.clamp(
                            sur_sv_gt[:_lg_wcf].long().view(-1),
                            0,
                            self.out_channels - 1,
                        )
                        _hist_Q = torch.nn.functional.one_hot(
                            _hist_lab, num_classes=self.out_channels
                        ).to(
                            device=sv_prob_updated.device,
                            dtype=sv_prob_updated.dtype,
                        )

                    sv_prob_updated, self.last_wcf_stats = self._paper_wcf_inter_frame(
                        curr_coords=ori_coords,
                        curr_feat=mean_features_refined,
                        curr_Q=Q_hsag,
                        hist_coords=al_sur_sv_coords[:_lg_wcf],
                        hist_feat=sur_sv_feature[:_lg_wcf].to(
                            device=mean_features_refined.device,
                            dtype=mean_features_refined.dtype,
                        ),
                        hist_Q=_hist_Q,
                        flow=_flow_wcf,
                        beta=PAPER_WCF_BETA,
                        knn_k=PAPER_WCF_KNN,
                    )
                    _did_paper_wcf = True
                    sm_index = torch.arange(
                        sv_prob_updated.shape[0], device=ori_coords.device
                    )
                    if os.environ.get("AGPO_WCF_DEBUG", "0").strip() in (
                        "1",
                        "true",
                        "yes",
                        "on",
                    ):
                        print(
                            "[paper-wcf] {}".format(self.last_wcf_stats),
                            flush=True,
                        )
            except Exception as _wcf_exc:
                print("[paper-wcf] fallback to legacy:", _wcf_exc, flush=True)
                _did_paper_wcf = False

        max_Q_hsag, pseudo_label_hsag = Q_hsag.max(dim=1)
        max_Q_orig, pseudo_label_orig = Q_orig.max(dim=1)

        if _did_paper_wcf:

            sv_prob_updated = _probability_rows(sv_prob_updated)
        else:

            max_Q_sf, pseudo_label_sf = sv_prob_updated.max(dim=1)
            w_hsag = torch.clamp(max_Q_hsag, 0.0, 1.0)
            w_orig = torch.clamp(max_Q_orig, 0.0, 1.0)
            w_sf = torch.clamp(max_Q_sf, 0.0, 1.0)
            w_sum = w_hsag + w_orig + w_sf + 1e-8
            w_hsag = w_hsag / w_sum
            w_orig = w_orig / w_sum
            w_sf = w_sf / w_sum
            sv_prob_updated = (
                w_hsag.unsqueeze(1) * Q_hsag
                + w_orig.unsqueeze(1) * Q_orig
                + w_sf.unsqueeze(1) * sv_prob_updated
            )
            sv_prob_updated = _probability_rows(sv_prob_updated)
            high_conf_mask = (
                (max_Q_hsag >= 0.9)
                & (max_Q_orig >= 0.8)
                & (pseudo_label_hsag == pseudo_label_orig)
            )
            if high_conf_mask.sum() > 0:
                sv_prob_updated[high_conf_mask] = (
                    0.8 * Q_hsag[high_conf_mask]
                    + 0.2 * sv_prob_updated[high_conf_mask]
                )
                sv_prob_updated = _probability_rows(sv_prob_updated)

        max_Q_final, pseudo_label_final = sv_prob_updated.max(dim=1)
        N, C = sv_prob_updated.shape
        device = sv_prob_updated.device

        with torch.no_grad():
            R_c = []
            for c in range(C):
                mask_c = (pseudo_label_orig == c) & (max_Q_orig > self.tau)
                R_c.append(mask_c.sum())
            R_c = torch.stack(R_c).float()
            beta_c = self._source_aware_beta(R_c)

            if self.crb_enabled and ori_coords is not None and ori_coords.numel() > 0:
                radial = torch.norm(ori_coords[:, :2].float(), dim=1)
                bins = torch.tensor(self.crb_range_bins, device=radial.device, dtype=radial.dtype)
                range_bin = torch.bucketize(radial, bins, right=False)
                range_bin = torch.clamp(range_bin, max=max(0, len(self.crb_range_bins) - 1))
                crb_beta = beta_c.clone()
                n_pairs = 0
                for c in range(C):
                    c_pred = (pseudo_label_final == c) & (max_Q_final > 0)
                    if not c_pred.any():
                        continue
                    for r in range(max(0, len(self.crb_range_bins) - 1)):
                        pair = c_pred & (range_bin == r)
                        n_pair = int(pair.sum().item())
                        if n_pair < self.crb_min_count:
                            continue
                        q = torch.quantile(max_Q_final[pair], self.crb_percentile)
                        crb_beta[c] = torch.clamp(torch.minimum(crb_beta[c], q), min=self.crb_min_conf)
                        n_pairs += 1
                beta_c = crb_beta
                if not self._crb_logged:
                    print("[CRB] enabled p={} min_count={} min_conf={} bins={} valid_pairs={}".format(
                        self.crb_percentile, self.crb_min_count, self.crb_min_conf,
                        self.crb_range_bins, n_pairs
                    ))
                    self._crb_logged = True

            beta_i = beta_c[pseudo_label_final]

        if sv_gt_idx is not None and sv_gt_idx.dim() == 2 and sv_gt_idx.shape[0] == N:
            seed_conf, seed_cls = sv_gt_idx.max(dim=1)
            seeded_mask = (seed_cls != 0) & (seed_conf > 0)
        else:
            seed_cls = torch.zeros(N, dtype=torch.long, device=device)
            seeded_mask = torch.zeros(N, dtype=torch.bool, device=device)

        q_seed = sv_prob_updated[torch.arange(N, device=device), seed_cls]
        r_i = max_Q_final - q_seed

        pred_conf = sv_prob_updated[torch.arange(N, device=device), pseudo_label_final]

        mllc_write_ok = self._mllc_mid_write_ok(R_c, pred_conf, pseudo_label_final)
        seed_prop_ok = self._seed_propagated_write(pred_conf, pseudo_label_final)
        activate_unseed = (~seeded_mask) & (
            ((pred_conf >= beta_i) & mllc_write_ok) | seed_prop_ok
        )
        activate_seed_consistent = seeded_mask & (pseudo_label_final == seed_cls)
        activate_seed_switch = (
            seeded_mask
            & (pseudo_label_final != seed_cls)
            & (pred_conf >= beta_i)
            & (r_i >= self.delta_rel)
            & mllc_write_ok
        )
        activate_mask = activate_unseed | activate_seed_consistent | activate_seed_switch

        keep_seed_mask = seeded_mask & (~activate_seed_switch) & (pseudo_label_final != seed_cls)
        if keep_seed_mask.any():
            sv_prob_updated[keep_seed_mask] = torch.eye(
                self.out_channels, device=device
            )[seed_cls[keep_seed_mask]]
            max_Q_final, pseudo_label_final = sv_prob_updated.max(dim=1)
            activate_mask = activate_mask | keep_seed_mask

        trust_svm = torch.nonzero(activate_mask).view(-1)
        self.last_mid_label = pseudo_label_final.detach()
        self.last_mid_conf = pred_conf.detach()
        self.last_mid_write = activate_mask.detach()

        sur_sv_feature = mean_features_refined
        sur_sv_coords = ori_coords
        sur_sv_gt = torch.eye(self.out_channels, device=ori_coords.device)[pseudo_label_final]

        del Q_hsag, Q_orig, max_Q_hsag, max_Q_orig, pseudo_label_hsag, pseudo_label_orig, X_hsag
        del max_Q_final, pseudo_label_final
        torch.cuda.empty_cache() if ori_coords.device.type == 'cuda' else None
        aux_losses = {"loss_sg": loss_sg_sum, "loss_cg": loss_cg_sum}
        if not val:
            return trust_svm, sur_sv_feature, sur_sv_coords, sur_sv_gt, aux_losses, sv_prob_updated, sm_index
        else:
            return trust_svm, sur_sv_feature, sur_sv_coords, sur_sv_gt, aux_losses, sv_prob_updated, sm_index
