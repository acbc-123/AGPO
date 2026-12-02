import numpy as np

from AGPO.core.ME_unet_squantial import MinkUNetDecoder_fe as MinkUNetDecoder, MinkUNetEncoder
from torch import nn
import torch
from MinkowskiEngine.modules.resnet_block import BasicBlock
import MinkowskiEngine as ME
import random, time
from AGPO.utils import ot
from AGPO.utils.gconv  import SetConv
from AGPO.utils import ot
from AGPO.utils.graph import Graph
from AGPO.lib.pointops.functions import pointops
from AGPO.utils.modules import learn_SLIC_calc_mutual

from AGPO.utils.pointconv_util import UpsampleFlow, FlowEmbedding, PointWarping, index_points_gather, PointWarping_feat

class GRU(nn.Module):
    def __init__(self,hidden_dim, input_dim):
        super(GRU, self).__init__()
        in_ch = hidden_dim + input_dim
        self.convz = SetConv(in_ch, hidden_dim)
        self.convr = SetConv(in_ch, hidden_dim)
        self.convq = SetConv(in_ch, hidden_dim)

    def forward(self, h, x, c, graph):
        hx = torch.cat([h, x], dim=2)
        z = torch.sigmoid(self.convz(hx, graph))
        r = torch.sigmoid(self.convr(hx, graph))
        q = torch.tanh(self.convq(torch.cat([r * h, x], dim=2), graph))
        h = (1 - z) * h + z * q
        return h

class Model(nn.Module):
    PLANES = (32, 64, 128, 256, 256, 128, 96, 96)
    BLOCK = BasicBlock
    LAYERS = (1, 1, 1, 1, 1, 1, 1, 1)
    SCALE = 16

    def __init__(self, in_channels, out_channels,D = 3):
        nn.Module.__init__(self)
        self.main_encoder = MinkUNetEncoder(
            in_channels=in_channels,
            out_channels=out_channels,
            D=3,
            BLOCK=self.BLOCK,
            PLANES=self.PLANES,
            LAYERS=self.LAYERS,
        )
        self.decoder = MinkUNetDecoder(
            in_channels=in_channels,
            out_channels=out_channels,
            D=3,
            BLOCK=self.BLOCK,
            PLANES=self.PLANES,
            LAYERS=self.LAYERS,
        )

    def forward(
            self, x
    ):

        res_m = list(self.main_encoder(x))
        out, res_f = self.decoder(res_m)
        return out, res_f, res_m

class LightweightFlowBranch(nn.Module):
    def __init__(self, encoder_feat_dim=128, intermediate_dim=64, flow_feat_dim=16):
        super(LightweightFlowBranch, self).__init__()

        self.feat_projection = nn.Sequential(
            nn.Linear(encoder_feat_dim, intermediate_dim),
            nn.ReLU()
        ) if encoder_feat_dim != intermediate_dim else nn.Identity()
        self.flow_feat_conv = nn.Sequential(
            nn.Linear(intermediate_dim, 32),
            nn.ReLU(),
            nn.Linear(32, flow_feat_dim),
            nn.ReLU()
        )

    def forward(self, encoder_features):
        if encoder_features.dim() == 2:
            encoder_features = encoder_features.unsqueeze(0)

        intermediate_feat = self.feat_projection(encoder_features)

        return self.flow_feat_conv(intermediate_feat)

class SPFlowNet(torch.nn.Module):
    def __init__(self, use_shared_encoder=True, encoder_feat_dim=64):

        super(SPFlowNet, self).__init__()
        n = 4
        self.k_decay_fact = 1.0
        self.nc2p = 2
        self.numc = 4
        self.down_scale = 8
        self.weight_const = 0.15
        self.distance_margin = 12
        self.num_iters = 1

        self.use_xyz = True
        self.use_softmax = True
        self.use_norm = True

        self.use_shared_encoder = use_shared_encoder

        self.flow_conv1 = SetConv(4 * n, 4 * n)
        self.flow_conv2 = SetConv(4 * n, 4 * n)
        self.fc = torch.nn.Linear(4 * n, 3)

        self.delta_flow_conv_x = SetConv(4 * n, 4 * n)
        self.flow_conv_x = SetConv(4 * n, 4 * n)
        self.flow_encoder = torch.nn.Linear(3, 4 * n)

        self.h_conv1 = SetConv(4 * n, 4 * n)
        self.h_conv2 = SetConv(4 * n, 4 * n)

        self.learn_SLIC_calc_1 = learn_SLIC_calc_mutual(
            xyz_in=2 * 3, xyz_out=n, fea_in=2 * 4 * n, fea_out=n,
            flow_in=3, flow_out=n, bn=True, use_xyz=self.use_xyz,
            use_softmax=self.use_softmax, use_norm=self.use_norm, last=True
        )

        self.upsample = UpsampleFlow()
        bin_score = torch.nn.Parameter(torch.tensor(1.))
        self.register_parameter('bin_score', bin_score)

        self.gru = GRU(hidden_dim=4 * n, input_dim=4 * n)
        self.local_corr_layer = FlowEmbedding(nsample=6, in_channel=4 * n, mlp=[4 * n, 4 * n, 4 * n])

        self.warping = PointWarping()
        self.obtain_feat = PointWarping_feat()
        self.var_encoding = nn.Sequential(nn.Linear(3, n), nn.Linear(n, 1), nn.Sigmoid())

        self.semantic_feat_adapter = None

        if use_shared_encoder:

            self.flow_branch = LightweightFlowBranch(
                encoder_feat_dim=encoder_feat_dim,
                intermediate_dim=64,
                flow_feat_dim=4 * n
            )
        else:

            self.feat_conv1 = SetConv(3, n)
            self.feat_conv2 = SetConv(n, 4 * n)
            self.feat_conv3 = SetConv(4 * n, 4 * n)

    def _l1norm(self, inp, dim):
        return inp / (1e-6 + inp.sum(dim=dim, keepdim=True))

    def get_features(self, pcloud, nb_neighbors, graph):
        if graph == None:

            if pcloud.dim() == 2:
                pcloud = pcloud.unsqueeze(0)
            graph = Graph.construct_graph(pcloud, nb_neighbors)
        x = self.feat_conv1(pcloud, graph)
        x = self.feat_conv2(x, graph)
        x = self.feat_conv3(x, graph)

        del pcloud
        torch.cuda.empty_cache()
        return x, graph

    def get_flow(self, pc0, pc1, feats_0, feats_1):

        if pc0.dim() == 2:
            pc0 = pc0.unsqueeze(0)
        if pc1.dim() == 2:
            pc1 = pc1.unsqueeze(0)
        if feats_0.dim() == 2:
            feats_0 = feats_0.unsqueeze(0)
        if feats_1.dim() == 2:
            feats_1 = feats_1.unsqueeze(0)

        sim_matrix = torch.einsum("nlc,nsc->nls", feats_0, feats_1)
        assign_matrix = torch.softmax(sim_matrix, dim=-1)
        del sim_matrix
        torch.cuda.empty_cache()

        if pc0.shape[1] > 5000 or pc1.shape[1] > 5000:

            chunk_size = min(1000, max(500, min(pc0.shape[1], pc1.shape[1]) // 10))
            dists = ot.pairwise_distance(pc0, pc1, normalized=False, chunk_size=chunk_size)
            support = (dists < self.distance_margin).float()
            del dists
            torch.cuda.empty_cache()
        else:
            support = (
                ot.pairwise_distance(pc0, pc1, normalized=False, chunk_size=500)
                < self.distance_margin
            ).float()

        conf_matrix = assign_matrix * support
        row_sum = conf_matrix.sum(-1, keepdim=True)
        pred_correspondence = (conf_matrix @ pc1) / (row_sum + 1e-8)
        sa_feats_0 = (conf_matrix @ feats_1) / (row_sum + 1e-8)
        ot_flow0 = pred_correspondence - pc0

        conf_matrix = conf_matrix.permute(0, 2, 1)
        row_sum2 = conf_matrix.sum(-1, keepdim=True)
        pred_correspondence2 = (conf_matrix @ pc0) / (row_sum2 + 1e-8)
        sa_feats_1 = (conf_matrix @ feats_0) / (row_sum2 + 1e-8)

        del feats_0, feats_1
        torch.cuda.empty_cache()
        ot_flow_back = pred_correspondence2 - pc1

        if ot_flow0.dim() == 2:
            ot_flow0 = ot_flow0.unsqueeze(0)
        if ot_flow_back.dim() == 2:
            ot_flow_back = ot_flow_back.unsqueeze(0)

        return sa_feats_0, ot_flow0, sa_feats_1, ot_flow_back

    def supervoxel_aggregation(self, supervoxel_coords, supervoxel_features, supervoxel_flows, num_supervoxels):

        if supervoxel_coords.shape[1] <= num_supervoxels:
            return supervoxel_coords, supervoxel_features, supervoxel_flows

        from sklearn.cluster import KMeans

        cluster_features = torch.cat([supervoxel_coords, supervoxel_features], dim=-1)
        cluster_features_np = cluster_features.squeeze(0).detach().cpu().numpy()

        kmeans = KMeans(n_clusters=num_supervoxels, random_state=42, n_init=3, max_iter=100)
        cluster_labels = kmeans.fit_predict(cluster_features_np)

        aggregated_coords = []
        aggregated_features = []
        aggregated_flows = []

        for i in range(num_supervoxels):
            mask = cluster_labels == i
            if np.any(mask):

                avg_coords = supervoxel_coords[0, mask].mean(dim=0, keepdim=True)

                avg_features = supervoxel_features[0, mask].mean(dim=0, keepdim=True)

                avg_flows = supervoxel_flows[0, mask].mean(dim=0, keepdim=True)

                aggregated_coords.append(avg_coords)
                aggregated_features.append(avg_features)
                aggregated_flows.append(avg_flows)

        aggregated_coords = torch.cat(aggregated_coords, dim=0).unsqueeze(0)
        aggregated_features = torch.cat(aggregated_features, dim=0).unsqueeze(0)
        aggregated_flows = torch.cat(aggregated_flows, dim=0).unsqueeze(0)

        return aggregated_coords, aggregated_features, aggregated_flows

        del cluster_features, cluster_features_np, kmeans, cluster_labels, aggregated_coords, aggregated_features, aggregated_flows
        torch.cuda.empty_cache()
    def get_x(self, feats1_loc_new, corr_feats, flow, graph, confidence):

        corr_feat_dim = corr_feats.shape[-1]
        if corr_feat_dim != 16:
            if not hasattr(self, 'corr_feat_adapter') or self.corr_feat_adapter is None:
                self.corr_feat_adapter = nn.Linear(corr_feat_dim, 16).to(corr_feats.device)
            corr_feats = self.corr_feat_adapter(corr_feats)

        corr_feats = self.delta_flow_conv_x(corr_feats * confidence, graph)
        flow_feats = self.flow_encoder(flow)
        flow_feats = self.flow_conv_x(flow_feats * confidence, graph)
        x = corr_feats + flow_feats
        return x
    def flow_regressor(self, h, graph):
        flow_feats = self.flow_conv1(h, graph)
        flow_feats = self.flow_conv2(flow_feats, graph)
        x = self.fc(flow_feats)
        return x

    def calc_h0(self, flow, feats1_loc, pc, graph):

        feat_dim = feats1_loc.shape[-1]
        if feat_dim != 16:

            if self.semantic_feat_adapter is None:
                self.semantic_feat_adapter = nn.Linear(feat_dim, 16).to(feats1_loc.device)
            feats1_loc = self.semantic_feat_adapter(feats1_loc)

        h = self.h_conv1(feats1_loc, graph)
        h = self.h_conv2(h, graph)
        h = torch.tanh(h)
        return h

    def feature_coordinate_space(self, pc0, pc1, ot_flow0, ot_flow1, feat0, feat1, new_feat0, new_feat1):

        if ot_flow0.dim() == 2:
            ot_flow0 = ot_flow0.unsqueeze(0)
        if ot_flow1.dim() == 2:
            ot_flow1 = ot_flow1.unsqueeze(0)

        xyz_out0 = torch.cat((pc0, pc0 + ot_flow0), dim=-1)
        xyz_out1 = torch.cat((pc1, pc1 + ot_flow1), dim=-1)

        feat_out0 = torch.cat((feat0, new_feat0), dim=-1)
        feat_out1 = torch.cat((feat1, new_feat1), dim=-1)

        return xyz_out0, xyz_out1, feat_out0, feat_out1

    def GRU_based_refinement(self, sp2p_flow, C, pc0, pc1, feat0, feat1, graph, pc0_ori, h, iter):

        feat_dim = feat0.shape[-1]
        if feat_dim != 16:
            if not hasattr(self, 'feat_adapter') or self.feat_adapter is None:
                self.feat_adapter = nn.Linear(feat_dim, 16).to(feat0.device)
            feat0 = self.feat_adapter(feat0)
            feat1 = self.feat_adapter(feat1)

        pc_warp = pc0 + sp2p_flow
        corr_feats = self.local_corr_layer(pc_warp, pc1, feat0, feat1)
        x = self.get_x(feat0, corr_feats, sp2p_flow, graph, C)

        h = self.gru(h=h, x=x, c=C, graph=graph)

        delta_flow = self.flow_regressor(h, graph)
        delta_flow = delta_flow / (self.k_decay_fact * iter + 1)
        sp2p_flow = sp2p_flow + delta_flow

        flow0_up = self.upsample(
            pc0_ori.permute(0, 2, 1).contiguous(),
            pc0.permute(0, 2, 1).contiguous(),
            sp2p_flow.permute(0, 2, 1).contiguous()
        ).permute(0,2,1)
        return sp2p_flow, flow0_up, h

    def confidence_encoding(self, prototypes_src_flow, prototypes_tgt_flow, c2p_idx_abs0, c2p_idx_abs1, a0, a1, pc0,
                            pc1):
        bs, num_c, _ = prototypes_src_flow.size()
        c2p_flow0 = pointops.grouping(prototypes_src_flow.view(bs, num_c, 3).transpose(1, 2).contiguous(), c2p_idx_abs0)

        sp2p_flow0 = torch.sum(c2p_flow0 * a0.unsqueeze(1), dim=-1, keepdim=False).transpose(1,2).contiguous()

        bs, num_c, _ = prototypes_tgt_flow.size()
        c2p_flow1 = pointops.grouping(prototypes_tgt_flow.view(bs, num_c, 3).transpose(1, 2).contiguous(), c2p_idx_abs1)

        sp2p_flow1 = torch.sum(c2p_flow1 * a1.unsqueeze(1), dim=-1, keepdim=False).transpose(1,2).contiguous()
        torch.cuda.empty_cache()

        pc0_contig = pc0.contiguous()
        pc1_contig = pc1.contiguous()
        new_ot_flow1 = self.warping(pc0_contig, pc1_contig, sp2p_flow0)
        new_ot_flow0 = self.warping(pc1_contig, pc0_contig, sp2p_flow1)

        C0 = self.var_encoding(sp2p_flow0 - new_ot_flow0)
        C1 = self.var_encoding(sp2p_flow1 - new_ot_flow1)
        return sp2p_flow0, sp2p_flow1, C0, C1
    def obtain_clustering(self, pc0, pc1, feat0, feat1, ot_flow, ot_flow_back, flows0, flows1, pc0_ori, pc1_ori, graph0,
                          graph1, \
                          fused_xyz_0, fused_xyz_1, fused_feats_0, fused_feats_1, num_c):

        if pc0.dim() == 2:
            pc0 = pc0.unsqueeze(0)
        if pc1.dim() == 2:
            pc1 = pc1.unsqueeze(0)
        if feat0.dim() == 2:
            feat0 = feat0.unsqueeze(0)
        if feat1.dim() == 2:
            feat1 = feat1.unsqueeze(0)
        if ot_flow.dim() == 2:
            ot_flow = ot_flow.unsqueeze(0)
        if ot_flow_back.dim() == 2:
            ot_flow_back = ot_flow_back.unsqueeze(0)

        supervoxel_coords_0 = pc0
        supervoxel_features_0 = feat0
        supervoxel_flows_0 = ot_flow
        supervoxel_coords_1 = pc1
        supervoxel_features_1 = feat1
        supervoxel_flows_1 = ot_flow_back

        supervoxel_coords_0 = pc0
        supervoxel_features_0 = feat0
        supervoxel_flows_0 = ot_flow

        supervoxel_coords_1 = pc1
        supervoxel_features_1 = feat1
        supervoxel_flows_1 = ot_flow_back

        prototypes_src_xyz, prototypes_src_feat, prototypes_src_flow = self.supervoxel_aggregation(
            supervoxel_coords_0, supervoxel_features_0, supervoxel_flows_0, num_c)
        prototypes_tgt_xyz, prototypes_tgt_feat, prototypes_tgt_flow = self.supervoxel_aggregation(
            supervoxel_coords_1, supervoxel_features_1, supervoxel_flows_1, num_c)

        prototypes_src_xyz = prototypes_src_xyz.contiguous()
        prototypes_tgt_xyz = prototypes_tgt_xyz.contiguous()
        pc0 = pc0.contiguous()
        pc1 = pc1.contiguous()

        c2p_idx0, c2p_idx_abs0 = pointops.knnquerycluster(self.nc2p, prototypes_src_xyz, \
                                                         torch.arange(prototypes_src_xyz.shape[1], device=prototypes_src_xyz.device).unsqueeze(0).repeat(prototypes_src_xyz.shape[0], 1).int(), pc0)
        c2p_idx1, c2p_idx_abs1 = pointops.knnquerycluster(self.nc2p, prototypes_tgt_xyz, \
                                                         torch.arange(prototypes_tgt_xyz.shape[1], device=prototypes_tgt_xyz.device).unsqueeze(0).repeat(prototypes_tgt_xyz.shape[0], 1).int(), pc1)
        h0 = self.calc_h0(ot_flow, feat0, pc0, graph0)
        h1 = self.calc_h0(ot_flow_back, feat1, pc1, graph1)

        for iter in range(self.num_iters):

            a0, f0, z0, prototypes_src_feat, prototypes_src_xyz, prototypes_src_flow, sp_numc0 = self.learn_SLIC_calc_1(
                prototypes_src_feat, prototypes_src_xyz, prototypes_src_flow, \
                feat0, pc0, ot_flow, c2p_idx_abs0, c2p_idx0, torch.arange(prototypes_src_xyz.shape[1], device=prototypes_src_xyz.device).unsqueeze(0).repeat(prototypes_src_xyz.shape[0], 1),
                fused_xyz_0, fused_feats_0, fused_xyz_0, fused_feats_0)

            a1, f1, z1, prototypes_tgt_feat, prototypes_tgt_xyz, prototypes_tgt_flow, sp_numc1 = self.learn_SLIC_calc_1(
                prototypes_tgt_feat, prototypes_tgt_xyz, prototypes_tgt_flow, \
                feat1, pc1, ot_flow_back, c2p_idx_abs1, c2p_idx1, torch.arange(prototypes_tgt_xyz.shape[1], device=prototypes_tgt_xyz.device).unsqueeze(0).repeat(prototypes_tgt_xyz.shape[0], 1),
                fused_xyz_1, fused_feats_1, fused_xyz_1, fused_feats_1)

            sp2p_flow0, sp2p_flow1, C0, C1 = self.confidence_encoding(prototypes_src_flow, prototypes_tgt_flow,c2p_idx_abs0, c2p_idx_abs1, a0, a1, pc0, pc1)

            torch.cuda.empty_cache()

            pc0_contig = pc0.contiguous()
            pc1_contig = pc1.contiguous()
            pc0_ori_contig = pc0_ori.contiguous()
            pc1_ori_contig = pc1_ori.contiguous()

            ot_flow, flow0_up, h0 = self.GRU_based_refinement(sp2p_flow0, C0, pc0_contig, pc1_contig, feat0, feat1, graph0, pc0_ori_contig,h0, iter)

            flows0.append(flow0_up)
            ot_flow_back, flow1_up, h1 = self.GRU_based_refinement(sp2p_flow1, C1, pc1_contig, pc0_contig, feat1, feat0, graph1, pc1_ori_contig, h1, iter)

            flows1.append(flow1_up)

            prototypes_sa_feats_0 = self.obtain_feat(prototypes_src_xyz, pc1, feat1, prototypes_src_flow)
            prototypes_sa_feats_1 = self.obtain_feat(prototypes_tgt_xyz, pc0, feat0, prototypes_tgt_flow)

            prototypes_src_fused_xyz, prototypes_tgt_fused_xyz, prototypes_src_fused_feat, prototypes_tgt_fused_feat = \
                self.feature_coordinate_space(prototypes_src_xyz, prototypes_tgt_xyz, prototypes_src_flow,
                                              prototypes_tgt_flow, \
                                              prototypes_src_feat, prototypes_tgt_feat, prototypes_sa_feats_0,
                                              prototypes_sa_feats_1)

            sa_feats_0 = self.obtain_feat(pc0, pc1, feat1, ot_flow)
            sa_feats_1 = self.obtain_feat(pc1, pc0, feat0, ot_flow_back)
            fused_xyz_0, fused_xyz_1, fused_feats_0, fused_feats_1 = self.feature_coordinate_space(pc0, pc1, ot_flow,
                                                                                                   ot_flow_back, \
                                                                                                   feat0, feat1,
                                                                                                   sa_feats_0,
                                                                                                   sa_feats_1)
        return flows0, flows1

    def process(self, ori_coords, al_sur_sv_coords, encoder_feat_0=None, encoder_feat_1=None, mean_features=None, sur_sv_feature=None):

        flows0 = []
        flows1 = []

        pc0 = ori_coords
        pc1 = al_sur_sv_coords

        if self.use_shared_encoder and encoder_feat_0 is not None:

            feats_0 = self.flow_branch(encoder_feat_0)
            feats_1 = self.flow_branch(encoder_feat_1)
        else:

            if mean_features is not None:

                if not hasattr(self, 'semantic_adapter'):
                    self.semantic_adapter = nn.Linear(mean_features.shape[-1], 16).to(mean_features.device)
                feats_0 = self.semantic_adapter(mean_features)
                feats_1 = self.semantic_adapter(sur_sv_feature)
            else:

                graph0 = Graph.construct_graph(pc0, 6)
                graph1 = Graph.construct_graph(pc1, 6)
                feats_0, _ = self.get_features(pc0, 6, graph0)
                feats_1, _ = self.get_features(pc1, 6, graph1)

        graph0 = Graph.construct_graph(pc0, 6)
        graph1 = Graph.construct_graph(pc1, 6)
        torch.cuda.empty_cache()

        sa_feats_0, ot_flow_forward, sa_feats_1, ot_flow_backward = self.get_flow(pc0, pc1, feats_0, feats_1)

        fused_xyz_0, fused_xyz_1, fused_feats_0, fused_feats_1 = self.feature_coordinate_space(pc0, pc1, ot_flow_forward, ot_flow_backward, \
            feats_0, feats_1, sa_feats_0, sa_feats_1)

        up_flow0 = self.upsample(
            ori_coords.permute(0, 2, 1).contiguous(),
            pc0.permute(0, 2, 1).contiguous(),
            ot_flow_forward.permute(0, 2, 1).contiguous()
        ).permute(0, 2, 1)
        flows0.append(up_flow0)
        up_flow1 = self.upsample(
            al_sur_sv_coords.permute(0, 2, 1).contiguous(),
            pc1.permute(0, 2, 1).contiguous(),
            ot_flow_backward.permute(0, 2, 1).contiguous()
        ).permute(0, 2, 1)
        flows1.append(up_flow1)

        flows0, flows1 = self.obtain_clustering(pc0, pc1, feats_0, feats_1, ot_flow_forward, ot_flow_backward, \
            flows0, flows1, ori_coords, al_sur_sv_coords, graph0, graph1, fused_xyz_0, fused_xyz_1, fused_feats_0, fused_feats_1, num_c = self.numc)

        return flows0, flows1

    def cal_consistency_loss(self, pc0, pc1, flows0, flows1, weight_const):
        loss_consistency_forward = 0.0
        loss_consistency_backward = 0.0

        pc0 = pc0.contiguous()
        pc1 = pc1.contiguous()
        for i in range(len(flows0)):
            ot_flow, ot_flow_back = flows0[i].contiguous(), flows1[i].contiguous()
            new_ot_flow1 = self.warping(pc0, pc1, ot_flow)
            new_ot_flow0 = self.warping(pc1, pc0, ot_flow_back)
            loss_consistency_forward += (ot_flow - new_ot_flow0).norm(p=1, dim=-1).mean()
            loss_consistency_backward += (ot_flow_back - new_ot_flow1).norm(p=1, dim=-1).mean()
            del new_ot_flow1, new_ot_flow0, ot_flow, ot_flow_back
        loss = loss_consistency_forward + loss_consistency_backward
        normalized_loss = torch.sigmoid(loss)
        return weight_const * normalized_loss

    def forward(self, ori_coords, al_sur_sv_coords, encoder_feat_0=None, encoder_feat_1=None, mean_features=None, sur_sv_feature=None):

        if ori_coords.dim() == 2:
            ori_coords = ori_coords.unsqueeze(0)
        if al_sur_sv_coords.dim() == 2:
            al_sur_sv_coords = al_sur_sv_coords.unsqueeze(0)

        if encoder_feat_0 is not None:
            if encoder_feat_0.dim() == 2:
                encoder_feat_0 = encoder_feat_0.unsqueeze(0)
            if encoder_feat_1 is not None and encoder_feat_1.dim() == 2:
                encoder_feat_1 = encoder_feat_1.unsqueeze(0)
        elif mean_features is not None:
            if mean_features.dim() == 2:
                mean_features = mean_features.unsqueeze(0)
            if sur_sv_feature.dim() == 2:
                sur_sv_feature = sur_sv_feature.unsqueeze(0)

        flows0, flows1 = self.process(ori_coords, al_sur_sv_coords,
                                     encoder_feat_0=encoder_feat_0,
                                     encoder_feat_1=encoder_feat_1,
                                     mean_features=mean_features,
                                     sur_sv_feature=sur_sv_feature)

        loss = self.cal_consistency_loss(ori_coords, al_sur_sv_coords, flows0, flows1, self.weight_const)
        return flows0, loss
