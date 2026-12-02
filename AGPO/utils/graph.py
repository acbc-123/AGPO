"""
References:
FLOT: https://github.com/valeoai/FLOT
"""

import torch, gc
import faiss

# class Graph:
#     def __init__(self, edges, edge_feats, k_neighbors, size):
#         """
#         Directed nearest neighbor graph constructed on a point cloud.
#
#         Parameters
#         ----------
#         edges : torch.Tensor
#             Contains list with nearest neighbor indices.
#         edge_feats : torch.Tensor
#             Contains edge features: relative point coordinates.
#         k_neighbors : int
#             Number of nearest neighbors.
#         size : tuple(int, int)
#             Number of points.
#
#         """
#
#         self.edges = edges
#         self.size = tuple(size)
#         self.edge_feats = edge_feats
#         self.k_neighbors = k_neighbors
#
#     @staticmethod
#     def construct_graph(pcloud, nb_neighbors):
#         """
#         Construct a directed nearest neighbor graph on the input point cloud.
#
#         Parameters
#         ----------
#         pcloud : torch.Tensor
#             Input point cloud. Size B x N x 3.
#         nb_neighbors : int
#             Number of nearest neighbors per point.
#
#         Returns
#         -------
#         graph : flot.models.graph.Graph
#             Graph build on input point cloud containing the list of nearest
#             neighbors (NN) for each point and all edge features (relative
#             coordinates with NN).
#
#         """
#         gc.collect()
#         torch.cuda.empty_cache()
#
#         # Size
#         nb_points = pcloud.shape[1]
#         size_batch = pcloud.shape[0]
#
#         # Distance between points
#         distance_matrix = torch.sum(pcloud ** 2, -1, keepdim=True)
#         distance_matrix = distance_matrix + distance_matrix.transpose(1, 2)
#         distance_matrix = distance_matrix - 2 * torch.bmm(
#             pcloud, pcloud.transpose(1, 2)
#         )
#
#         # Find nearest neighbors
#         neighbors = torch.argsort(distance_matrix, -1)[..., :nb_neighbors]
#         effective_nb_neighbors = neighbors.shape[-1]
#         neighbors = neighbors.reshape(size_batch, -1)
#
#         # Edge origin
#         idx = torch.arange(nb_points, device=distance_matrix.device).long()
#         idx = torch.repeat_interleave(idx, effective_nb_neighbors)
#
#         # Edge features
#         edge_feats = []
#         for ind_batch in range(size_batch):
#             edge_feats.append(
#                 pcloud[ind_batch, neighbors[ind_batch].clone()] - pcloud[ind_batch, idx]
#             )
#         edge_feats = torch.cat(edge_feats, 0)
#
#         # Handle batch dimension to get indices of nearest neighbors
#         for ind_batch in range(1, size_batch):
#             neighbors[ind_batch] = neighbors[ind_batch] + ind_batch * nb_points
#         neighbors = neighbors.view(-1)
#
#         # Create graph
#         graph = Graph(
#             neighbors,
#             edge_feats,
#             effective_nb_neighbors,
#             [size_batch * nb_points, size_batch * nb_points],
#         )
#
#         return graph

import torch
import faiss
import numpy as np

class Graph:
    def __init__(self, edges, edge_feats, k_neighbors, size):
        self.edges = edges
        self.size = tuple(size)
        self.edge_feats = edge_feats
        self.k_neighbors = k_neighbors
    @staticmethod
    def construct_graph(pcloud, nb_neighbors):
        """
        Construct a directed nearest neighbor graph on the input point cloud using Faiss.

        Parameters
        ----------
        pcloud : torch.Tensor
            Input point cloud. Size B x N x 3.
        nb_neighbors : int
            Number of nearest neighbors per point.

        Returns
        -------
        graph : Graph
            Graph build on input point cloud containing the list of nearest
            neighbors (NN) for each point and all edge features (relative
            coordinates with NN).
        """
        # Size
        nb_points = pcloud.shape[1]
        size_batch = pcloud.shape[0]

        # Flatten the point cloud for FAISS
        pcloud_np = pcloud.view(-1, 3).cpu().numpy()  # Reshape for FAISS

        # Build FAISS index
        index = faiss.IndexFlatL2(3)  # L2 distance for 3D
        index.add(pcloud_np)  # Add data to the index

        # Query the index
        _, neighbors = index.search(pcloud_np, nb_neighbors + 1)  # +1 because self-match is included

        # Remove self-match, adjust the shape for batch processing, and convert to long tensor
        neighbors = neighbors[:, 1:].reshape(size_batch, nb_points, nb_neighbors)
        neighbors_tensor = torch.from_numpy(neighbors).to(pcloud.device, dtype=torch.long)

        # Prepare edge features
        # Prepare edge features
        neighbors_flat = neighbors_tensor.reshape(-1)
        batch_indices = torch.arange(size_batch, device=pcloud.device).repeat_interleave(nb_points * nb_neighbors)
        expanded_pcloud = pcloud.repeat_interleave(nb_neighbors, dim=1)

        edge_feats = expanded_pcloud[batch_indices, neighbors_flat, :] - pcloud.repeat(1, nb_neighbors, 1).reshape(-1, 3)
        edge_feats = edge_feats.reshape(size_batch, nb_points, nb_neighbors, 3)

        # Create graph
        graph = Graph(
            neighbors_tensor,
            edge_feats,
            nb_neighbors,
            [size_batch * nb_points, size_batch * nb_points],
        )

        return graph
