# models.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PointNetBlock(nn.Module):


    def __init__(self, in_c=5, out_c=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_c, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, out_c, 1), nn.BatchNorm1d(out_c), nn.ReLU()
        )

    def forward(self, x):
        # x: (B*W, M, C) -> 通道优先
        return self.net(x.transpose(1, 2)).transpose(1, 2)


class PointToNodeMapping(nn.Module):


    def __init__(self, K=17, D=128):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(K, D))

    def forward(self, f_i):
        scores = torch.matmul(self.queries, f_i.transpose(1, 2)) / math.sqrt(f_i.shape[-1])
        alpha = F.softmax(scores, dim=-1)
        return torch.matmul(alpha, f_i), alpha


class DopplerGuidedGATLayer(nn.Module):


    def __init__(self, K=17, D=128):
        super().__init__()
        self.W_q = nn.Linear(D, D, bias=False)
        self.W_k = nn.Linear(D, D, bias=False)
        self.W_v = nn.Linear(D, D, bias=False)
        self.attn_jointor = nn.Linear(2 * D + 1, 1, bias=False)

    def forward(self, h_k, avg_v):
        B_W, K, D = h_k.shape
        v_diff = torch.abs(avg_v.unsqueeze(2) - avg_v.unsqueeze(1))  # (B*W, K, K)

        q, k, v = self.W_q(h_k), self.W_k(h_k), self.W_v(h_k)

        q_ext = q.unsqueeze(2).expand(-1, -1, K, -1)
        k_ext = k.unsqueeze(1).expand(-1, K, -1, -1)
        v_diff_ext = v_diff.unsqueeze(-1)

        # 融合剛体 Kinematic 先验
        edge_feat = torch.cat([q_ext, k_ext, v_diff_ext], dim=-1)
        e_dop = torch.sigmoid(self.attn_jointor(edge_feat).squeeze(-1))

        feat_scores = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(D)
        alpha = F.softmax(e_dop * feat_scores, dim=-1)
        return torch.matmul(alpha, v)


class DilatedCausalTemporalBlock(nn.Module):


    def __init__(self, D, W):
        super().__init__()
        self.c1 = nn.Conv1d(D, D, kernel_size=3, padding=1, dilation=1)
        self.c2 = nn.Conv1d(D, D, kernel_size=3, padding=2, dilation=2)
        self.c4 = nn.Conv1d(D, D, kernel_size=3, padding=4, dilation=4)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.gate = nn.Linear(D, 3)

    def forward(self, x):
        x = x.transpose(1, 2)
        W_len = x.shape[-1]
        h1 = F.relu(self.c1(x))[:, :, :W_len]
        h2 = F.relu(self.c2(x))[:, :, :W_len]
        h4 = F.relu(self.c4(x))[:, :, :W_len]

        beta = F.softmax(self.gate(self.pool(h1 + h2 + h4).squeeze(-1)), dim=-1)
        f_stack = torch.stack([h1, h2, h4], dim=1)
        fused = (f_stack * beta.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)
        return fused.transpose(1, 2)


class PIBNet(nn.Module):


    def __init__(self, W=10, M=64, K=17, D=128):
        super().__init__()
        self.W, self.M, self.K = W, M, K
        self.pt_encoder = PointNetBlock()
        self.mapper = PointToNodeMapping(K, D)
        self.gat = DopplerGuidedGATLayer(K, D)
        self.temporal_subnet = DilatedCausalTemporalBlock(D=D * K, W=W)


        self.pose_line = nn.Linear(D, 3)
        self.qa_line1 = nn.Linear(D * K, 128)
        self.qa_line2 = nn.Linear(128, 1)
        self.drop = nn.Dropout(p=0.3)

    def forward(self, x):
        B, W, M, C = x.shape
        v_raw = x[:, :, :, 3].reshape(B * W, M)

        f_i = self.pt_encoder(x.reshape(B * W, M, C))
        h_k, alpha = self.mapper(f_i)

        avg_v = torch.matmul(alpha, v_raw.unsqueeze(-1)).squeeze(-1)
        h_k_refined = self.gat(h_k, avg_v)


        pred_pose = self.pose_line(h_k_refined).reshape(B, W, self.K, 3)


        h_temporal = h_k_refined.reshape(B, W, self.K * -1)
        h_fused = self.temporal_subnet(h_temporal)[:, -1, :]

        pred_qa = self.qa_line2(self.drop(F.relu(self.qa_line1(h_fused)))).squeeze(-1)
        return pred_pose, pred_qa