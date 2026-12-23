"""DiffRep model: intra-view attention, inter-view attention, view fusion."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def full_attention_conv(qs, ks, vs, output_attn=False):
    """Attention over the nodes of one view.  qs/ks/vs: (N, d)."""
    attention_num = torch.sigmoid(torch.einsum("nd,ld->nl", qs, ks))
    normaliser = attention_num.sum(dim=1, keepdim=True) + 1e-8
    attention = attention_num / normaliser
    attn_output = torch.einsum("nl,ld->nd", attention, vs)
    if output_attn:
        return attn_output, attention_num
    return attn_output


class IntraViewDiffusion(nn.Module):
    """Every view updates its node embeddings with full attention."""

    def __init__(self, in_channels, out_channels, view):
        super().__init__()
        self.key_proj = nn.ModuleList()
        self.query_proj = nn.ModuleList()
        self.value_proj = nn.ModuleList()
        for _ in range(view):
            self.key_proj.append(nn.Sequential(
                nn.Linear(in_channels, out_channels),
                nn.BatchNorm1d(out_channels)))
            self.query_proj.append(nn.Sequential(
                nn.Linear(in_channels, out_channels),
                nn.BatchNorm1d(out_channels)))
            self.value_proj.append(nn.Sequential(
                nn.Linear(in_channels, out_channels),
                nn.BatchNorm1d(out_channels)))
        self.views = view

    def forward(self, latent_feature):
        out = []
        for v in range(self.views):
            feat = latent_feature[v]
            key = self.key_proj[v](feat)
            query = self.query_proj[v](feat)
            value = self.value_proj[v](feat)
            out.append(full_attention_conv(query, key, value))
        return torch.stack(out, dim=0)


class InterViewDiffusion(nn.Module):
    """Every view attends to the other view through a 2x2 doubly-stochastic
    matrix; the exchange is view-level, not per node."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.WQ = nn.Linear(in_channels, out_channels)
        self.WK = nn.Linear(in_channels, out_channels)
        self.WV = nn.Linear(in_channels, out_channels)
        self.bn_q = nn.BatchNorm1d(out_channels)
        self.bn_k = nn.BatchNorm1d(out_channels)
        self.bn_v = nn.BatchNorm1d(out_channels)

    @staticmethod
    def _projection_p(p):
        dim = p.size(0)
        one = torch.ones(dim, 1, device=p.device)
        p1 = torch.relu(p)
        p2 = p1 - (torch.mm(torch.mm(p1, one) - one, one.t()) / dim)
        p3 = p2 - (torch.mm(one, torch.mm(one.t(), p2) - one.t()) / dim)
        return p3

    @staticmethod
    def _softmax_projection(x):
        return (F.softmax(x, dim=0) + F.softmax(x, dim=1)) * 0.5

    def _multi_projection(self, x):
        x = self._softmax_projection(x)
        for _ in range(10):
            x = self._projection_p(x)
        return x

    def forward(self, latent_feature):
        view_num, n, hidden = latent_feature.shape

        def project(linear, bn, x):
            x = linear(x).permute(1, 0, 2).reshape(-1, hidden)
            x = bn(x)
            return x.reshape(n, view_num, hidden).permute(1, 0, 2)

        q = project(self.WQ, self.bn_q, latent_feature)
        k = project(self.WK, self.bn_k, latent_feature)
        v = project(self.WV, self.bn_v, latent_feature)

        q = q / (torch.norm(q, p="fro", dim=(1, 2), keepdim=True) + 1e-8)
        k = k / (torch.norm(k, p="fro", dim=(1, 2), keepdim=True) + 1e-8)
        v = v / (torch.norm(v, p="fro", dim=(1, 2), keepdim=True) + 1e-8)

        p = torch.sigmoid(torch.einsum("ivd,jvd->ij", q, k))
        p = self._multi_projection(p)
        return torch.einsum("ij,ivd->jvd", p, v)


class ViewAttentionFusion(nn.Module):
    """One softmax weight per view (shared by all nodes), then a weighted sum."""

    def __init__(self, hidden_dim, view_num):
        super().__init__()
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.temperature = nn.Parameter(torch.tensor(math.sqrt(hidden_dim)))

    def forward(self, view_features):
        view_num, n, hidden = view_features.shape
        view_avg = F.adaptive_avg_pool1d(
            view_features.permute(1, 2, 0), 1).squeeze(-1).mean(0)
        q = self.query_proj(view_avg).unsqueeze(0)
        k = self.key_proj(view_features.mean(dim=1))
        scores = torch.einsum("hd,vd->v", q, k) / self.temperature
        weights = F.softmax(scores, dim=0).unsqueeze(-1).unsqueeze(-1)
        return (weights * view_features).sum(0)


class GL_DiffBN(nn.Module):
    def __init__(self, in_channels_list, hidden_channels, out_channels, view, args):
        super().__init__()
        self.view = len(in_channels_list)
        self.classifier = nn.ModuleList()
        for v in range(self.view):
            self.classifier.append(nn.Sequential(
                nn.Linear(in_channels_list[v], hidden_channels),
                nn.ReLU(),
                nn.Dropout(args.dropout)))

        self.alpha = args.alpha
        self.layers = args.layers
        self.intra = nn.ModuleList()
        self.inter = nn.ModuleList()
        for _ in range(args.layers):
            self.intra.append(
                IntraViewDiffusion(hidden_channels, hidden_channels, self.view))
            self.inter.append(
                InterViewDiffusion(hidden_channels, hidden_channels))

        self.fusion = ViewAttentionFusion(hidden_channels, self.view)
        self.final_classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x_list, return_hidden=False):
        latent = [self.classifier[v](x_list[v]) for v in range(self.view)]
        latent = torch.stack(latent, dim=0)

        for layer in range(self.layers):
            intra = self.intra[layer](latent)
            inter = self.inter[layer](latent)
            latent = (1 - self.alpha) * latent + self.alpha * (intra + inter) * 0.5

        hidden = self.fusion(latent)
        out = self.final_classifier(hidden)
        if return_hidden:
            return hidden, out
        return out
