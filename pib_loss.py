# pib_loss.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PIBLossEngine(nn.Module):


    def __init__(self, l_eqa=0.5, l_rom=0.1, l_chain=0.05, l_sym=0.03):
        super().__init__()
        self.l_eqa, self.l_rom, self.l_chain, self.l_sym = l_eqa, l_rom, l_chain, l_sym

        self.rom_max = math.pi * (140.0 / 180.0)
        self.rom_min = 0.0

    def forward(self, pred_pose, gt_pose, pred_qa, gt_qa):

        loss_pose = F.smooth_l1_loss(pred_pose, gt_pose)
        loss_eqa = F.smooth_l1_loss(pred_qa, gt_qa)


        u1 = pred_pose[:, :, 2, :] - pred_pose[:, :, 1, :]
        u2 = pred_pose[:, :, 3, :] - pred_pose[:, :, 2, :]

        cos_t = (u1 * u2).sum(dim=-1) / (torch.norm(u1, p=2, dim=-1) * torch.norm(u2, p=2, dim=-1) + 1e-6)
        theta_knee = torch.acos(torch.clamp(cos_t, -0.999, 0.999))

        penalty_max = F.relu(theta_knee - self.rom_max) ** 2
        penalty_min = F.relu(self.rom_min - theta_knee) ** 2
        loss_rom = (penalty_max + penalty_min).mean()


        vel_angle = theta_knee[:, 1:] - theta_knee[:, :-1]
        v_mean = vel_angle.mean(dim=-1, keepdim=True)
        v_center = vel_angle - v_mean
        pred_corr = (v_center * v_center).sum(dim=-1) / (torch.norm(v_center, p=2, dim=-1) ** 2 + 1e-6)
        loss_chain = F.mse_loss(pred_corr, torch.full_like(pred_corr, 0.92))

        loss_sym = F.mse_loss(pred_pose[:, :, 4, :], pred_pose[:, :, 5, :])


        total_loss = loss_pose + (self.l_eqa * loss_eqa) + (self.l_rom * loss_rom) + \
                     (self.l_chain * loss_chain) + (self.l_sym * loss_sym)

        return total_loss, loss_pose, loss_eqa