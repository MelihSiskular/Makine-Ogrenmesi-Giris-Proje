"""SAC+HER icin ozel oznitelik cikarici: hedefe-goreli bilgiyi (araç cercevesinde) achieved/desired_goal'dan hesaplar.
HER hedefi yeniden etiketledigi icin bu bilgi gozleme degil agin icinde, ornekten ornege tutarli hesaplanir.
Girdi sozlugu: observation = [16 isin, v/vmax, sin(yaw), cos(yaw), (direksiyon)], achieved/desired = [x/32, y/32, cos2yaw, sin2yaw, v/vmax]."""
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

GOAL_POS_NORM = 32.0   # parking_env.GOAL_POS_NORM ile ayni


class GoalRelExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, n_rays=16):
        obs_dim = observation_space["observation"].shape[0]
        super().__init__(observation_space, features_dim=obs_dim + 14)
        self.n_rays = n_rays

    def forward(self, o):
        obs, a, d = o["observation"], o["achieved_goal"], o["desired_goal"]
        n = self.n_rays
        s, c = obs[:, n + 1], obs[:, n + 2]                       # sin(yaw), cos(yaw)
        dx, dy = (d[:, 0] - a[:, 0]) * GOAL_POS_NORM, (d[:, 1] - a[:, 1]) * GOAL_POS_NORM   # metre, dunya cercevesi
        rx, ry = c * dx + s * dy, -s * dx + c * dy                # hedef, arac cercevesinde (metre)
        dist = torch.sqrt(dx * dx + dy * dy + 1e-8)
        cd = a[:, 2] * d[:, 2] + a[:, 3] * d[:, 3]                # cos(2*yaw hatasi)
        sd = a[:, 3] * d[:, 2] - a[:, 2] * d[:, 3]                # sin(2*yaw hatasi)
        ang = torch.atan2(sd, cd) / 3.14159265                    # [-1,1], yaw hatasi = ang*pi/2
        dv = a[:, 4] - d[:, 4]
        rel = torch.stack([
            rx / 20, ry / 20, torch.clamp(rx / 2, -3, 3), torch.clamp(ry / 2, -3, 3),
            dist / 20, torch.clamp(dist / 2, 0, 3), torch.clamp(dist / 0.5, 0, 3),
            cd, sd, ang, torch.clamp(ang * 5, -3, 3), dv, torch.clamp(dv * 10, -3, 3),
            (rx > 0).float() * 2 - 1], dim=1)
        return torch.cat([obs, rel], dim=1)
