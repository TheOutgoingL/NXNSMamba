import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, channels, **kwargs):
        super().__init__()

        # 第一个1x1卷积
        self.conv1 = nn.Conv1d(
            in_channels=channels,
            out_channels=channels // 2,
            kernel_size=1,
            **kwargs
        )
        self.bn1 = nn.BatchNorm1d(channels // 2)

        # 3x3深度可分离卷积
        self.dwconv = nn.Conv1d(
            in_channels=channels // 2,
            out_channels=channels // 2,
            kernel_size=3,
            padding=1,
            groups=channels // 2,
            **kwargs
        )
        self.bn2 = nn.BatchNorm1d(channels // 2)

        # 第二个1x1卷积
        self.conv2 = nn.Conv1d(
            in_channels=channels // 2,
            out_channels=channels,
            kernel_size=1,
            **kwargs
        )
        self.bn3 = nn.BatchNorm1d(channels)

        self.relu = nn.ReLU()
        self.norm = nn.LayerNorm(channels)  # 为了匹配你代码中的ln操作

    def forward(self, x):
        # 保存输入用于残差连接
        identity = x

        # 转置维度用于卷积操作
        x = x.transpose(1, 2)
        identity_conv = identity.transpose(1, 2)

        # 主干网络
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.dwconv(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn3(out)

        # 转置回原始维度
        out = out.transpose(1, 2)

        # 残差连接
        out = out + identity

        # 应用ReLU和Layer Normalization
        out = self.relu(self.norm(out))

        return out, identity  # 返回输出和残差连接