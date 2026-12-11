"""ModernTCN 主模型。

本文件改编自作者官方仓库
https://github.com/luodhhh/ModernTCN （commit 56a9a2c，MIT 许可），
保留 ModernTCN block 的核心结构（大核深度可分离卷积 + ConvFFN +
变量维度的 FFN），并改写为统一的 ``(B, L, C)`` 接口，便于与基线共享
同一套训练与评价代码。改动清单见 ``REPRODUCTION.md``。
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn


class RevIN(nn.Module):
    """可逆实例归一化，缓解训练/测试分布漂移。

    Args:
        num_features: 变量数。
        eps: 数值稳定项。
        affine: 是否学习逐变量的缩放与偏移。
        subtract_last: 是否减去最后一个时间步而非均值。
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        affine: bool = True,
        subtract_last: bool = False,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        """按 ``norm`` 或 ``denorm`` 模式进行实例归一化。"""
        if mode == "norm":
            self._get_statistics(x)
            return self._normalize(x)
        if mode == "denorm":
            return self._denormalize(x)
        raise ValueError(f"未知模式: {mode}")

    def _get_statistics(self, x: torch.Tensor) -> None:
        """统计量按时间维计算，输入布局为 (B, C, L)。"""
        if self.subtract_last:
            self.last = x[:, :, -1:]
        else:
            self.mean = torch.mean(x, dim=2, keepdim=True).detach()
        self.stdev = torch.sqrt(
            torch.var(x, dim=2, keepdim=True, unbiased=False) + self.eps
        ).detach()

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        x = x - self.last if self.subtract_last else x - self.mean
        x = x / self.stdev
        if self.affine:
            weight = self.affine_weight.view(1, -1, 1)
            bias = self.affine_bias.view(1, -1, 1)
            x = x * weight + bias
        return x

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.affine:
            weight = self.affine_weight.view(1, -1, 1)
            bias = self.affine_bias.view(1, -1, 1)
            x = (x - bias) / (weight + self.eps * self.eps)
        x = x * self.stdev
        return x + self.last if self.subtract_last else x + self.mean


def _conv_bn(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int,
    groups: int,
    padding: int | None = None,
) -> nn.Sequential:
    """构造 Conv1d + BatchNorm1d 组合。"""
    if padding is None:
        padding = kernel_size // 2
    return nn.Sequential(
        nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        ),
        nn.BatchNorm1d(out_channels),
    )


def _fuse_bn(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> tuple[torch.Tensor, torch.Tensor]:
    """把卷积后的 BatchNorm 融合进卷积核，用于结构重参数化。"""
    kernel = conv.weight
    std = (bn.running_var + bn.eps).sqrt()
    scale = (bn.weight / std).reshape(-1, 1, 1)
    bias = bn.bias - bn.running_mean * bn.weight / std
    return kernel * scale, bias


class ReparamLargeKernelConv(nn.Module):
    """大核深度卷积 + 小核卷积分支的可重参数化结构。"""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        small_kernel: int | None,
        merged: bool = False,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.small_kernel = small_kernel
        if merged:
            self.lkb_reparam = nn.Conv1d(
                channels,
                channels,
                kernel_size,
                padding=kernel_size // 2,
                groups=channels,
                bias=True,
            )
            return
        self.lkb_origin = _conv_bn(channels, channels, kernel_size, 1, channels)
        if small_kernel is not None:
            if small_kernel > kernel_size:
                raise ValueError("small_kernel 不能大于 kernel_size")
            self.small_conv = _conv_bn(channels, channels, small_kernel, 1, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入 (B, C, L)，输出同形状。"""
        if hasattr(self, "lkb_reparam"):
            return self.lkb_reparam(x)
        out = self.lkb_origin(x)
        if hasattr(self, "small_conv"):
            out = out + self.small_conv(x)
        return out

    def structural_reparam(self) -> None:
        """把多分支卷积等价合并为单个大核卷积（推理加速）。"""
        if hasattr(self, "lkb_reparam"):
            return
        kernel, bias = _fuse_bn(self.lkb_origin[0], self.lkb_origin[1])
        if hasattr(self, "small_conv"):
            small_kernel, small_bias = _fuse_bn(self.small_conv[0], self.small_conv[1])
            bias = bias + small_bias
            pad = (self.kernel_size - self.small_kernel) // 2
            padded = torch.zeros_like(kernel)
            padded[:, :, pad : pad + small_kernel.shape[-1]] = small_kernel
            kernel = kernel + padded
        conv = nn.Conv1d(
            self.lkb_origin[0].in_channels,
            self.lkb_origin[0].out_channels,
            self.kernel_size,
            padding=self.kernel_size // 2,
            groups=self.lkb_origin[0].groups,
            bias=True,
        )
        conv.weight.data = kernel
        conv.bias.data = bias
        self.lkb_reparam = conv
        del self.lkb_origin
        if hasattr(self, "small_conv"):
            del self.small_conv


class Block(nn.Module):
    """ModernTCN block：DWConv + ConvFFN(变量共享) + ConvFFN(变量独立)。"""

    def __init__(
        self,
        large_size: int,
        small_size: int,
        dmodel: int,
        dff: int,
        nvars: int,
        dropout: float = 0.1,
        merged: bool = False,
    ) -> None:
        super().__init__()
        self.dw = ReparamLargeKernelConv(nvars * dmodel, large_size, small_size, merged)
        self.norm = nn.BatchNorm1d(dmodel)
        self.ffn1_pw1 = nn.Conv1d(nvars * dmodel, nvars * dff, 1, groups=nvars)
        self.ffn1_pw2 = nn.Conv1d(nvars * dff, nvars * dmodel, 1, groups=nvars)
        self.ffn2_pw1 = nn.Conv1d(nvars * dmodel, nvars * dff, 1, groups=dmodel)
        self.ffn2_pw2 = nn.Conv1d(nvars * dff, nvars * dmodel, 1, groups=dmodel)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入 (B, nvars, dmodel, N)，输出同形状。"""
        residual = x
        batch, nvars, dmodel, length = x.shape
        x = self.dw(x.reshape(batch, nvars * dmodel, length))
        x = self.norm(x.reshape(batch * nvars, dmodel, length))
        x = x.reshape(batch, nvars * dmodel, length)

        x = self.drop1(self.ffn1_pw1(x))
        x = self.act(x)
        x = self.ffn1_pw2(self.drop2(x))
        x = x.reshape(batch, nvars, dmodel, length)

        x = x.permute(0, 2, 1, 3).reshape(batch, dmodel * nvars, length)
        x = self.drop1(self.ffn2_pw1(x))
        x = self.act(x)
        x = self.ffn2_pw2(self.drop2(x))
        x = x.reshape(batch, dmodel, nvars, length).permute(0, 2, 1, 3)
        return residual + x


class Stage(nn.Module):
    """由若干 ModernTCN block 组成的阶段。"""

    def __init__(
        self,
        num_blocks: int,
        ffn_ratio: int,
        large_size: int,
        small_size: int,
        dmodel: int,
        nvars: int,
        dropout: float,
        merged: bool,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                Block(
                    large_size=large_size,
                    small_size=small_size,
                    dmodel=dmodel,
                    dff=dmodel * ffn_ratio,
                    nvars=nvars,
                    dropout=dropout,
                    merged=merged,
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """依次通过所有 block。"""
        for block in self.blocks:
            x = block(x)
        return x


class FlattenHead(nn.Module):
    """把 (B, C, D, N) 特征展平后线性映射到预测长度。"""

    def __init__(
        self, n_vars: int, n_features: int, pred_len: int, dropout: float
    ) -> None:
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(n_features, pred_len)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入 (B, C, D, N)，输出 (B, C, pred_len)。"""
        return self.dropout(self.linear(self.flatten(x)))


class ModernTCN(nn.Module):
    """ModernTCN 长期预测模型。

    Args:
        seq_len: 输入长度。
        pred_len: 预测长度。
        n_vars: 变量数。
        patch_size: stem 卷积核大小。
        patch_stride: stem 卷积步长。
        ffn_ratio: ConvFFN 扩张比例。
        num_blocks: 每个阶段的 block 数。
        large_size: 每个阶段的大核尺寸。
        small_size: 每个阶段的小核尺寸。
        dims: 各阶段通道数。
        backbone_dropout: block 内 dropout。
        head_dropout: 预测头 dropout。
        revin: 是否使用 RevIN。
        affine: RevIN 是否使用可学习仿射参数。
        subtract_last: RevIN 是否减去最后一步。
        merged: 是否直接使用融合后的大核卷积。
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_vars: int,
        patch_size: int = 8,
        patch_stride: int = 4,
        ffn_ratio: int = 1,
        num_blocks: Sequence[int] | int = (1,),
        large_size: Sequence[int] | int = (51,),
        small_size: Sequence[int] | int = (5,),
        dims: Sequence[int] = (64, 64, 64, 64),
        backbone_dropout: float = 0.3,
        head_dropout: float = 0.0,
        revin: bool = True,
        affine: bool = True,
        subtract_last: bool = False,
        merged: bool = False,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.nvars = n_vars
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.num_stages = len(_as_list(num_blocks))
        if self.num_stages > 4:
            raise ValueError("最多支持 4 个阶段")
        blocks = _as_list(num_blocks)
        large_sizes = _as_list(large_size)
        small_sizes = _as_list(small_size)
        if not (len(blocks) == len(large_sizes) == len(small_sizes)):
            raise ValueError("num_blocks、large_size、small_size 长度需一致")
        if len(dims) != 4:
            raise ValueError("dims 需提供 4 个通道数")

        self.use_revin = revin
        if revin:
            self.revin_layer = RevIN(n_vars, affine=affine, subtract_last=subtract_last)

        self.downsample_layers = nn.ModuleList()
        self.downsample_layers.append(
            nn.Sequential(
                nn.Conv1d(1, dims[0], kernel_size=patch_size, stride=patch_stride),
                nn.BatchNorm1d(dims[0]),
            )
        )
        for index in range(3):
            self.downsample_layers.append(
                nn.Sequential(
                    nn.BatchNorm1d(dims[index]),
                    nn.Conv1d(dims[index], dims[index + 1], kernel_size=4, stride=4),
                )
            )

        self.stages = nn.ModuleList(
            [
                Stage(
                    num_blocks=blocks[index],
                    ffn_ratio=ffn_ratio,
                    large_size=large_sizes[index],
                    small_size=small_sizes[index],
                    dmodel=dims[index],
                    nvars=n_vars,
                    dropout=backbone_dropout,
                    merged=merged,
                )
                for index in range(self.num_stages)
            ]
        )

        patch_num = seq_len // patch_stride
        downsample_factor = 4 ** (self.num_stages - 1)
        if patch_num % downsample_factor == 0:
            head_features = dims[self.num_stages - 1] * patch_num // downsample_factor
        else:
            head_features = dims[self.num_stages - 1] * (
                patch_num // downsample_factor + 1
            )
        self.head = FlattenHead(n_vars, head_features, pred_len, head_dropout)

    def forward_feature(self, x: torch.Tensor) -> torch.Tensor:
        """输入 (B, C, L)，输出 (B, C, D, N) 特征。"""
        x = x.unsqueeze(-2)
        for index in range(self.num_stages):
            batch, nvars, dmodel, length = x.shape
            x = x.reshape(batch * nvars, dmodel, length)
            if index == 0:
                if self.patch_size != self.patch_stride:
                    pad_len = self.patch_size - self.patch_stride
                    pad = x[:, :, -1:].repeat(1, 1, pad_len)
                    x = torch.cat([x, pad], dim=-1)
            elif length % 4 != 0:
                pad_len = 4 - length % 4
                x = torch.cat([x, x[:, :, -pad_len:]], dim=-1)
            x = self.downsample_layers[index](x)
            _, out_dim, out_length = x.shape
            x = x.reshape(batch, nvars, out_dim, out_length)
            x = self.stages[index](x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入 (B, L, C)，输出 (B, pred_len, C)。"""
        series = x.permute(0, 2, 1)
        if self.use_revin:
            series = self.revin_layer(series, "norm")
        features = self.forward_feature(series)
        output = self.head(features)
        if self.use_revin:
            output = self.revin_layer(output, "denorm")
        return output.permute(0, 2, 1)

    def structural_reparam(self) -> None:
        """对所有可重参数化卷积执行融合。"""
        for module in self.modules():
            if isinstance(module, ReparamLargeKernelConv):
                module.structural_reparam()


def _as_list(value: Sequence[int] | int) -> list[int]:
    """把标量或序列统一转换为列表。"""
    if isinstance(value, int):
        return [value]
    return list(value)
