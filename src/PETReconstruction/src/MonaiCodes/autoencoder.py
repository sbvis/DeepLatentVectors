from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import List
import torch
import torch.nn as nn
from typing import List
from monai.networks.blocks.convolutions import Convolution, ResidualUnit
from monai.networks.layers.factories import Act, Norm
from monai.utils import alias, export

__all__ = ["AutoEncoder"]

@alias("AutoEncoder")
class AutoEncoder(nn.Module):

    def _get_down_layer(self, in_channels: int, out_channels: int, strides: int, is_top: bool) -> nn.Module:

        mod: nn.Module
        if self.num_res_units > 0:
            mod = ResidualUnit(
                self.dimensions,
                in_channels,
                out_channels,
                strides=strides,
                kernel_size=self.kernel_size,
                subunits=self.num_res_units,
                act=self.act,
                norm=self.norm,
                dropout=self.dropout,
                bias=self.bias,
                adn_ordering=self.adn_ordering,
            )
            return mod
        mod = Convolution(
            self.dimensions,
            in_channels,
            out_channels,
            strides=strides,
            kernel_size=self.kernel_size,
            act=self.act,
            norm=self.norm,
            dropout=self.dropout,
            bias=self.bias,
            adn_ordering=self.adn_ordering,
        )
        return mod

    def _get_bottom_layer(self, in_channels: int, out_channels: int) -> nn.Module:

        return self._get_down_layer(in_channels, out_channels, 1, False)

    def _get_up_layer(self, in_channels: int, out_channels: int, strides: int, is_top: bool) -> nn.Module:

        conv: Convolution | nn.Sequential

        conv = Convolution(
            self.dimensions,
            in_channels,
            out_channels,
            strides=strides,
            kernel_size=self.up_kernel_size,
            act=self.act,
            norm=self.norm,
            dropout=self.dropout,
            bias=self.bias,
            conv_only=is_top and self.num_res_units == 0,
            is_transposed=True,
            adn_ordering=self.adn_ordering,
        )

        if self.num_res_units > 0:
            ru = ResidualUnit(
                self.dimensions,
                out_channels,
                out_channels,
                strides=1,
                kernel_size=self.kernel_size,
                subunits=1,
                act=self.act,
                norm=self.norm,
                dropout=self.dropout,
                bias=self.bias,
                last_conv_only=is_top,
                adn_ordering=self.adn_ordering,
            )
            conv = nn.Sequential(conv, ru)

        return conv

    def _create_encoder_blocks(self, in_channels: int, channels: List[int], strides: List[int])  -> nn.Module:
        """
        Builds the encoder part of the autoencoder.

        Args:
            in_channels: number of input channels.
            channels: sequence of channels. Top block first.
            strides: convolution stride.
        """
        blocks = []
        for idx, (c, s) in enumerate(zip(channels, strides)):
            if self.num_res_units > 0:
                block = ResidualUnit(
                    self.dimensions,
                    in_channels,
                    c,
                    strides=s,
                    kernel_size=self.kernel_size,
                    subunits=self.num_res_units,
                    act=self.act,
                    norm=self.norm,
                    dropout=self.dropout,
                    bias=self.bias,
                    adn_ordering=self.adn_ordering,
                )
            else:
                block = Convolution(
                    self.dimensions,
                    in_channels,
                    c,
                    strides=s,
                    kernel_size=self.kernel_size,
                    act=self.act,
                    norm=self.norm,
                    dropout=self.dropout,
                    bias=self.bias,
                    adn_ordering=self.adn_ordering,
                )
            blocks.append(block)
            in_channels = c
        return nn.Sequential(*blocks)

    def _create_decoder_blocks(self, in_channels: int, channels: List[int], strides: List[int]) -> nn.Module:
        """
        Builds the decoder part of the autoencoder.

        Args:
            in_channels: number of input channels.
            channels: sequence of channels. Top block first.
            strides: convolution stride.
        """
        blocks = []
        # reverse the channels and strides to match the decoder
        channels = list(reversed(channels))
        strides = list(reversed(strides))
        for idx, (c, s) in enumerate(zip(channels, strides)):
            conv = Convolution(
                self.dimensions,
                in_channels,
                c,
                strides=s,
                kernel_size=self.up_kernel_size,
                act=self.act,
                norm=self.norm,
                dropout=self.dropout,
                bias=self.bias,
                conv_only=idx == 0 and self.num_res_units == 0,
                is_transposed=True,
                adn_ordering=self.adn_ordering,
            )
            blocks.append(conv)
            if self.num_res_units > 0:
                ru = ResidualUnit(
                    self.dimensions,
                    c,
                    c,
                    strides=1,
                    kernel_size=self.kernel_size,
                    subunits=1,
                    act=self.act,
                    norm=self.norm,
                    dropout=self.dropout,
                    bias=self.bias,
                    last_conv_only=True,
                    adn_ordering=self.adn_ordering,
                )
                blocks.append(ru)
            in_channels = c
        return nn.Sequential(*blocks)

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        channels: List[int],
        strides: List[int],
        kernel_size: int,
        up_kernel_size: int,
        num_res_units: int,
        act: str,
        norm: str,
        dropout: float,
        bias: bool,
        adn_ordering: str
    ) -> None:
        super().__init__()

        self.dimensions = spatial_dims
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.channels = channels
        self.strides = strides
        self.kernel_size = kernel_size
        self.up_kernel_size = up_kernel_size
        self.num_res_units = num_res_units
        self.act = act
        self.norm = norm
        self.dropout = dropout
        self.bias = bias
        self.adn_ordering = adn_ordering
        self.encoder = self._create_encoder_blocks(in_channels, channels, strides)
        self.decoder = self._create_decoder_blocks(channels[-1], list(reversed(channels)) + [out_channels], strides[::-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        x = self.decoder(x)
        return x
    

AutoEncoder = AutoEncoder
