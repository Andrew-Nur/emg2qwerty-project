from collections.abc import Sequence
from dataclasses import dataclass

import torch

from emg2qwerty.lightning import LSTMCTCModule, TDSConvCTCModule
from emg2qwerty.modules import SpectrogramNorm


@dataclass
class SelectChannels:
    channels: Sequence[int]

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor[..., list(self.channels)]


@dataclass
class ZeroBands:
    bands: Sequence[int] = ()

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        tensor[:, list(self.bands)] = 0
        return tensor


class ChannelSubsetTDSConvCTCModule(TDSConvCTCModule):
    def __init__(self, channels: Sequence[int], n_fft: int, **kwargs) -> None:
        kwargs["in_features"] = (n_fft // 2 + 1) * len(channels)
        super().__init__(**kwargs)
        self.model[0] = SpectrogramNorm(channels=self.NUM_BANDS * len(channels))


class ChannelSubsetLSTMCTCModule(ChannelSubsetTDSConvCTCModule, LSTMCTCModule):
    pass
