import argparse
from dataclasses import dataclass
from typing import List, Tuple, Optional, Any

import torch

from model import NoteEvent


class DecomposeArgs(argparse.Namespace):
    nbs_file: str
    output_file: Optional[str]
    min_kernel_length: int
    min_gap: int
    noteblock_factor: float
    kernel_delay_factor: float
    scatter_delay_factor: float
    scatter_tap_factor: float
    layer_factor: float
    cyclic: bool
    beam_width: int
    beam_extend: int
    verbose: bool
    batch_size: int
    chunk_size: int
    device: Optional[str]

@dataclass
class DecompositionLayer:
    kernel_notes: List[NoteEvent]
    scatter_ticks: List[int]
    noteblocks_saved: int
    kernel_duration: int
    scatter_duration: int
    score: float

@dataclass
class DecompositionResult:
    layers: List[DecompositionLayer]
    residual_notes: List[NoteEvent]
    total_original_notes: int
    total_reconstructed_noteblocks: int
    compression_ratio: float
    time_elapsed_ms: float

@dataclass
class GpuBeamPath:
    R: torch.Tensor  # 显存残差掩码 [1, C, T]
    layers: List[DecompositionLayer]
    total_saved: int
    rank_score: float

@dataclass(frozen=True)
class ScoreFactor:
    noteblock_factor: float
    kernel_delay_factor: float
    scatter_delay_factor: float
    scatter_tap_factor: float
    layer_factor: float
