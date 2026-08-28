import argparse
from typing import Optional, List, Dict

import torch

import pynbs
from decomposer import GpuBooleanScoreDecomposer, DecomposeArgs, ScoreFactor
from model import NoteEvent
from pynbs import File


def nbs_file_to_event_list(nbs_file: File) -> List[NoteEvent]:
    note_event_list: List[NoteEvent] = []
    instrument_mapping: Dict[int, str] = {
        0: "Harp",
        1: "Double Bass",
        2: "Bass Drum",
        3: "Snare Drum",
        4: "Click",
        5: "Guitar",
        6: "Flute",
        7: "Bell",
        8: "Chime",
        9: "Xylophone",
        10: "Iron Xylophone",
        11: "Cow Bell",
        12: "Didgeridoo",
        13: "Bit",
        14: "Banjo",
        15: "Pling",
        16: "Trumpet",
        17: "Exposed Trumpet",
        18: "Weathered Trumpet",
        19: "Oxidized Trumpet"
    }
    for instrument in nbs_file.instruments:
        instrument_mapping[instrument.id] = instrument.name
    for note in nbs_file.notes:
        note_event_list.append(NoteEvent(tick=note.tick,
                                         instrument=instrument_mapping[note.instrument],
                                         key=note.key))
    return note_event_list

def decompose_command(args: DecomposeArgs):
    nbs_file: File = pynbs.read(args.nbs_file)
    if args.verbose:
        print("Preprocessing score...")
    score = nbs_file_to_event_list(nbs_file)
    score = sorted(list(set(score)))
    fac = ScoreFactor(
        noteblock_factor=args.noteblock_factor,
        kernel_delay_factor=args.kernel_delay_factor,
        scatter_delay_factor=args.scatter_delay_factor,
        scatter_tap_factor=args.scatter_tap_factor,
        layer_factor=args.layer_factor
    )
    decomposer = GpuBooleanScoreDecomposer(
        min_kernel_len=args.min_kernel_length,
        min_gap=args.min_gap,
        score_factors=fac,
        cyclic=args.cyclic,
        beam_width=args.beam_width,
        verbose=args.verbose,
        batch_size=args.batch_size,
        device=args.device
    )

    result = decomposer.decompose(score)

    print("===================== 分解结果报告 =====================")
    print(f"原谱音符总数: {result.total_original_notes} 个")
    print(f"重建所需音符盒: {result.total_reconstructed_noteblocks} 个 (Kernel音符 + 残差音符)")
    print(f"净压缩率: {result.compression_ratio * 100:.2f}%")
    print(f"计算耗时: {result.time_elapsed_ms:.2f} ms\n")

    for i, layer in enumerate(result.layers):
        print(f"--- [Layer {i + 1}] 跨度: {layer.kernel_duration} ticks | 节省: {layer.noteblocks_saved} 个音符盒 ---")
        print(f"  Kernel ({len(layer.kernel_notes)} 盒): {layer.kernel_notes}")
        print(f"  Scatter ({len(layer.scatter_ticks)} 次触发): {layer.scatter_ticks}")

    if result.residual_notes:
        print(f"\n--- [残差直放层] ({len(result.residual_notes)} 盒) ---")
        print(f"  Residual: {result.residual_notes}")