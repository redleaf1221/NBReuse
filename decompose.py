import json
from pathlib import Path
from typing import Optional, List, Dict, Any

import pynbs
from decomposer import GpuBooleanScoreDecomposer, DecomposeArgs, ScoreFactor, DecompositionResult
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

def result_to_json(result: DecompositionResult) -> dict[str, list[Any]]:
    result_json = {"layers": []}
    for layer in result.layers:
        result_json["layers"].append({
            "kernel": [],
            "scatter": []
        })
        for note in layer.kernel_notes:
            result_json["layers"][-1]["kernel"].append({
                "tick": note.tick,
                "instrument": note.instrument,
                "key": note.key
            })
        for scatter in layer.scatter_ticks:
            result_json["layers"][-1]["scatter"].append(scatter)
    result_json["layers"].append({
        "kernel": [],
        "scatter": [0]
    })
    for note in result.residual_notes:
        result_json["layers"][-1]["kernel"].append({
            "tick": note.tick,
            "instrument": note.instrument,
            "key": note.key
        })
    return result_json

def decompose_command(args: DecomposeArgs):
    nbs_file: File = pynbs.read(Path(args.nbs_file))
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
        beam_extend=args.beam_extend,
        verbose=args.verbose,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        device=args.device
    )

    result = decomposer.decompose(score)

    print("===================== 分解结果报告 =====================")
    print(f"原谱音符总数: {result.total_original_notes} 个")
    print(f"重建所需音符盒: {result.total_reconstructed_noteblocks} 个 (Kernel音符 + 残差音符)")
    print(f"净压缩率: {result.compression_ratio * 100:.2f}%")
    print(f"计算耗时: {result.time_elapsed_ms:.2f} ms\n")

    for i, layer in enumerate(result.layers):
        print(f"--- [Layer {i + 1}] 节省: {layer.noteblocks_saved} 个音符盒 ---")
        print(f"  Kernel 盒数={len(layer.kernel_notes)}(跨度={layer.kernel_duration}t)")
        print(f"  Scatter 触发={len(layer.scatter_ticks)}(跨度={layer.scatter_duration}t)")

    if result.residual_notes:
        print(f"--- [残差直放层] 盒数={len(result.residual_notes)} ---")

    result_json = result_to_json(result)
    if args.output_file is None:
        out_file = Path(args.nbs_file).with_suffix(".json")
    else:
        out_file = Path(args.output_file)
    with open(out_file, "w") as f:
        json.dump(result_json, f, indent=4)
