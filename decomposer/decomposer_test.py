from decomposer import GpuBooleanScoreDecomposer, ScoreFactor
from model import NoteEvent
from typing import List

if __name__ == "__main__":
    test_score: List[NoteEvent] = []

    # 1. 伴奏鼓点: 8 次循环 (key 用 NBS 常用的整数表示)
    for t in range(0, 64, 8):
        test_score.append(NoteEvent(tick=t, instrument="bassdrum", key=6))
        test_score.append(NoteEvent(tick=t + 4, instrument="snare", key=11))

    # 2. 琶音旋律: 4 次循环
    for base_t in [0, 16, 32, 48]:
        test_score.append(NoteEvent(tick=base_t + 0, instrument="harp", key=12)) # C4
        test_score.append(NoteEvent(tick=base_t + 2, instrument="harp", key=16)) # E4
        test_score.append(NoteEvent(tick=base_t + 4, instrument="harp", key=19)) # G4
        test_score.append(NoteEvent(tick=base_t + 6, instrument="harp", key=23)) # B4

    # 3. 残差散音
    test_score.append(NoteEvent(tick=15, instrument="flute", key=21))
    test_score.append(NoteEvent(tick=45, instrument="bell", key=17))

    # 去重
    test_score = sorted(list(set(test_score)))

    fac = ScoreFactor(
        noteblock_factor=1.0,
        kernel_delay_factor=0.1,
        scatter_delay_factor=0.1,
        scatter_tap_factor=0.2,
        layer_factor=10.0
    )
    decomposer = GpuBooleanScoreDecomposer(
        min_kernel_len=2,
        min_gap=4,
        score_factors=fac,
        cyclic=False,
        beam_width=64,
        verbose=True,
        batch_size=512,
        device="cuda"
    )

    result = decomposer.decompose(test_score)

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
