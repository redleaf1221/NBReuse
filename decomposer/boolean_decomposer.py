import torch.nn.functional as F
from torch import Tensor

from decomposer.decomposer_model import *
from typing import List, Tuple, Any, Optional, Dict
import math
import time


def encode_score_to_tensor(score: List[NoteEvent]) -> Tuple[torch.Tensor, List[Tuple[str, int]], int]:
    if not score:
        return torch.zeros((1, 0, 0)), [], 0

    max_t = max(n.tick for n in score)
    total_ticks = max_t + 1

    # 提取独立的 (instrument, key) 作为黑箱通道
    channels = sorted(list(set((n.instrument, n.key) for n in score)))
    c_map = {ch: i for i, ch in enumerate(channels)}
    C = len(channels)
    T = total_ticks

    M = torch.zeros((1, C, T), dtype=torch.float32)
    for n in score:
        c = c_map[(n.instrument, n.key)]
        M[0, c, n.tick] = 1.0

    return M, channels, total_ticks


def decode_tensor_to_score(tensor: torch.Tensor, channels: List[Tuple[str, int]], base_tick: int = 0) -> List[NoteEvent]:
    notes = []
    indices = torch.nonzero(tensor > 0.5, as_tuple=False)
    for idx in indices:
        c, t = idx[0].item(), idx[1].item()
        inst, key = channels[c]
        notes.append(NoteEvent(
            tick=int(t + base_tick),
            instrument=inst,
            key=key
        ))
    return sorted(notes, key=lambda n: (n.tick, n.instrument, n.key))


# 赤石了我去,torch.compile怎么这么慢
@torch.jit.script
def gpu_refractory_scan(effective_scatters: torch.Tensor, min_gap: int) -> torch.Tensor:
    """
    使用 JIT 编译的 C++ 级因果扫描，完美且极速地解决红石冷却间隔 (Min-Gap)
    """
    B, T = effective_scatters.shape
    S = torch.zeros_like(effective_scatters, dtype=torch.float32)
    # 初始化上一次触发时间为负数
    last_t = torch.full((B,), -min_gap, dtype=torch.long, device=effective_scatters.device)

    for t in range(T):
        # 严格判断：原谱允许触发 & 距离上次触发超过 min_gap
        can_fire = effective_scatters[:, t] & ((t - last_t) >= min_gap)
        S[:, t] = can_fire.to(torch.float32)
        # 高效张量原地更新：只有成功触发的 batch 才更新 last_t
        last_t[can_fire] = t

    return S


class GpuBooleanScoreDecomposer:
    def __init__(
            self,
            min_kernel_len: int,
            min_gap: int,
            score_factors: ScoreFactor,
            cyclic: bool,
            beam_width: int,
            verbose: bool,
            batch_size: int,
            device: Optional[str] = None
    ):
        self.min_kernel_len = min_kernel_len
        self.min_gap = min_gap
        self.score_factors = score_factors
        self.cyclic = cyclic
        self.beam_width = beam_width
        self.verbose = verbose
        self.batch_size = batch_size
        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    @torch.inference_mode()
    def _mine_candidate_kernels_gpu(self, M: torch.Tensor) -> List[torch.Tensor]:
        """
        优雅的 MIR (音乐信息检索) 提取法：
        只提取自相关平移后的【最大交集】，不作任何多余的 O(N^2) 内部切片。
        彻底根除候选爆炸。
        """
        _, C, T = M.shape

        # 1. 挖掘全局平移等价类
        n_fft = 2 ** math.ceil(math.log2(2 * T if not self.cyclic else T))
        f_M = torch.fft.rfft(M, n=n_fft, dim=-1)
        power = (f_M.conj() * f_M).sum(dim=1, keepdim=True)
        autocorr = torch.fft.irfft(power, n=n_fft, dim=-1)[0, 0, :T]
        autocorr[0] = 0

        # 只要存在至少能省下 min_kernel_len 个音符的平移关系，我们就提取它
        valid_lags = torch.where(autocorr >= self.min_kernel_len)[0]

        if len(valid_lags) > 512:
            _, top_indices = torch.topk(autocorr[valid_lags], k=512)
            valid_lags = valid_lags[top_indices]

        unique_slices = []
        seen_signatures = set()
        max_actual_len = 0

        # 2. 纯代数提取：全张量化高阶自同构 (无显存同步断点)
        for lag in valid_lags.cpu().tolist():
            max_steps = min(64, T // lag if not self.cyclic else 64)
            if max_steps < 1:
                continue

            # 构造平移步长矩阵 [max_steps]
            shifts = lag * torch.arange(1, max_steps + 1, device=self.device)

            # 利用高级索引和向量化 roll 一次性生成所有阶的偏移张量 [max_steps, C, T]
            if self.cyclic:
                # 循环模式：使用高级取模索引
                idx = (torch.arange(T, device=self.device).unsqueeze(0) - shifts.unsqueeze(1)) % T
                M_shifted_batch = M[0][:, idx].permute(1, 0, 2)
            else:
                # 线性模式：构造遮罩
                idx = torch.arange(T, device=self.device).unsqueeze(0) - shifts.unsqueeze(1)
                valid_mask = (idx >= 0).unsqueeze(1)
                idx_clamped = torch.clamp(idx, min=0)
                M_shifted_batch = M[0][:, idx_clamped].permute(1, 0, 2) * valid_mask

            # 累积逻辑与 (Cumulative Logical AND) 计算所有阶的前缀交集 [max_steps, C, T]
            M_expanded = M.expand(max_steps, C, T)
            K_all_steps = M_expanded * M_shifted_batch

            # torch.cumprod 实现前缀布尔交集
            K_all_steps = K_all_steps.cumprod(dim=0)

            # 批量统计剩余音符数，无须 .item()
            K_sums = K_all_steps.sum(dim=(1, 2))
            valid_step_mask = (K_sums >= self.min_kernel_len)

            valid_indices = torch.where(valid_step_mask)[0]
            if len(valid_indices) == 0:
                continue

            # 统一提取有效阶数并去重
            valid_K = K_all_steps[valid_indices]
            for K_current in valid_K:
                nz = K_current.nonzero(as_tuple=False).tolist()
                sig = tuple((c, t) for c, t in nz)  # (c, t) 签名

                if sig not in seen_signatures:
                    seen_signatures.add(sig)

                    active_cols = torch.where(K_current.sum(dim=0) > 0)[0]
                    first_col, last_col = active_cols[0].item(), active_cols[-1].item()
                    unique_slices.append(K_current[:, first_col: last_col + 1])

        if not unique_slices:
            return []

        # 5. 分块打包
        unique_slices.sort(key=lambda k: k.shape[-1])

        W_chunks = []
        for i in range(0, len(unique_slices), self.batch_size):
            chunk = unique_slices[i: i + self.batch_size]
            max_len_in_chunk = chunk[-1].shape[-1]
            padded_chunk = [
                F.pad(k, (0, max_len_in_chunk - k.shape[-1]))
                for k in chunk
            ]
            W_chunks.append(torch.stack(padded_chunk, dim=0))

        return W_chunks

    @torch.inference_mode()
    def _gpu_batch_evaluate_and_prune(
            self,
            W: torch.Tensor,  # [B, C, L]
            M_inv: torch.Tensor,  # [1, C, T]
            R: torch.Tensor,  # [1, C, T]
            T: int
    ) -> Optional[tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]]:
        """
        100% 纯 GPU 算子：禁区卷积 + 脉冲抑制 + 支撑集动态剪枝 + 转置卷积展开
        """
        B, C, L = W.shape
        if B == 0:
            return None

        # 1. 批量 GPU 补集卷积：判定所有候选在全时间轴的零错音触发点 [B, T]
        pad_mode = 'circular' if self.cyclic else 'constant'
        pad_val = 0.0 if self.cyclic else 1.0
        M_inv_padded = F.pad(M_inv, (0, L - 1), mode=pad_mode, value=pad_val)

        F_forbidden = F.conv1d(M_inv_padded, W)  # [1, B, T]
        valid_scatters = (F_forbidden[0] < 1e-3)  # [B, T] bool

        # 2. 批量 GPU 残差响应：寻找能打中当前残差的有效点
        R_padded = F.pad(R, (0, L - 1), mode=pad_mode, value=0.0)
        R_gains = F.conv1d(R_padded, W)  # [1, B, T]
        effective_scatters = valid_scatters & (R_gains[0] > 0.5)

        # 3. GPU 并行 Min-Gap 脉冲抑制 (C++ JIT 编译的完美因果序列)
        S = gpu_refractory_scan(effective_scatters, self.min_gap)

        scatter_counts = S.sum(dim=-1)  # [B]
        valid_b = scatter_counts >= 2.0

        # 4. 【黑箱投影剪枝】GPU 批量支撑集反投影 (Support Pruning)
        # 剔除在残差 R 中贡献为 0 的死重音符盒
        K_eff = torch.zeros_like(W)
        # TODO:优化性能
        for tau in range(L):
            if not self.cyclic:
                valid_len = T - tau
                hit = (R[:, :, tau:] * S.unsqueeze(1)[:, :, :valid_len]).sum(dim=-1)  # [B, C]
            else:
                R_rolled = torch.roll(R, shifts=-tau, dims=-1)
                hit = (R_rolled * S.unsqueeze(1)).sum(dim=-1)  # [B, C]
            K_eff[:, :, tau] = W[:, :, tau] * (hit > 0).float()

        K_sizes = K_eff.sum(dim=(-2, -1))  # [B]

        # 5. GPU 批量转置卷积：展开所有剪枝后 Kernel 的真实覆盖矩阵 [B, C, T]
        cov_raw = F.conv_transpose1d(S.unsqueeze(0), K_eff, groups=B)  # [1, B*C, T+L-1]
        cov_reshaped = cov_raw.view(B, C, -1)[:, :, :T].clone()
        if self.cyclic:
            cov_overflow = cov_raw.view(B, C, -1)[:, :, T:]
            if cov_overflow.shape[-1] > 0:
                cov_reshaped[:, :, :cov_overflow.shape[-1]] += cov_overflow

        P_cov = (cov_reshaped > 0.5).float()  # [B, C, T]

        # 6. GPU 批量精确收益与密度计算
        actual_covered = (P_cov * R).sum(dim=(-2, -1))  # [B]

        # 6.1 计算 Kernel 实际跨度 (L_k)
        k_active = (K_eff.sum(dim=1) > 0)  # [B, L]
        k_idx = torch.arange(L, device=self.device, dtype=torch.float32).unsqueeze(0).expand(B, L)
        k_first = torch.where(k_active, k_idx, 1e9).min(dim=1)[0]
        k_last = torch.where(k_active, k_idx, -1.0).max(dim=1)[0]
        K_span = torch.clamp(k_last - k_first + 1, min=0.0)  # [B]

        # 6.2 计算 Scatter 实际跨度 (S_span = max(S) - min(S))
        s_active = (S > 0.5)  # [B, T]
        s_idx = torch.arange(T, device=self.device, dtype=torch.float32).unsqueeze(0).expand(B, T)
        s_first = torch.where(s_active, s_idx, 1e9).min(dim=1)[0]
        s_last = torch.where(s_active, s_idx, -1.0).max(dim=1)[0]
        S_span = torch.clamp(s_last - s_first, min=0.0)  # [B]

        # 6.3 载入硬件造价权重
        fac = self.score_factors
        # 正收益：相当于如果没有这个图层，这些音符全放在残差里，需要耗费的音符盒数
        gross_profit = actual_covered * fac.noteblock_factor
        # 负开销：单独建造这个复用图层所需要的物理代价
        cost_kernel = (K_sizes * fac.noteblock_factor) + (K_span * fac.kernel_delay_factor)
        cost_scatter = (scatter_counts * fac.scatter_tap_factor) + (S_span * fac.scatter_delay_factor)
        cost_layer = fac.layer_factor

        # 终极物理评分：净节省造价 (Net Hardware Profit)
        scores = gross_profit - cost_kernel - cost_scatter - cost_layer
        # 计算传统意义上的纯音符盒节省 (用于输出日志展示)
        net_saved_notes = actual_covered - K_sizes  # [B]

        # 屏蔽无效候选
        invalid_mask = (~valid_b) | (K_sizes < self.min_kernel_len) | (scores <= 0)
        scores[invalid_mask] = -1e9

        return scores, K_eff, S, P_cov, net_saved_notes, K_span, S_span

    @torch.inference_mode()
    def decompose(self, score: List[NoteEvent], max_layers: int = 32) -> DecompositionResult:
        start_time = time.time()
        M, channels, T = encode_score_to_tensor(score)
        M = M.to(self.device)
        C = len(channels)
        total_notes = int(M.sum().item())
        M_inv = 1.0 - M

        if self.verbose:
            print(f"\n=== [开始 GPU 分解] 原谱总音符: {total_notes} | 时间跨度: {T} Ticks | 事件通道数: {C} ===")

        if self.verbose:
            print("挖掘候选池...")

        W_chunks = self._mine_candidate_kernels_gpu(M)

        if self.verbose:
            total_cands = sum(w.shape[0] for w in W_chunks)
            print(f"-> GPU 候选池挖掘完成，共生成 {total_cands} 个去重原型，自适应划分为 {len(W_chunks)} 个并行 Batch")

        if not W_chunks:
            return DecompositionResult([], score, total_notes, total_notes, 0.0, 0.0)

        beam = [GpuBeamPath(R=M.clone(), layers=[], total_saved=0, rank_score=0.0)]
        if self.verbose:
            print("束搜索...")
        for layer_idx in range(max_layers):
            if self.verbose:
                print(f"\n--- [Round {layer_idx + 1}] 当前 Beam 状态数: {len(beam)} ---")

            next_beam_candidates = []
            made_progress = False

            # 优化
            for path_idx, path in enumerate(beam):
                current_rem = int(path.R.sum().item())
                if current_rem == 0:
                    next_beam_candidates.append(path)
                    continue

                # 2. 遍历评估所有分块，汇总所有局部的最优候选
                all_local_candidates = []
                for W_batch in W_chunks:
                    eval_res = self._gpu_batch_evaluate_and_prune(W_batch, M_inv, path.R, T)
                    if eval_res is None:
                        continue

                    scores, K_eff, S, P_cov, net_saved_t, K_span_t, S_span_t = eval_res

                    top_k_num = min(self.beam_width * 4, scores.shape[0])
                    top_scores, top_indices = torch.topk(scores, k=top_k_num)

                    for score_val, idx in zip(top_scores, top_indices):
                        if score_val.item() <= 0:
                            continue
                        idx = idx.item()

                        # 仅将每个 Batch 中真正的 Top 优胜者拉回 CPU，
                        # 瞬间让庞大的显存垃圾得以被 PyTorch 回收释放。
                        all_local_candidates.append({
                            'score': score_val.item(),
                            'K_eff': K_eff[idx].cpu(),
                            'S': S[idx].cpu(),
                            'P_cov': P_cov[idx].cpu(),
                            'net_saved': int(net_saved_t[idx].item()),
                            'k_span': int(K_span_t[idx].item()),
                            's_span': int(S_span_t[idx].item())
                        })

                if not all_local_candidates:
                    next_beam_candidates.append(path)
                    continue

                # 3. 全局合并大排序，选拔最终的优胜者进入 Beam
                all_local_candidates.sort(key=lambda x: x['score'], reverse=True)
                global_top_cands = all_local_candidates[:self.beam_width * 4]

                if self.verbose and path_idx == 0:
                    print(f"  [Path 0 评估 (剩余音符: {current_rem})] GPU 评估 Top 候选:")

                has_valid_expansion = False
                seen_expansions = set()
                rank_display = 0

                for cand in global_top_cands:
                    # 1. 直接使用纯 CPU 张量进行 Hash 和索引操作，彻底消灭 PCIe 同步阻塞！
                    k_cpu = cand['K_eff']  # 已经是 CPU tensor
                    s_cpu = cand['S']  # 已经是 CPU tensor
                    cov_cpu = cand['P_cov']

                    exp_sig = hash((
                        tuple(k_cpu.nonzero(as_tuple=False).flatten().tolist()),
                        tuple(s_cpu.nonzero(as_tuple=False).flatten().tolist())
                    ))

                    if exp_sig in seen_expansions:
                        continue
                    seen_expansions.add(exp_sig)

                    has_valid_expansion = True
                    made_progress = True

                    # 2. 仅将覆盖矩阵丢回 GPU 用于残差布尔更新，这是唯一需要 GPU 算力的地方
                    best_cov_gpu = cov_cpu.to(self.device)
                    new_R = (path.R * (1.0 - best_cov_gpu.unsqueeze(0))).float()

                    k_size = int(k_cpu.sum().item())
                    net_saved = cand['net_saved']
                    score_scalar = cand['score']

                    # 3. 所有的切片和解算都在 CPU 上极速完成
                    active_cols = torch.where(k_cpu.sum(dim=0) > 0)[0]
                    first_col, last_col = active_cols[0].item(), active_cols[-1].item()
                    trimmed_k = k_cpu[:, first_col: last_col + 1]

                    scatter_ticks = torch.where(s_cpu > 0.5)[0].tolist()
                    final_scatters = [s + first_col for s in scatter_ticks]

                    # 解码操作在纯 CPU 环境下瞬间完成
                    k_notes = decode_tensor_to_score(trimmed_k, channels)

                    if self.verbose and path_idx == 0 and rank_display < 5:
                        print(
                            f"    - Cand #{rank_display + 1}: 盒数={k_size}(跨度={cand['k_span']}t) | "
                            f"触发={len(final_scatters)}次(跨度={cand['s_span']}t) |"
                            f" 净省音符={net_saved} | Score={score_scalar:.1f}"
                        )

                    rank_display += 1

                    new_layer = DecompositionLayer(
                        kernel_notes=k_notes,
                        scatter_ticks=final_scatters,
                        noteblocks_saved=net_saved,
                        kernel_duration=trimmed_k.shape[-1],
                        score=score_scalar
                    )

                    next_beam_candidates.append(GpuBeamPath(
                        R=new_R,
                        layers=path.layers + [new_layer],
                        total_saved=path.total_saved + net_saved,
                        rank_score=path.rank_score + score_scalar
                    ))

                # 死胡同保留（供最后残差评估用）
                if not has_valid_expansion:
                    next_beam_candidates.append(path)

            # 【修复1核心】如果整个 Beam 的所有路径都找不到任何新扩展，说明彻底榨干了，直接结束搜索
            if not made_progress:
                if self.verbose:
                    print("-> 无法提取更多正收益特征，搜索收敛。")
                break

            # 【修复2b：优胜劣汰】防止产生重复的残差状态
            best_for_R = {}
            for p in next_beam_candidates:
                r_sig = hash(tuple(p.R.nonzero(as_tuple=False).flatten().tolist()))
                # 相同残差状态下，只保留 rank_score（历史轨迹效率）最高的那条路径！
                if r_sig not in best_for_R or p.rank_score > best_for_R[r_sig].rank_score:
                    best_for_R[r_sig] = p

            unique_candidates = list(best_for_R.values())
            unique_candidates.sort(key=lambda p: (p.rank_score, p.total_saved), reverse=True)
            beam = unique_candidates[:self.beam_width]

            if self.verbose:
                best = beam[0]
                print(
                    f"  => Round {layer_idx + 1} 选定最佳路径: 累计节省={best.total_saved} 盒 | 剩余残差音符={int(best.R.sum().item())} 个")

            if all(p.R.sum().item() == 0 for p in beam):
                if self.verbose:
                    print("-> 所有残差音符已被覆盖。")
                break

        best_path = beam[0]
        residual_notes = decode_tensor_to_score(best_path.R[0], channels)

        kernel_blocks = sum(len(l.kernel_notes) for l in best_path.layers)
        total_reconstructed_blocks = kernel_blocks + len(residual_notes)
        compression_ratio = 1.0 - (total_reconstructed_blocks / max(1, total_notes))
        elapsed_ms = (time.time() - start_time) * 1000.0

        return DecompositionResult(
            layers=best_path.layers,
            residual_notes=residual_notes,
            total_original_notes=total_notes,
            total_reconstructed_noteblocks=total_reconstructed_blocks,
            compression_ratio=compression_ratio,
            time_elapsed_ms=elapsed_ms
        )