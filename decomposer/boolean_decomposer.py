import torch.nn.functional as F
from torch import Tensor
import triton
import triton.language as tl

from decomposer.decomposer_model import *
from typing import List, Tuple, Optional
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


@triton.jit
def _triton_refractory_scan(
        scatters_ptr, out_ptr,
        min_gap: tl.constexpr, T: tl.constexpr,
        stride_batch: tl.constexpr
):
    pid = tl.program_id(axis=0)
    row_start = pid * stride_batch

    last_t = -min_gap
    for t in range(T):
        # 逐个读取时间步
        val = tl.load(scatters_ptr + row_start + t)
        if val and (t - last_t >= min_gap):
            tl.store(out_ptr + row_start + t, 1.0)
            last_t = t
        else:
            tl.store(out_ptr + row_start + t, 0.0)


def gpu_refractory_scan(effective_scatters: torch.Tensor, min_gap: int) -> torch.Tensor:
    B, T = effective_scatters.shape
    # 转换为 int8/bool 提高显存吞吐
    S = torch.zeros_like(effective_scatters, dtype=torch.float32)

    # 启动 1D 网格，B 个 Block 并行处理所有 Batch
    # 这比 PyTorch 内部循环快成百上千倍
    grid = (B,)
    _triton_refractory_scan[grid](
        effective_scatters, S,
        min_gap, T, effective_scatters.stride(0)
    )
    return S


class GpuBooleanScoreDecomposer:
    def __init__(
            self,
            min_kernel_len: int,
            min_gap: int,
            score_factors: ScoreFactor,
            cyclic: bool,
            beam_width: int,
            beam_extend: int,
            verbose: bool,
            batch_size: int,
            chunk_size: int,
            device: Optional[str] = None
    ):
        self.min_kernel_len = min_kernel_len
        self.min_gap = min_gap
        self.score_factors = score_factors
        self.cyclic = cyclic
        self.beam_width = beam_width
        self.beam_extend = beam_extend
        self.verbose = verbose
        self.batch_size = batch_size
        self.chunk_size = chunk_size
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

        # if len(valid_lags) > 512:
        #     _, top_indices = torch.topk(autocorr[valid_lags], k=512)
        #     valid_lags = valid_lags[top_indices]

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

            # 累积逻辑与计算... 原代码是 M_expanded * M_shifted_batch 生成 float32，极度消耗显存
            # 修改为 bool 运算，并用内置的 cummin 完美替代 cumprod

            # 使用布尔值操作：降低75%的显存开销，并提升L1 Cache命中率
            M_bool = M.bool()
            M_shifted_batch_bool = M_shifted_batch.bool()

            K_all_steps_bool = M_bool.expand(max_steps, C, T) & M_shifted_batch_bool

            # torch.cummin 在 bool 上天然等价于累积逻辑与 (Cumulative AND) 且有底层 C++ 极速优化
            K_all_steps = K_all_steps_bool.cummin(dim=0)[0].float()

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
    def _gpu_vectorized_beam_evaluate(
            self,
            W: torch.Tensor,  # [B_W, C, L]
            M_inv: torch.Tensor,  # [1, C, T]
            R_beam: torch.Tensor,  # [N_B, C, T]
            T: int
    ) -> Optional[Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]]:
        N_B = R_beam.shape[0]
        B_W, C, L = W.shape
        if B_W == 0 or N_B == 0:
            return None

        pad_mode = 'circular' if self.cyclic else 'constant'
        pad_val = 0.0 if self.cyclic else 1.0

        M_inv_padded = F.pad(M_inv, (0, L - 1), mode=pad_mode, value=pad_val)
        F_forbidden = F.conv1d(M_inv_padded, W)  # [1, B_W, T]
        valid_scatters = (F_forbidden[0] < 1e-3)  # [B_W, T]
        del M_inv_padded, F_forbidden  # 立即释放

        scores_out, n_idx_out, K_eff_out, S_out = [], [], [], []
        P_cov_out, net_saved_out, k_span_out, s_span_out = [], [], [], []

        fac = self.score_factors
        k_idx = torch.arange(L, device=self.device, dtype=torch.float32).view(1, L).expand(B_W, L)
        s_idx = torch.arange(T, device=self.device, dtype=torch.float32).view(1, T).expand(B_W, T)

        # 核心：既保显存，又保证 100% 零质量损失
        for n in range(N_B):
            R_n = R_beam[n:n + 1]
            R_n_padded = F.pad(R_n, (0, L - 1), mode=pad_mode, value=0.0)
            R_gains = F.conv1d(R_n_padded, W)
            eff_s_n = valid_scatters & (R_gains[0] > 0.5)

            S_n = gpu_refractory_scan(eff_s_n, self.min_gap)  # [B_W, T]
            scatter_counts = S_n.sum(dim=-1)

            del R_n_padded, R_gains, eff_s_n

            if not (scatter_counts >= 2.0).any():
                continue

            if not self.cyclic:
                R_pad = F.pad(R_n, (0, L - 1), value=0.0)
            else:
                R_pad = torch.cat([R_n, R_n[:, :, :L - 1]], dim=-1)

            R_for_conv = R_pad[0].unsqueeze(1)  # [C, 1, T+L-1]

            # 暂存当前 Parent Beam 下所有 Chunk 的有效候选
            n_scores, n_K_eff, n_S, n_P_cov, n_net_saved, n_k_span, n_s_span = [], [], [], [], [], [], []

            # 1. 微批次分块卷积（时间换空间，显存严格受控）
            for start_b in range(0, B_W, self.chunk_size):
                end_b = min(start_b + self.chunk_size, B_W)
                curr_B = end_b - start_b

                valid_b_chunk = scatter_counts[start_b:end_b] >= 2.0
                if not valid_b_chunk.any():
                    continue

                S_n_chunk = S_n[start_b:end_b]
                W_chunk = W[start_b:end_b]
                k_idx_chunk = k_idx[start_b:end_b]
                s_idx_chunk = s_idx[start_b:end_b]
                scatter_counts_chunk = scatter_counts[start_b:end_b]

                S_for_conv = S_n_chunk.unsqueeze(1)
                hit_conv = F.conv1d(R_for_conv, S_for_conv)
                hit = hit_conv.permute(1, 0, 2)

                K_eff_n = W_chunk * (hit > 0).float()
                K_sizes_n = K_eff_n.sum(dim=(-2, -1))

                S_for_transpose = S_n_chunk.unsqueeze(1).view(1, curr_B, T)
                cov_raw = F.conv_transpose1d(S_for_transpose, K_eff_n, groups=curr_B)

                cov_reshaped = cov_raw.view(curr_B, C, -1)[:, :, :T].clone()
                if self.cyclic:
                    cov_overflow = cov_raw.view(curr_B, C, -1)[:, :, T:]
                    if cov_overflow.shape[-1] > 0:
                        cov_reshaped[:, :, :cov_overflow.shape[-1]] += cov_overflow
                P_cov_n = (cov_reshaped > 0.5).float()

                del cov_raw, hit_conv, hit

                actual_covered = (P_cov_n * R_n[0]).sum(dim=(-2, -1))

                k_active = (K_eff_n.sum(dim=1) > 0)
                k_first = torch.where(k_active, k_idx_chunk, 1e9).min(dim=1)[0]
                k_last = torch.where(k_active, k_idx_chunk, -1.0).max(dim=1)[0]
                K_span = torch.clamp(k_last - k_first + 1, min=0.0)

                s_active = (S_n_chunk > 0.5)
                s_first = torch.where(s_active, s_idx_chunk, 1e9).min(dim=1)[0]
                s_last = torch.where(s_active, s_idx_chunk, -1.0).max(dim=1)[0]
                S_span = torch.clamp(s_last - s_first, min=0.0)

                gross_profit = actual_covered * fac.noteblock_factor
                cost_kernel = (K_sizes_n * fac.noteblock_factor) + (K_span * fac.kernel_delay_factor)
                cost_scatter = (scatter_counts_chunk * fac.scatter_tap_factor) + (S_span * fac.scatter_delay_factor)
                cost_layer = fac.layer_factor

                scores_n = gross_profit - cost_kernel - cost_scatter - cost_layer
                net_saved_n = actual_covered - K_sizes_n

                # 只保留正收益项
                valid_mask = (valid_b_chunk) & (K_sizes_n >= self.min_kernel_len) & (scores_n > 0)
                valid_local_idx = torch.where(valid_mask)[0]

                if len(valid_local_idx) > 0:
                    n_scores.append(scores_n[valid_local_idx])
                    n_K_eff.append(K_eff_n[valid_local_idx])
                    n_S.append(S_n_chunk[valid_local_idx])
                    n_P_cov.append(P_cov_n[valid_local_idx])
                    n_net_saved.append(net_saved_n[valid_local_idx])
                    n_k_span.append(K_span[valid_local_idx])
                    n_s_span.append(S_span[valid_local_idx])

            del R_pad, R_for_conv, S_n

            # 2. 【关键】：在收集齐该 Beam 的所有 Chunk 结果后，统一做 Top-K（保证绝对零质量损失）
            if len(n_scores) > 0:
                all_n_scores = torch.cat(n_scores)
                all_n_K_eff = torch.cat(n_K_eff)
                all_n_S = torch.cat(n_S)
                all_n_P_cov = torch.cat(n_P_cov)
                all_n_net_saved = torch.cat(n_net_saved)
                all_n_k_span = torch.cat(n_k_span)
                all_n_s_span = torch.cat(n_s_span)

                k_val = min(self.beam_extend, all_n_scores.shape[0])
                _, top_k_indices = torch.topk(all_n_scores, k=k_val)

                scores_out.append(all_n_scores[top_k_indices])
                n_idx_out.append(torch.full((k_val,), n, device=self.device))
                K_eff_out.append(all_n_K_eff[top_k_indices])
                S_out.append(all_n_S[top_k_indices])
                P_cov_out.append(all_n_P_cov[top_k_indices])
                net_saved_out.append(all_n_net_saved[top_k_indices])
                k_span_out.append(all_n_k_span[top_k_indices])
                s_span_out.append(all_n_s_span[top_k_indices])

        if not scores_out:
            return None

        return (
            torch.cat(scores_out),
            torch.cat(n_idx_out),
            torch.cat(K_eff_out),
            torch.cat(S_out),
            torch.cat(P_cov_out),
            torch.cat(net_saved_out),
            torch.cat(k_span_out),
            torch.cat(s_span_out)
        )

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

            completed_beam = [p for p in beam if int(p.R.sum().item()) == 0]
            valid_beam = [p for p in beam if int(p.R.sum().item()) > 0]
            next_beam_candidates.extend(completed_beam)

            if not valid_beam:
                break

            # 1. 堆叠残差 [N_B, C, T]
            R_beam = torch.cat([p.R for p in valid_beam], dim=0)

            gpu_scores_list = []
            gpu_parent_idx_list = []
            gpu_k_eff_list = []
            gpu_s_list = []
            gpu_p_cov_list = []
            gpu_net_saved_list = []
            gpu_k_span_list = []
            gpu_s_span_list = []

            # 2. 全 Beam 批量评估所有 Kernel 分块
            for W_batch in W_chunks:
                eval_res = self._gpu_vectorized_beam_evaluate(W_batch, M_inv, R_beam, T)
                if eval_res is None:
                    continue

                # 现在的返回项已经是一维紧凑状态
                scores, n_indices, K_eff, S, P_cov, net_saved, K_span, S_span = eval_res

                # 记录有效候选
                for i in range(scores.shape[0]):
                    gpu_scores_list.append(scores[i])
                    gpu_parent_idx_list.append(n_indices[i].item())
                    gpu_k_eff_list.append(K_eff[i])
                    gpu_s_list.append(S[i])
                    gpu_p_cov_list.append(P_cov[i])
                    gpu_net_saved_list.append(int(net_saved[i].item()))
                    gpu_k_span_list.append(int(K_span[i].item()))
                    gpu_s_span_list.append(int(S_span[i].item()))

            if not gpu_scores_list:
                next_beam_candidates.extend(valid_beam)
            else:
                # 3. 全局 Top-K 选拔
                all_scores = torch.stack(gpu_scores_list)
                k_final = min(self.beam_width * self.beam_extend, all_scores.shape[0])
                final_top_scores, final_top_indices = torch.topk(all_scores, k=k_final)

                final_indices_list = final_top_indices.cpu().tolist()
                final_scores_list = final_top_scores.cpu().tolist()

                seen_expansions = set()
                rank_display = 0

                for cand_idx, score_scalar in zip(final_indices_list, final_scores_list):
                    parent_idx = int(gpu_parent_idx_list[cand_idx])
                    parent_path = valid_beam[parent_idx]

                    k_gpu = gpu_k_eff_list[cand_idx]
                    s_gpu = gpu_s_list[cand_idx]
                    cov_gpu = gpu_p_cov_list[cand_idx]

                    k_cpu = k_gpu.cpu()
                    s_cpu = s_gpu.cpu()
                    net_saved = gpu_net_saved_list[cand_idx]
                    k_span = gpu_k_span_list[cand_idx]
                    s_span = gpu_s_span_list[cand_idx]

                    # 修复：保证 tuple 内部都是可哈希类型
                    k_sig = tuple(k_cpu.nonzero(as_tuple=False).flatten().tolist())
                    s_sig = tuple(s_cpu.nonzero(as_tuple=False).flatten().tolist())
                    exp_sig = hash((parent_idx, k_sig, s_sig))

                    if exp_sig in seen_expansions:
                        continue
                    seen_expansions.add(exp_sig)
                    made_progress = True

                    # 4. 原地更新残差
                    # 仅在需要转回残差计算时转为 float
                    best_cov_gpu = cov_gpu.to(self.device).float()
                    new_R = (parent_path.R * (1.0 - best_cov_gpu.unsqueeze(0))).float()

                    # 5. 音符盒剪裁与还原
                    # k_cpu 是 bool，sum 之前转 float 或 long
                    k_size = int(k_cpu.sum().item())
                    active_cols = torch.where(k_cpu.sum(dim=0) > 0)[0]
                    first_col, last_col = active_cols[0].item(), active_cols[-1].item()
                    trimmed_k = k_cpu[:, first_col: last_col + 1]

                    scatter_ticks = torch.where(s_cpu > 0.5)[0].tolist()
                    final_scatters = [s + first_col for s in scatter_ticks]
                    k_notes = decode_tensor_to_score(trimmed_k, channels)

                    # 只要是全局 Top 5 候选就打印（显示它来自哪条 Path）
                    if self.verbose and rank_display < 5:
                        print(
                            f"    - Cand #{rank_display + 1} (From Path {parent_idx}): 盒数={k_size}(跨度={k_span}t) | "
                            f"触发={len(final_scatters)}次(跨度={s_span}t) | "
                            f"净省音符={net_saved} | Score={score_scalar:.1f}"
                        )
                        rank_display += 1

                    new_layer = DecompositionLayer(
                        kernel_notes=k_notes,
                        scatter_ticks=final_scatters,
                        noteblocks_saved=net_saved,
                        kernel_duration=k_span,
                        scatter_duration=s_span,
                        score=score_scalar
                    )

                    next_beam_candidates.append(GpuBeamPath(
                        R=new_R,
                        layers=parent_path.layers + [new_layer],
                        total_saved=parent_path.total_saved + net_saved,
                        rank_score=parent_path.rank_score + score_scalar
                    ))

            if not made_progress:
                if self.verbose:
                    print("-> 无法提取更多正收益特征，搜索收敛。")
                break

            # 6. Beam 去重
            best_for_R = {}
            for p in next_beam_candidates:
                r_sig = hash(tuple(p.R.nonzero(as_tuple=False).flatten().cpu().tolist()))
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

            torch.cuda.empty_cache()

        # 7. 结算还原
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