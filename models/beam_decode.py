#! /usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in

# Third-Party
import torch
from einops import rearrange, repeat

# Self-defined
from datasets import const

@torch.no_grad()
def batch_beam_decoder(
    m_transformer,
    memory,
    memory_lens,
    beam_size : int = 4,
    max_seq_len : int = 48,
    temporature : float = 1.0,
):
    """
    batch_beam_decoder 批量化束搜索
    """

    device = memory.device
    bsz, mem_seqlen, emb_size = memory.shape

    # 推理的最长长度不能超过输入的序列长度
    max_seq_len = min(mem_seqlen, max_seq_len)

    # [B, K, T]
    # 记录预测的结果，每一个sample保存K个句子
    pred_buffer = torch.full(
        (bsz, 1, 1),
        fill_value=const.BOS,
        dtype=torch.long,
        device=device)
    # 记录预测结果的得分，K个句子分别记录
    score_buffer = torch.full(
        (bsz, 1),
        fill_value=0.,
        dtype=torch.float,
        device=device)

    # 记录哪个batch的预测还没结束
    # True表示eos_buffer还没存满
    running_mask = torch.full(
        (bsz,),
        fill_value=True,
        dtype=torch.bool,
        device=device)

    # 保存达到EOS的序列和对应的得分,在最后输出之前还要排序一次
    # 遇到EOS的时候存入buffer和score,然后更新num
    eos_buffer = torch.full(
        (bsz, beam_size * 2, max_seq_len),
        fill_value=const.PAD,
        dtype=torch.long,
        device=device)

    eos_num = torch.full(
        (bsz,),
        fill_value=0,
        dtype=torch.int,
        device=device)

    eos_score = torch.full(
        (bsz, beam_size * 2),
        fill_value=float('-inf'),
        dtype=torch.float,
        device=device)

    ###### 初始迭代一次 ######
    init_embed = m_transformer.token_embed(
        rearrange(pred_buffer, "b k t -> (b k) t")
    )
    init_probs = m_transformer.decoding(
        tgt=init_embed,
        memory=memory, memory_lens=memory_lens
    )
    init_probs = m_transformer.head(init_probs[:, -1, :]).log_softmax(-1)

    # [B, K]
    init_scores, init_idx = init_probs.topk(k=beam_size, dim=-1)

    # [B, 1] -> [B, K]
    score_buffer = score_buffer.repeat(1, beam_size) + init_scores

    # [B, 1, 1] -> [B, K, 1] -> [B, K, 2]
    pred_buffer = torch.cat([
        # [B, 1, 1] -> [B, K, 1]
        pred_buffer.repeat(1, beam_size, 1),
        # [B, K] -> [B, K, 1]
        init_idx.unsqueeze(-1)
    ], dim=2)

    # print(pred_buffer)
    # print(score_buffer)
    ###### 开始后续迭代 #########
    for _ in range(1, max_seq_len):
        running_batch_indices = torch.where(running_mask)[0]

        # 确定当前还有几个序列没有结束
        running_num_batchs = len(running_batch_indices)
        if running_num_batchs < 1:
            break

        # 选择还没搜索结束的sample进行下一步搜索
        running_seq = rearrange(pred_buffer[running_mask], 'b k t -> (b k) t')
        # [BK, T, C]
        running_seq_embed = m_transformer.token_embed(running_seq)

        # 选择对应的sample的上下文进行计算
        running_memory = repeat(memory[running_mask],
                                "b t c -> (b k) t c", k=beam_size)

        # 选择对应sample的上下文mask
        running_memory_lens = repeat(memory_lens[running_mask],
                                  "b -> (b k)", k=beam_size)

        running_logits = m_transformer.decoding(
            tgt=running_seq_embed,
            memory=running_memory, memory_lens=running_memory_lens
        )

        # [BK, T, C]
        running_logits = m_transformer.head(running_logits)[:, -1, :]
        running_logits = running_logits / temporature
        running_probs = running_logits.log_softmax(dim=-1)

        running_buffer, running_score_buffer = select_beam_hyp(
            prefix=running_seq,
            next_word_prob=running_probs,
            scores=score_buffer[running_mask],
            beam_size=beam_size
        )

        score_buffer[running_mask] = running_score_buffer
        # print('score_buffer = ', score_buffer)
        # 末尾填充PAD token
        pred_buffer = torch.cat([
            pred_buffer,
            torch.full(
                (bsz, beam_size, 1),
                fill_value=const.PAD,
                dtype=pred_buffer.dtype,
                device=device)
        ], dim=2)
        # 对于产生新token的位置进行覆盖
        pred_buffer[running_mask] = running_buffer

        # print(pred_buffer[0])
        # print(score_buffer[0])

        # 开始处理EOS, [B, K, T]
        eos_locs = (pred_buffer == const.EOS)
        seqs_with_eos_mask = (eos_locs.sum(dim=2) > 0)

        # 检查每个batch的EOS情况
        for b_idx in running_batch_indices:
            # 当前sample存在一些序列达到EOS
            if seqs_with_eos_mask[b_idx].any():

                current_eos_seq_indices = torch.where(seqs_with_eos_mask[b_idx])[0]

                # 确认还有多少个空闲位置可以写入EOS
                slots_available = beam_size * 2 - eos_num[b_idx]
                num_to_copy = min(slots_available, len(current_eos_seq_indices))

                # 如果存在EOS序列也存在可以写入eos的空间
                if num_to_copy > 0:
                    indices_to_copy = current_eos_seq_indices[:num_to_copy]
                    sequences_to_copy = pred_buffer[b_idx, indices_to_copy]
                    scores_to_copy = score_buffer[b_idx, indices_to_copy]

                    # 确认检测到EOS之后需要padding的长度
                    current_pred_seq_len = sequences_to_copy.shape[1]
                    padding_needed = max_seq_len - current_pred_seq_len

                    if padding_needed > 0:
                        pad_tensor = torch.full(
                            (num_to_copy, padding_needed), fill_value=const.PAD,
                            dtype=sequences_to_copy.dtype, device=device)

                        sequences_to_copy_padded = torch.cat([
                            sequences_to_copy, pad_tensor
                        ], dim=1)
                    else:
                        sequences_to_copy_padded = sequences_to_copy[:, :max_seq_len]

                    # 为最终的打分添加length penalty
                    lp_value = (5 + current_pred_seq_len) ** 0.6 / 6 ** 0.6
                    scores_to_copy_with_lp = scores_to_copy - lp_value

                    # 确认eos seq写入的位置
                    start_idx = eos_num[b_idx]
                    end_idx = start_idx + num_to_copy

                    eos_buffer[b_idx, start_idx:end_idx] = sequences_to_copy_padded
                    eos_score[b_idx, start_idx:end_idx] = scores_to_copy_with_lp

                    eos_num[b_idx] += num_to_copy
                    score_buffer[b_idx, indices_to_copy] = float('-inf')

                    if eos_num[b_idx] >= beam_size * 2:
                        running_mask[b_idx] = False

        # 全部序列处理结束
        if not running_mask.sum():
            break

    # 为每一条sample的输出初始化空间
    final_pred_res = torch.full((bsz, max_seq_len), fill_value=const.PAD,
                                dtype=torch.long, device=device)
    final_seq_lens = torch.full((bsz,), fill_value=1,
                                dtype=torch.long, device=device)

    for b_idx in range(bsz):
        select_sequence = None
        select_score = float('-inf')

        # 如果存在EOS就从EOS里面找
        if eos_num[b_idx] > 0:
            #! 这边生成的eos score其实都是inf，最好是选择添加eos token之前的value
            valid_eos_score = eos_score[b_idx, :eos_num[b_idx]]
            best_eos_idx = valid_eos_score.argmax()

            select_sequence = eos_buffer[b_idx, best_eos_idx]
            select_score = valid_eos_score[best_eos_idx]

        current_pred_buffer_best_score = score_buffer[b_idx].max()
        if select_sequence is None or current_pred_buffer_best_score > select_score:
            best_pred_idx = score_buffer[b_idx].argmax()
            select_sequence = pred_buffer[b_idx, best_pred_idx]
            select_score = score_buffer[b_idx, best_pred_idx]

            current_len = select_sequence.shape[0]
            target_len = max_seq_len

            if current_len < target_len:
                pad_tensor = torch.full(
                    (target_len-current_len,),
                    fill_value=const.PAD,
                    dtype=select_sequence.dtype,
                    device=device)
                select_sequence = torch.cat([
                    select_sequence, pad_tensor
                ])
            elif current_len > target_len:
                select_sequence = select_sequence[:target_len]
        final_pred_res[b_idx] = select_sequence
    
    pred_max_len = final_pred_res.shape[1]
    eos_locs = (final_pred_res == const.EOS)

    lens_map = torch.arange(
        0, pred_max_len,
        device=device, dtype=torch.long
    ).unsqueeze(0).repeat(bsz, 1)
    seq_end_indices = lens_map.masked_fill(
        ~eos_locs, pred_max_len
    ).min(dim=1).values

    final_seq_lens = seq_end_indices + 1

    return final_pred_res, final_seq_lens

def select_beam_hyp(prefix, next_word_prob, scores, beam_size):
    """
    select_beam_hyp: select new hypotheisi from K**2 predict results
    
    Args:
        prefix: 之前的K个前缀
        next_word_prob: 下一个位置的预测结果
        scores: K个前缀的得分
        beam_size: 搜索宽度
    """
    # prefix: [NK, T]
    # next_word_prob: [NK, V]
    # scores: [N, K]
    seq_len = prefix.shape[-1]
    num_batchs = scores.shape[0]

    prefix_reshaped = rearrange(prefix, '(n k) t -> n k t', n=num_batchs, k=beam_size)
    next_word_prob_reshaped = rearrange(next_word_prob, '(n k) v -> n k v', n=num_batchs, k=beam_size)

    best_k2_prob, best_k2_idx = torch.topk(
        next_word_prob_reshaped,
        k=beam_size, dim=-1
    ) # [B, K, K]

    predict_score_flat = rearrange(best_k2_prob, 'b i j -> b (i j)')

    # [B, K] -> [B, K, K]
    scores_expanded = repeat(scores, 'n k1 -> n (k1 k2)', k2=beam_size)
    total_scores = predict_score_flat + scores_expanded

    # [B, K*K] -> [B, K]
    select_scores, select_idx = torch.topk(
        total_scores, k=beam_size, dim=-1
    )
    new_scores = select_scores

    # 选中的句子的前缀来自哪个hyp
    prev_idx = torch.div(select_idx, beam_size, rounding_mode='trunc')
    # prev_idx = select_idx // beam_size

    # 从前缀中提取指定的序列
    prev_idx_expanded = repeat(prev_idx, 'b k -> b k t', t=seq_len)
    selected_prefix = torch.gather(prefix_reshaped, 1, prev_idx_expanded)

    # 选择每个序列的最新的元素的位置
    best_k2_idx_flat = rearrange(best_k2_idx, 'b i j -> b (i j)')
    next_word_indices = torch.gather(best_k2_idx_flat, 1, select_idx)

    new_prefix = torch.cat([
        selected_prefix,
        rearrange(next_word_indices, 'b k -> b k 1'),
    ], dim=2)

    return new_prefix, new_scores

