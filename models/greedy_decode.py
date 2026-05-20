#! /usr/bin/env python
# -*- coding: utf-8 -*-

# Third-Party
import torch

# Self-defined
from datasets import const

@torch.no_grad()
def batch_greedy_decoder(
    m_transformer,
    memory,
    memory_lens,
    max_seq_len = 64,
):
    """
    batch_greedy_decode 批量化贪心解码,
    """

    bsz, device = memory.shape[0], memory.device

    buffer = torch.full((bsz, max_seq_len), const.PAD,
                        dtype=torch.long, device=device)
    buffer[:, 0] = const.BOS

    pred_seq_lens = torch.ones(bsz).long().to(device)
    runs_mask = torch.ones(bsz).bool().to(device)

    for decode_idx in range(1, max_seq_len):
        runs_seq = buffer[:, :decode_idx]

        seq_embed = m_transformer.token_embed(runs_seq)
        decoder_output = m_transformer.decoding(
            tgt=seq_embed,
            memory=memory, memory_lens=memory_lens
        )

        next_word = m_transformer.head(decoder_output)[:, -1].argmax(dim=-1)

        buffer[runs_mask==1, decode_idx] = next_word[runs_mask==1]
        pred_seq_lens[runs_mask==1] += 1

        runs_mask *= ~(next_word == const.EOS)

        if not runs_mask.max():
            break

    return buffer, pred_seq_lens
