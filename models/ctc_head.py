#! /usr/bin/env python
# -*- coding: utf-8 -*-

# Third-Party
import torch
from torch import nn

# Self-defined
from datasets import const


class CTCHead(nn.Module):
    """ CTCHead: CTC头部 """
    def __init__(
        self,
        vocab_size: int,
        embed_size: int = 512,
        dim_feedforward: int = 1024,
    ):
        super().__init__()

        self.pad_idx = const.PAD
        self.norm = nn.LayerNorm(embed_size)
        self.mlp = nn.Sequential(
            nn.Linear(embed_size, dim_feedforward),
            nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(dim_feedforward, vocab_size, bias=True)
        )

        self.loss_fn = nn.CTCLoss(
            reduction='none',
            blank=const.PAD,
            zero_infinity=True
        )

    def forward_logits(self, encode_seqs):
        encode_seqs = self.norm(encode_seqs).contiguous()
        probs = self.mlp(encode_seqs).log_softmax(-1)

        return probs

    def forward(self, encode_seqs, seq_lens, gt_seq, gt_seq_lens):
        """forward"""
        # bsz = encode_seqs.shape[0]
        probs = self.forward_logits(encode_seqs)

        # 这里是看了ESPNET的实现里面说这样可以避免出现一个CTC实现上的issue
        with torch.backends.cudnn.flags(deterministic=True):
            loss_val = self.loss_fn(
                probs.permute(1, 0, 2), # [T, B, C]
                gt_seq,
                input_lengths=seq_lens,
                target_lengths=gt_seq_lens,
            )

        loss_val = loss_val.mean()

        return probs, loss_val
