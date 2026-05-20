import torch
from torch import nn

from models.model_utils import Swish, _get_clones, length_to_padding_mask
from models.positional_encoding import PositionalEncoding, rotary_position_embedding

class SwinGLU(nn.Module):
    def __init__(self, dim, expansion_factor=4):
        super(SwinGLU, self).__init__()
        self.expand_dim = dim * expansion_factor  # 扩展后的维度
        self.fc1 = nn.Linear(dim, self.expand_dim)  # 扩展维度
        self.gate = nn.Linear(dim, self.expand_dim)  # GLU 的门控
        self.activation = nn.GELU()  # 激活函数
        self.fc2 = nn.Linear(self.expand_dim, dim)  # 压缩回原始维度

    def forward(self, x):
        # x.shape: [batch_size, seq_len, dim]
        gate_output = self.gate(x)  # 计算门控
        expanded_output = self.fc1(x)  # 扩展维度
        gated_output = self.activation(gate_output) * expanded_output  # GLU 机制：元素乘法
        output = self.fc2(gated_output)  # 映射回原始维度
        return output

class Conformer(nn.Module):
    def __init__(
        self,
        prefeat_dim, d_model, 
        num_encoder_layers,
        num_decoder_layers,
        decoder_vocab_size,
        dropout,
    ) -> None:
        super().__init__()

        # 输入projector
        self.input_embed = nn.Linear(prefeat_dim, d_model)

        # target 序列的token embeding
        self.token_embed = nn.Embedding(decoder_vocab_size, d_model)
        # target 序列的预测输出头部
        self.head = nn.Linear(d_model, decoder_vocab_size)

        # 解码器的正弦余弦位置编码
        self.positional_encoding = PositionalEncoding(d_model, dropout)

        # target序列的下三角mask
        self.mask_list = self.gen_mask_list()

        self.encoder_layers = _get_clones(
            ConformerEncoder(
                d_model=d_model, n_head=d_model//64,
                d_ff=4 * d_model, dropout=dropout,
            ),
            num_encoder_layers,
        )

        self.decoder_layers = _get_clones(
            TransformerDecoder(
                d_model=d_model, n_head=d_model//64,
                d_ff=4 * d_model, dropout=dropout
            ),
            num_decoder_layers
        )

        self.rev_decoder_layers = _get_clones(
            TransformerDecoder(
                d_model=d_model, n_head=d_model//64,
                d_ff=4 * d_model, dropout=dropout
            ),
            num_decoder_layers
        )

    def encoding(self, src, src_lens):
        src = self.input_embed(src)
        # 从序列长度生成padding mask
        src_mask = length_to_padding_mask(src, src_lens)

        for layer in self.encoder_layers:
            src = layer(src, src_mask)

        return src

    def decoding(self, memory, memory_lens, tgt):
        # 从序列长度生成padding mask
        # 可以减弱dataloader的计算量
        memory_mask = length_to_padding_mask(memory, memory_lens)

        # 空间换时间，使用缓存的上下文mask
        causal_mask = self.mask_list[tgt.shape[1]-1].to(memory.device)

        # 添加位置编码
        tgt = self.positional_encoding(tgt)

        for layer in self.decoder_layers:
            tgt = layer(
                tgt=tgt, tgt_mask=causal_mask,
                memory=memory, memory_mask=memory_mask
            )
        return tgt
    
    def rev_decoding(self, memory, memory_lens, tgt):
        # 从序列长度生成padding mask
        # 可以减弱dataloader的计算量
        memory_mask = length_to_padding_mask(memory, memory_lens)

        # 空间换时间，使用缓存的上下文mask
        causal_mask = self.mask_list[tgt.shape[1]-1].to(memory.device)

        # 添加位置编码
        tgt = self.positional_encoding(tgt)

        for layer in self.rev_decoder_layers:
            tgt = layer(
                tgt=tgt, tgt_mask=causal_mask,
                memory=memory, memory_mask=memory_mask
            )
        return tgt

    def generate_square_subsequent_mask(self, seq_len):
        """
        generate_square_subsequent_mask: 生成causal mask
        """
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()

        return mask

    def gen_mask_list(self, max_len=512):
        """
        gen_mask_list: 生成causal mask的列表
        """
        mask_list = []
        for i in range(max_len):
            mask_list.append(self.generate_square_subsequent_mask(i + 1))
        return mask_list


class FoldedConformer(Conformer):
    def __init__(
        self,
        d_model, 
        num_encoder_layers, encoder_folded_times,
        num_decoder_layers,
        decoder_vocab_size,
        dropout,
    ) -> None:
        super().__init__(
            d_model=d_model,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            decoder_vocab_size=decoder_vocab_size,
            dropout=dropout,
        )
        self.encoder_folded_times = encoder_folded_times

    def encoding(self, src, src_lens):

        # 从序列长度生成padding mask
        src_mask = length_to_padding_mask(src, src_lens)

        encoded_src = []
        for _ in range(self.encoder_folded_times):
            for layer in self.encoder_layers:
                src = layer(src, src_mask)
            encoded_src.append(src)

        return encoded_src

    def decoding(self, memory, memory_lens, tgt):
        # 从序列长度生成padding mask
        # 可以减弱dataloader的计算量
        memory_mask = length_to_padding_mask(memory, memory_lens)

        # 空间换时间，使用缓存的上下文mask
        causal_mask = self.mask_list[tgt.shape[1]-1].to(memory.device)

        # 添加位置编码
        tgt = self.positional_encoding(tgt)

        for layer in self.decoder_layers:
            tgt = layer(
                tgt=tgt, tgt_mask=causal_mask,
                memory=memory, memory_mask=memory_mask
            )
        return tgt

    def generate_square_subsequent_mask(self, seq_len):
        """
        generate_square_subsequent_mask: 生成causal mask
        """
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()

        return mask

    def gen_mask_list(self, max_len=512):
        """
        gen_mask_list: 生成causal mask的列表
        """
        mask_list = []
        for i in range(max_len):
            mask_list.append(self.generate_square_subsequent_mask(i + 1))
        return mask_list


class CrossAttnOnly(nn.Module):
    def __init__(
        self, d_model, num_layers, dropout,
    ):
        super().__init__()

        self.decode_layers = _get_clones(
            CrossAttentionLayer(
                d_model=d_model, n_head=d_model//64,
                d_ff=4*d_model, dropout=dropout
            ), num_layers
        )

    def crossattn(self, memory, memory_lens, tgt):
        memory_mask = length_to_padding_mask(memory, memory_lens)

        for layer in self.decode_layers:
            tgt = layer(
                query=tgt,
                key=memory, key_mask=memory_mask
            )

        return tgt

class ConformerEncoderOnly(nn.Module):
    def __init__(
        self,
        prefeat_dim, d_model, num_encoder_layers, dropout,
    ):
        super().__init__()

        self.input_embed = nn.Linear(prefeat_dim, d_model)
        # self.position_encoding = PositionalEncoding(d_model, dropout)

        self.encoder_layers = _get_clones(
            ConformerEncoder(
                d_model=d_model, n_head=d_model//64,
                d_ff=4*d_model, dropout=dropout
            ),
            num_encoder_layers
        )

    def encoding(self, src, src_lens):
        """ encoding """
        src = self.input_embed(src)
        # src = self.position_encoding(src)
        src_mask = length_to_padding_mask(src, src_lens)

        for layer in self.encoder_layers:
            src = layer(src, src_mask)

        return src

class FeedForward(nn.Module):
    """FeedForward"""
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, inputs):
        """forward"""
        return self.net(inputs)


class ConformerConv(nn.Module):
    """
    ConformerConv, Conformer编码器的卷积模块
    """
    def __init__(self, d_model, d_conv, kernel_size):
        super().__init__()
        assert kernel_size % 2 == 1

        self.net = nn.Sequential(
            # point wise conv
            nn.Conv1d(d_model, d_conv * 2, 1),
            nn.GLU(dim=1),
            # depth wise conv
            nn.Conv1d(
                d_conv, d_conv, kernel_size,
                groups=d_conv, padding=(kernel_size//2)
            ),
            nn.BatchNorm1d(d_conv),
            Swish(),
            # point wise conv
            nn.Conv1d(d_conv, d_model, 1),
        )

    def forward(self, inputs):
        """forward"""
        # [B, T, C] -> [B, C, T]
        inputs = inputs.permute(0, 2, 1)
        result = self.net(inputs)
        # [B, C, T] -> [B, T, C]
        result = result.permute(0, 2, 1)

        return result

class ConformerEncoder(nn.Module):
    """
    ConformerEncoder, Conformer的Encoder实现
    """
    def __init__(self, d_model, n_head, d_ff, dropout, conv_kernel=25):
        super().__init__()

        self.ff_norm_1 = nn.LayerNorm(d_model)
        self.ff_layer_1 = FeedForward(
            d_model, d_ff,
            dropout=dropout
        )
        self.ff_dropout_1 = nn.Dropout(dropout)

        self.attn_norm = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            d_model, n_head,
            dropout=dropout,
            batch_first=True
        )
        self.attn_dropout = nn.Dropout(dropout)

        self.conv_norm = nn.LayerNorm(d_model)
        self.conv = ConformerConv(
            d_model, d_model * 2,
            kernel_size=conv_kernel,
        )
        self.conv_dropout = nn.Dropout(dropout)

        self.ff_norm_2 = nn.LayerNorm(d_model)
        self.ff_layer_2 = FeedForward(
            d_model, d_ff,
            dropout=dropout
        )
        self.ff_dropout_2 = nn.Dropout(dropout)

    def forward(self, src, src_mask):
        """forward"""
        src1 = self.ff_norm_1(src)
        src1 = self.ff_layer_1(src1)
        src = src + 0.5 * self.ff_dropout_1(src1)

        src2 = self.attn_norm(src)
        # 使用相对的旋转位置编码
        q_src2, k_src2 = rotary_position_embedding(src2, src2)
        src2, _ = self.self_attn(
            q_src2, k_src2, src2,
            key_padding_mask=src_mask,
        )
        src = src + self.attn_dropout(src2)

        src3 = self.conv_norm(src)
        src3 = self.conv(src3)
        src = src + self.conv_dropout(src3)

        src4 = self.ff_norm_2(src)
        src4 = self.ff_layer_2(src4)
        src = src + 0.5 * self.ff_dropout_2(src4)

        return src

class TransformerDecoder(nn.Module):
    """ TransformerDecoder """
    def __init__(self, d_model, n_head, d_ff, dropout):
        super().__init__()

        self.self_attn_norm = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            d_model, n_head,
            dropout=dropout,
            batch_first=True,
        )
        self.self_attn_dropout = nn.Dropout(dropout)

        self.cross_attn_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            d_model, n_head,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_attn_dropout = nn.Dropout(dropout)

        self.ff_norm = nn.LayerNorm(d_model)
        self.ff_layer = FeedForward(
            d_model, d_ff,
            dropout=dropout
        )
        self.ff_dropout = nn.Dropout(dropout)

    def forward(
        self,
        tgt, tgt_mask,
        memory, memory_mask,
    ):
        """forward"""
        tgt1 = self.self_attn_norm(tgt)
        tgt1, _ = self.self_attn(
            tgt1, tgt1, tgt1,
            attn_mask=tgt_mask
        )
        tgt = tgt + self.self_attn_dropout(tgt1)

        tgt2 = self.cross_attn_norm(tgt)
        tgt2, _ = self.cross_attn(
            tgt2, memory, memory,
            key_padding_mask=memory_mask
        )
        tgt = tgt + self.cross_attn_dropout(tgt2)

        tgt3 = self.ff_norm(tgt)
        tgt3 = self.ff_layer(tgt3)
        tgt = tgt + self.ff_dropout(tgt3)

        return tgt

class CrossAttentionLayer(nn.Module):
    def __init__(self, d_model, n_head, d_ff, dropout):
        super().__init__()

        self.cross_attn_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            d_model, n_head,
            dropout=dropout,
            batch_first=True
        )
        self.cross_attn_dropout = nn.Dropout(dropout)

        self.ff_norm = nn.LayerNorm(d_model)
        self.ff_layer = FeedForward(
            d_model, d_ff,
            dropout=dropout,
        )
        self.ff_dropout = nn.Dropout(dropout)

    def forward(
        self,
        query,
        key, key_mask,
    ):
        tgt = query

        tgt2 = self.cross_attn_norm(tgt)
        tgt2, _ = self.cross_attn(
            tgt2, key, key,
            key_padding_mask=key_mask
        )
        tgt = tgt + self.cross_attn_dropout(tgt2)

        tgt3 = self.ff_norm(tgt)
        tgt3 = self.ff_layer(tgt3)
        tgt = tgt + self.ff_dropout(tgt3)

        return tgt
