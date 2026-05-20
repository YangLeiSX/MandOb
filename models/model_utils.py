import copy
import torch
from torch import nn
from torch.nn import init, ModuleList
from datasets import const

def length_to_padding_mask(seq, seq_len):
    """ 从序列长度计算padding mask """
    total_tensor_len, device = seq.shape[1], seq.device
    seq_arange = torch.arange(total_tensor_len).to(device)

    # True表示Padding
    key_padding_mask = (
        seq_arange.unsqueeze(0)
        >=
        seq_len.unsqueeze(1)
    )

    return key_padding_mask

def _get_clones(module, num):
    """ torch层深度拷贝 """
    return ModuleList([copy.deepcopy(module) for _ in range(num)])

def init_weights(m):
    """ 参数初始化 """
    if isinstance(m, nn.Conv3d):
        init.kaiming_normal_(m.weight.data)
        if m.bias is not None:
            m.bias.data.zero_()
    elif isinstance(m, nn.Conv2d):
        init.kaiming_uniform_(m.weight.data)
        if m.bias is not None:
            m.bias.data.zero_()
    elif isinstance(m, nn.Conv1d):
        init.kaiming_uniform_(m.weight.data)
        if m.bias is not None:
            m.bias.data.zero_()
    elif isinstance(m, nn.BatchNorm3d):
        m.weight.data.fill_(1)
        if m.bias is not None:
            m.bias.data.zero_()
    elif isinstance(m, nn.BatchNorm2d):
        m.weight.data.fill_(1)
        if m.bias is not None:
            m.bias.data.zero_()
    elif isinstance(m, nn.BatchNorm1d):
        m.weight.data.fill_(1)
        if m.bias is not None:
            m.bias.data.zero_()
    elif isinstance(m, nn.Linear):
        m.weight.data.normal_(0, 0.01)
        if m.bias is not None:
            m.bias.data.zero_()

class Swish(nn.Module):
    """Construct an Swish object."""
    def forward(self, x):
        """Return Swich activation function."""
        return x * torch.sigmoid(x)


def remove_bos_eos_for_ctc(tgt: torch.Tensor, tgt_lens: torch.Tensor):
    batch_size = tgt.shape[0]
    device = tgt.device

    # 新的长度
    tgt_lens_for_ctc = tgt_lens - 2
    tgt_lens_for_ctc = torch.clamp(tgt_lens_for_ctc, min=0) # 确保长度不为负

    # 计算新的最大序列长度
    max_new_len = torch.max(tgt_lens_for_ctc).item() if tgt_lens_for_ctc.numel() > 0 else 0

    # 初始化新的目标张量，用 PAD 填充
    tgt_for_ctc = torch.full(
        (batch_size, max_new_len),
        fill_value=const.PAD, # 使用 PAD 填充
        dtype=tgt.dtype,
        device=device
    )

    # 遍历批次，切片并复制有效内容
    for i in range(batch_size):
        original_len = tgt_lens[i].item()
        new_len = tgt_lens_for_ctc[i].item()

        if new_len > 0:
            # 显式切片：从 BOS 之后到 EOS 之前
            sliced_sequence = tgt[i, 1 : original_len - 1]
            tgt_for_ctc[i, :new_len] = sliced_sequence

    return tgt_for_ctc, tgt_lens_for_ctc


def build_reverse_tgt(tgt: torch.Tensor) -> torch.Tensor:
    B, N = tgt.shape
    device = tgt.device

    # 1. 初始化 reverse_tgt 为全 PAD
    # 逆序序列的初始状态是全部填充，然后我们逐步填充有效部分。
    reverse_tgt = torch.full_like(tgt, const.PAD, dtype=tgt.dtype, device=device)

    # 2. 找到每个序列中 EOS token 的索引
    # 我们假设 EOS 总是存在且标记了有效序列的结束。
    # torch.argmax(mask.int(), dim=1) 会返回第一个 True (即 EOS) 的索引。
    # 如果 EOS 不存在，它会返回 0，这对于 malformed sequence 来说可能需要额外的处理。
    eos_mask = (tgt == const.EOS)
    eos_indices = torch.argmax(eos_mask.int(), dim=1) # 形状: [B]

    # 3. 处理 BOS token：BOS 始终在序列的第一个位置 (索引 0)
    reverse_tgt[:, 0] = tgt[:, 0]

    # 4. 处理 EOS token：EOS 保持在原始位置
    # 使用 advanced indexing 来为每个批次中的 EOS 位置赋值。
    batch_indices = torch.arange(B, device=device) # [0, 1, ..., B-1]
    reverse_tgt[batch_indices, eos_indices] = tgt[batch_indices, eos_indices]

    # 5. 处理中间部分：逆序排列 BOS 和 EOS 之间的 token
    # 对于每个序列 i，以及目标位置 j (1 <= j < eos_indices[i])，
    # reverse_tgt[i, j] 应该等于 tgt[i, eos_indices[i] - j]

    # 创建一个 [B, N] 的张量，表示目标序列的列索引 j
    # 例如，对于 N=7，它会是 [[0,1,2,3,4,5,6], [0,1,2,3,4,5,6], ...]
    target_j_indices = torch.arange(N, device=device).unsqueeze(0).expand(B, N)

    # 创建一个掩码，标记需要进行逆序操作的中间部分
    # 即 j 必须大于等于 1 (在 BOS 之后) 且小于 eos_indices (在 EOS 之前)
    # eos_indices.unsqueeze(1) 将 [B] 形状扩展为 [B, 1]，以便与 target_j_indices 进行广播比较。
    middle_mask = (target_j_indices >= 1) & (target_j_indices < eos_indices.unsqueeze(1)) # 形状: [B, N]

    # 计算这些中间部分在原始 tgt 中的对应源列索引
    # 对于 reverse_tgt[i, j]，其值来自 tgt[i, eos_indices[i] - j]
    source_col_indices_for_middle = eos_indices.unsqueeze(1) - target_j_indices # 形状: [B, N]

    # 使用高级索引进行赋值
    # 需要将 batch_indices 扩展为与 middle_mask 相同的形状，以便在 tgt 中正确索引批次维度。
    expanded_batch_indices = batch_indices.unsqueeze(1).expand_as(middle_mask)

    # 仅对 middle_mask 为 True 的位置进行赋值
    # tgt[expanded_batch_indices[middle_mask], source_col_indices_for_middle[middle_mask]]
    # 这会从原始 tgt 中，根据 middle_mask 选定的 (batch_idx, source_col_idx) 对，
    # 提取相应的 token，然后赋值给 reverse_tgt 中 middle_mask 对应的位置。
    reverse_tgt[middle_mask] = tgt[expanded_batch_indices[middle_mask], source_col_indices_for_middle[middle_mask]]

    return reverse_tgt