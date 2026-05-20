import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List

class SemanticLocalContrastiveLoss(nn.Module):
    """
    语义维度的局部窗口对比损失。

    该损失函数旨在对齐两个序列（如视位和音位），同时考虑语义映射关系和局部性。
    它将每个视位token视为一个锚点，并试图在局部窗口内，将其与语义匹配的音位token（正样本）的相似度
    拉高，同时将与不匹配的音位token（负样本）的相似度压低。

    损失的计算方式类似于多正样本的对比损失（如CLIP），通过KL散度实现。

    Args:
        viseme_to_phoneme_map (Dict[int, List[int]]):
            一个字典，键是视位类别索引，值是该视位可以对应的音位类别索引列表。
        num_viseme_classes (int): 视位类别的总数。
        num_phoneme_classes (int): 音位类别的总数。
        window_size (int): 局部窗口的大小，应为奇数（例如3, 5）。
        temperature (float): 温度超参数，用于缩放相似度得分。
    """
    def __init__(self,
                 viseme_to_phoneme_map: Dict[int, List[int]],
                 num_viseme_classes: int,
                 num_phoneme_classes: int,
                 window_size: int = 5,
                 temperature: float = 0.1):
        super().__init__()

        if window_size % 2 == 0:
            raise ValueError("window_size 必须是奇数，以确保中心对称。")
        
        self.window_size = window_size
        self.temperature = temperature
        self.num_viseme_classes = num_viseme_classes
        self.num_phoneme_classes = num_phoneme_classes

        # 1. 预处理语义映射表，转换为一个高效查找的布尔张量
        # mapping_tensor[v_idx, p_idx] = True 如果音位p_idx是视位v_idx的有效映射
        mapping_tensor = torch.zeros(num_viseme_classes, num_phoneme_classes, dtype=torch.bool)
        for viseme_idx, phoneme_indices in viseme_to_phoneme_map.items():
            for phoneme_idx in phoneme_indices:
                if 0 <= viseme_idx < num_viseme_classes and 0 <= phoneme_idx < num_phoneme_classes:
                    mapping_tensor[viseme_idx, phoneme_idx] = True
        self.register_buffer('mapping_tensor', mapping_tensor)

    def _create_local_window_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        创建一个静态的局部窗口掩码。
        mask[i, j] = True 如果 |i - j| <= window_size // 2
        """
        window_radius = self.window_size // 2
        indices = torch.arange(seq_len, device=device)
        # 使用广播机制计算所有i, j对的距离
        # (seq_len, 1) - (1, seq_len) -> (seq_len, seq_len)
        abs_diff = torch.abs(indices.unsqueeze(1) - indices.unsqueeze(0))
        mask = abs_diff <= window_radius
        return mask

    def forward(self,
                viseme_feats: torch.Tensor,
                phoneme_feats: torch.Tensor,
                viseme_logits: torch.Tensor,
                phoneme_logits: torch.Tensor) -> torch.Tensor:
        """
        计算损失的前向传播。

        Args:
            viseme_feats (torch.Tensor): 视位特征序列, shape: (B, T, D)
            phoneme_feats (torch.Tensor): 音位特征序列, shape: (B, T, D)
            viseme_logits (torch.Tensor): 视位分类器的logits, shape: (B, T, C_v)
            phoneme_logits (torch.Tensor): 音位分类器的logits, shape: (B, T, C_p)

        Returns:
            torch.Tensor: 计算出的标量损失值。
        """
        # 假设 T_v == T_p。如果长度不同，需要先进行对齐或插值。
        # 这是为了高效批处理所做的常见简化。
        B, T, D = viseme_feats.shape
        device = viseme_feats.device

        # 2. 获取每个时间步的预测类别
        viseme_labels = torch.argmax(viseme_logits, dim=-1)  # (B, T)
        phoneme_labels = torch.argmax(phoneme_logits, dim=-1)  # (B, T)

        # 3. 构建批处理的语义匹配掩码 (B, T, T)
        # semantic_match_mask[b, i, j] = True 如果 viseme_labels[b, i] 和 phoneme_labels[b, j] 语义匹配
        # 使用高级索引和广播来高效实现
        # viseme_labels.unsqueeze(2) -> (B, T, 1)
        # phoneme_labels.unsqueeze(1) -> (B, 1, T)
        # self.mapping_tensor[v_labels, p_labels] -> (B, T, T)
        semantic_match_mask = self.mapping_tensor[viseme_labels.unsqueeze(2), phoneme_labels.unsqueeze(1)]

        # 4. 获取局部窗口掩码 (T, T) -> (1, T, T) for broadcasting
        local_window_mask = self._create_local_window_mask(T, device).unsqueeze(0)

        # 5. 定义正样本掩码 (B, T, T)
        # 正样本需要同时满足语义匹配和在局部窗口内
        positive_mask = semantic_match_mask & local_window_mask

        # 6. 计算归一化特征之间的余弦相似度矩阵 (B, T, T)
        viseme_feats_norm = F.normalize(viseme_feats, p=2, dim=-1)
        phoneme_feats_norm = F.normalize(phoneme_feats, p=2, dim=-1)
        # (B, T, D) @ (B, D, T) -> (B, T, T)
        sim_matrix = torch.bmm(viseme_feats_norm, phoneme_feats_norm.transpose(1, 2))

        # 7. 计算损失
        # 将相似度除以温度系数
        sim_matrix = sim_matrix / self.temperature

        # 为了数值稳定性，只在局部窗口内计算softmax
        # 将窗口外的相似度设置为一个很大的负数
        sim_matrix_masked = sim_matrix.masked_fill(~local_window_mask, -1e9)

        # 计算log_softmax，得到每个视位对其窗口内音位的预测概率分布的对数
        # log_softmax沿着最后一个维度（音位序列）计算
        log_probs = F.log_softmax(sim_matrix_masked, dim=-1) # (B, T, T)

        # 创建目标分布：将正样本掩码归一化为概率分布
        # target_dist[b, i, j] 是 p(j|i) 的目标概率
        positive_mask_float = positive_mask.float()
        # 计算每个视位在窗口内的正样本数量
        num_positives_per_viseme = positive_mask_float.sum(dim=-1, keepdim=True) # (B, T, 1)
        
        # 避免除以零：如果一个视位在窗口内没有正样本，则其目标分布为全零
        target_dist = positive_mask_float / (num_positives_per_viseme + 1e-8)

        # 计算KL散度损失。KLDiv(log_probs, target_dist)
        # reduction='none' 使得我们可以手动进行加权平均
        loss = F.kl_div(log_probs, target_dist, reduction='none', log_target=False) # (B, T, T)

        # 我们只关心窗口内的损失
        loss = loss * local_window_mask
        
        # 对每个视位的损失进行汇总（对音位维度求和）
        loss_per_viseme = loss.sum(dim=-1) # (B, T)

        # 创建一个掩码，只对那些在窗口内至少有一个正样本的视位计算损失
        valid_viseme_mask = (num_positives_per_viseme.squeeze(-1) > 0).float()

        # 计算最终的平均损失
        # 对有效的视位损失求和，然后除以有效视位的总数
        final_loss = (loss_per_viseme * valid_viseme_mask).sum() / (valid_viseme_mask.sum() + 1e-8)

        return final_loss

# --- 示例用法 ---
if __name__ == '__main__':
    # 1. 定义超参数和映射关系
    B, T, D = 4, 32, 128  # Batch, Time, Dimension
    C_V, C_P = 15, 40     # Num viseme/phoneme classes
    
    from datasets.tokenizer_v2 import VISEME_GROUP_PATH
    import json
    from datasets import const

    len_helper = len(const.helper_vocab)

    with open(VISEME_GROUP_PATH, 'r', encoding='utf-8') as fin:
        viseme_to_phoneme_map = json.load(fin)

    phoneme_list = const.phoneme_vocab
    phoneme_to_idx = {p: i + len_helper for i, p in enumerate(phoneme_list)}

    v_to_p_map = {}
    for v_idx_str, p_list in viseme_to_phoneme_map.items():
        v_idx = int(v_idx_str)
        p_indices = [phoneme_to_idx[p] for p in p_list['pinyin'] if p in phoneme_to_idx]
        v_to_p_map[v_idx] = p_indices

    print("视位到音位的映射关系:")
    for k, v in v_to_p_map.items():
        print(f"视位 {k} -> 音位 {v}")
    exit()
    # 假设的视位-音位映射 (一个视位对应多个音位)
    # 例如：视位0 -> 音位{0, 1}, 视位1 -> 音位{2, 3, 4}, ...
    v_to_p_map = {
        0: [0, 1],
        1: [2, 3, 4],
        2: [5],
        3: [6, 7],
        # ... 其他映射
    }
    # 确保所有类别都被包含
    for i in range(C_V):
        if i not in v_to_p_map:
            # 为没有明确映射的视位分配一个虚拟映射，或者确保映射是完整的
            v_to_p_map[i] = [i % C_P] 

    # 2. 实例化损失函数
    loss_fn = SemanticLocalContrastiveLoss(
        viseme_to_phoneme_map=v_to_p_map,
        num_viseme_classes=C_V,
        num_phoneme_classes=C_P,
        window_size=5,
        temperature=0.07
    )
    print("损失函数实例化成功。")
    print(f"窗口大小: {loss_fn.window_size}, 温度: {loss_fn.temperature}")

    # 3. 创建模拟输入数据
    viseme_feats = torch.randn(B, T, D)
    phoneme_feats = torch.randn(B, T, D)
    viseme_logits = torch.randn(B, T, C_V)
    phoneme_logits = torch.randn(B, T, C_P)

    # 将一些特征和标签设置为匹配，以测试损失是否会降低
    # 让第一个样本的第5个视位和音位强相关
    v_class_idx = 1
    p_class_idx = v_to_p_map[v_class_idx][0] # 2
    
    # 强制设置类别
    viseme_logits[0, 5, :] = -10
    viseme_logits[0, 5, v_class_idx] = 10
    
    phoneme_logits[0, 5, :] = -10
    phoneme_logits[0, 5, p_class_idx] = 10
    
    # 强制设置特征相似
    viseme_feats[0, 5, :] = torch.ones(D)
    phoneme_feats[0, 5, :] = torch.ones(D)
    
    print(f"\n创建模拟数据: B={B}, T={T}, D={D}, C_v={C_V}, C_p={C_P}")

    # 4. 计算损失
    # 模拟训练循环
    optimizer = torch.optim.Adam([viseme_feats, phoneme_feats], lr=0.01)
    viseme_feats.requires_grad = True
    phoneme_feats.requires_grad = True

    print("\n开始模拟训练...")
    for i in range(5):
        optimizer.zero_grad()
        
        loss = loss_fn(viseme_feats, phoneme_feats, viseme_logits, phoneme_logits)
        
        print(f"迭代 {i+1}, 损失: {loss.item():.6f}")
        
        # 验证梯度是否存在
        assert loss.requires_grad, "损失没有梯度！"
        
        loss.backward()
        optimizer.step()

    print("\n模拟训练完成。损失值应该呈现下降趋势（如果可优化参数足够简单）。")
    print(f"最终损失: {loss.item():.6f}")
