<h1 align="center">MandOb - 中文唇语识别推理工具</h1>

<div align="center">

[简介](#简介) |
[准备工作](#准备工作) |
[推理](#推理) |
[引用](#引用) |
[联系方式](#联系方式)
</div>

## Authors

[Lei Yang](https://scholar.google.com/citations?user=YsaBzN4AAAAJ), [Yi He](https://scholar.google.com/citations?user=mX1KYxYAAAAJ), [Fei Wu](mailto:wu_fei@sjtu.edu.cn), [Shilin Wang](https://scholar.google.com/citations?user=8tg3mv0AAAAJ)

## 简介

这是论文 *[Cascade-Free Mandarin Visual Speech Recognition via Semantic-Guided Cross-Representation Alignment](https://arxiv.org/abs/2603.21808)* 的官方推理实现。

## 准备工作

1. 克隆仓库。

    ```bash
    git clone https://github.com/YangLeiSX/MandOb.git
    cd MandOb/app
    ```

2. 配置环境。

    ```bash
    # 安装 uv（如未安装）
    curl -LsSf https://astral.sh/uv/install.sh | sh

    # 使用 Python 3.10 创建虚拟环境
    uv venv .venv --python 3.10

    # 激活虚拟环境
    source .venv/bin/activate

    # 安装依赖
    uv pip install -r requirements.txt
    ```

3. 下载预训练模型权重：

    | 文件 | 链接 | 说明 |
    |------|------|------|
    | `CMLR-CER-0.1980.ckpt` | [下载](https://pan.baidu.com/s/1Q-VoNqOOtk_wk6PbyFHnoA?pwd=nau9) | CMLR 数据集训练的模型权重 |
    | `lrw_visual.pth` | [下载](https://pan.baidu.com/s/1Q-VoNqOOtk_wk6PbyFHnoA?pwd=nau9) | LRW 视觉前端预训练权重 |

    ```bash
    mkdir -p checkpoints pretrained
    # 将下载的权重放入对应目录
    # 百度网盘提取码: nau9
    ```

## 推理

### 单样本推理

```bash
python main.py /path/to/video.npz [options]
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--device` | `cpu` | 推理设备（`cpu` 或 `cuda`） |
| `--decode_mode` | `greedy` | 解码方式（`greedy` 或 `beam`） |
| `--beam_size` | `12` | Beam search 宽度 |
| `--ckpt` | `checkpoints/CMLR-CER-0.1980.ckpt` | 模型权重路径 |

#### 示例

```bash
# Greedy 解码 (CPU)
python main.py sample.npz

# Beam search (GPU)
python main.py sample.npz --device cuda --decode_mode beam --beam_size 12
```

### CMLR 测试集评估

```bash
python evaluate.py
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--test_csv` | (见下) | 测试样本列表 CSV 路径 |
| `--npz_dir` | `/path/to/CMLR/mouth_96` | NPZ 文件目录 |
| `--text_dir` | `/path/to/CMLRdataset/text` | 标签文件目录 |
| `--device` | `cpu` | 推理设备 |
| `--decode_mode` | `greedy` | 解码方式 |
| `--output` | `eval_results.csv` | 结果输出文件 |

### 性能表现

| 模型权重 | Beam Size | CER |
|----------|-----------|-----|
| CMLR-CER-0.1980.ckpt | 12 (temp=0.8) | 0.1980 |

## 引用

如果本工作对您有帮助，请引用：

```bibtex
@misc{yang2026cascadefreemandarinvisualspeech,
      title={Cascade-Free Mandarin Visual Speech Recognition via Semantic-Guided Cross-Representation Alignment}, 
      author={Lei Yang and Yi He and Fei Wu and Shilin Wang},
      year={2026},
      eprint={2603.21808},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2603.21808}, 
}
```

## 联系方式

[Lei Yang](yangleisx@sjtu.edu.cn)
