# Monophonic-Music-Sample-Dataset

北京大学《音乐与数学》课程大作业第3题第6组单声部旋律数据集。包含中国民歌和华语流行主旋律。我们提供 ACFS 的 14,344 条片段和 POP909 的 36,619 条片段。

## 文件结构

```text
data/acfs/samples.jsonl           中国民歌数据集预处理后的例子
data/pop909/samples.jsonl         华语流行数据集预处理后的例子
tools/build_melody_samples.py     中国民歌ACFS数据集预处理脚本
tools/build_pop909_samples.py     华语流行数据集POP909数据集预处理脚本
tools/tiny_diffusion.py           一个极小的diffusion model的例子
tools/sample_to_midi.py           将样本导出为MIDI的脚本
requirements.txt
```

## 安装

在本仓库根目录运行。推荐 Python 3.10 或以上版本。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 重新生成数据

预处理的 `--out` 必须是新目录。

每次预处理会生成 `samples.jsonl` 和 `audit.json`。其中后者统计预处理成功曲目、跳过原因等信息。

下列命令的输出放在 `runs/`，便于与仓库已附带的样本比较。

### 中国民歌 ACFS

先 clone [ACFS 仓库](https://github.com/m-july/Anthology-of-Chinese-Folk-Songs) 到根目录的相邻目录。

在上级目录运行：
```bash
git clone https://github.com/m-july/Anthology-of-Chinese-Folk-Songs
```

或者：
```bash
git clone git@github.com:m-july/Anthology-of-Chinese-Folk-Songs.git
```

再从 [v261104 Release](https://github.com/m-july/Anthology-of-Chinese-Folk-Songs/releases/tag/v261104) 下载 11 个 `ACFS-v261103-scores-*.zip` 。

下例假设源码在相邻目录，ZIP 放在 `~/Downloads/acfs-scores`。

```bash
ACFS_REPO="../Anthology-of-Chinese-Folk-Songs"
ACFS_SCORES="$PWD/runs/acfs-scores"

python "$ACFS_REPO/tools/manage_assets.py" extract \
  --root "$ACFS_REPO" \
  --archives "$HOME/Downloads/acfs-scores" \
  --dest "$ACFS_SCORES"

python tools/build_melody_samples.py \
  --metadata-root "$ACFS_REPO/metadata" \
  --data-root "$ACFS_SCORES" \
  --out runs/acfs
```

更多的说明：
- 已有解压目录时，可以直接运行第二条命令，只需把 `--data-root` 指向包含 `lyrics-included/` 的目录。
- 可加类似 `--volumes beijing henan` 的命令只处理指定卷。

### POP909

先 clone [POP909 仓库](https://github.com/music-x-lab/POP909-Dataset) 到根目录的相邻目录。

在上级目录运行：
```bash
git clone https://github.com/music-x-lab/POP909-Dataset
```

或者：
```bash
git clone git@github.com:music-x-lab/POP909-Dataset.git
```

下面假设仓库在根目录的相邻目录，`--data-root` 接受仓库根目录，也接受其中的 `POP909/`。

```bash
python tools/build_pop909_samples.py \
  --data-root ../POP909-Dataset \
  --out runs/pop909
```

更多的说明：
- 可加 `--songs 001 002` 跑其中的几首做测试。
- 脚本取 `MELODY` 主旋律轨。若原 MIDI 标为 `1/4` 或拍号缺失，会尝试用音频拍序推断拍号。
- 曲目的不同演奏版本、`BRIDGE` 和 `PIANO` 轨都在此处理范围之外。

## 样本格式

两个数据集和模型输出共用相同的 JSONL 格式。每行一个片段，`tokens` 有 128 个整数，四格等于一个四分音符。

| 编号 | 含义 |
|---|---|
| `0–127` | 从这一格开始的音高编号，例如 `60` 是中央 Do |
| `128` | 表示音高与上一格相同 |
| `129` | 表示这一格休止 |
| `130` | 片段末尾填充 |

`valid_steps` 是音乐片段包含的格数。具体来说，`2/4`、`4/4` 为 128 格，`3/4` 为 120 格，`3/8` 为 126 格。

训练时需用 `valid_steps` 遮蔽填充。按 `split` 选择训练、验证和测试，同一 `group_id` 会放在同一集合。`sample_id`、`source_path` 和 `bar_numbers` 可用于追溯源谱。

生成音乐的风格表示在 `style` 中（目前只实现民乐和华语流行乐，如果后面加数据集，这里我会再丰富）。共享映射为 `chinese_folk = 0`、`pop = 1`。标签与旋律序列一起传给模型，作为独立的分类条件。正式训练时可以直接读取两个 JSONL 文件。

## 训练、生成、试听

以下是用于验证数据格式的极小型的diffusion model例子，可以作为正式模型的参考。

同时我也提供了一个快速从数字化音乐格式转化为可试听格式的脚本，便于训练过程中人为干预和试听。

```bash
python tools/tiny_diffusion.py train \
  --data data/acfs/samples.jsonl data/pop909/samples.jsonl \
  --steps 20 --out runs/tiny.pt

python tools/tiny_diffusion.py generate \
  --checkpoint runs/tiny.pt --style chinese_folk --meter 3/4 \
  --out generated/folk.jsonl

python tools/tiny_diffusion.py generate \
  --checkpoint runs/tiny.pt --style pop --meter 4/4 \
  --out generated/pop.jsonl

python tools/sample_to_midi.py \
  --input generated/pop.jsonl --out generated/pop.mid
```

更多的说明：
- `--style` 接受 `chinese_folk` 和 `pop`。
- `--meter` 默认 `4/4`。
- `--device` 默认为 CPU。
- `sample_to_midi.py` 可直接读取数据集。
  - 默认导出第一行，`--index` 从 0 开始，或用 `--sample-id` 指定片段。
  - `--bpm` 设置试听速度，默认 100。
  - 输出是钢琴音色的单轨 MIDI，可用支持 MIDI 的播放器或 GarageBand 试听。
