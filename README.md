# 视频抠像裁剪

把一段角色视频抠成透明背景，对齐到同一画布，再导出游戏用的 PNG 序列帧和精灵表。支持 AI 去背景和绿幕色键。

## 环境

- Windows
- Python 3.10 或更高版本
- 能访问模型下载地址（首次使用 AI 抠像时会自动下载）

## 安装与启动

```bat
run.bat
```

脚本会检查依赖，缺少时执行 `python -m pip install -r requirements.txt`，然后打开图形界面。

也可以手动安装后启动：

```bat
python -m pip install -r requirements.txt
python -m app.main
```

## 图形界面

1. 把视频拖进窗口，或点击「打开视频」。支持 mp4、mov、avi、mkv、webm、m4v。
2. 选一个预设，或自己调抠像、采样和像素化参数。
3. 预览满意后点击「一键导出」。

预设：

| 预设 | 用途 |
| --- | --- |
| 像素角色 | AI 动漫模型，12 FPS，高度 128，24 色 |
| 小像素 | 8 FPS，高度 48，16 色 |
| 高清序列 | 不像素化，保留抠像边缘 |
| 绿幕去边 | 色键抠像，加强去溢色和边缘收缩 |
| 快速预览 | 轻量模型，先看构图 |
| 真人照片 | 真人模型，不用于卡通角色 |

AI 模型在首次使用时下载到项目下的 `.models/`。动漫和绿幕角色优先用 **ISNet Anime**。

## 命令行导出

```bat
python -m app.main --export 你的视频.mp4
python -m app.main --export 你的视频.mp4 --mode chroma --chroma 00b140
python -m app.main --export 你的视频.mp4 --fps 8 --height 48 --colors 16 --max-frames 24
python -m app.main --export 你的视频.mp4 --no-pixelate --model u2net_human_seg
```

常用参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--mode` | `ai` | `ai` 或 `chroma` |
| `--model` | `isnet-anime` | AI 模型 id |
| `--out` | `output` | 导出根目录 |
| `--fps` | `12` | 采样帧率 |
| `--height` | `128` | 像素化后的目标高度 |
| `--colors` | `24` | 调色板颜色数 |
| `--chroma` | `00b140` | 色键背景，RRGGBB |
| `--align` | `bottom_center` | `bottom_center`、`center`、`keep_position` |
| `--max-frames` | `0` | `0` 表示不限制帧数 |
| `--no-pixelate` | 关闭 | 只抠像和对齐，不像素化 |

## 导出结果

每次导出会在输出目录下按视频文件名建一个文件夹：

```text
output/<视频名>/
  frames/frame_0000.png
  frames/frame_0001.png
  sheet.png
  sheet.json
```

`frames/` 是逐帧透明 PNG。`sheet.png` 是拼好的精灵表。`sheet.json` 记录帧宽高、帧数、行列数和 FPS，便于接到游戏引擎。

## 不纳入仓库的内容

源视频、导出的序列帧和下载的模型都留在本机，不提交：

- `Video/`：本地视频素材
- `output/`、`output_ai/`：导出的 PNG 和精灵表
- `.models/`：AI 模型，单个文件约 4–220 MB，超过 GitHub 单文件限制
