"""入口：图形界面，或命令行导出。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _parse_color(text: str) -> tuple[int, int, int]:
    raw = text.strip().lstrip("#")
    if len(raw) != 6:
        raise argparse.ArgumentTypeError("颜色应为 RRGGBB")
    return int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="视频抠像裁剪 · 导出游戏序列帧")
    p.add_argument(
        "--export",
        metavar="VIDEO",
        nargs="+",
        help="无界面导出这些视频，可以给多个",
    )
    p.add_argument("--mode", choices=["ai", "chroma"], default="ai")
    p.add_argument("--out", default="output", help="导出根目录")
    p.add_argument("--fps", type=float, default=12)
    p.add_argument("--height", type=int, default=128, help="像素化目标高度")
    p.add_argument("--colors", type=int, default=24)
    p.add_argument("--no-pixelate", action="store_true")
    p.add_argument(
        "--align",
        choices=["bottom_center", "center", "keep_position"],
        default="keep_position",
    )
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--chroma", default="00b140", type=str, help="色键背景 RRGGBB")
    p.add_argument("--model", default="isnet-anime", help="AI 模型 id")
    p.add_argument("--padding", type=int, default=4)
    p.add_argument("--no-gif", action="store_true", help="不导出 GIF")
    p.add_argument("--strip-green", action="store_true", help="去掉偏绿的像素")
    p.add_argument(
        "--strip-green-strength",
        type=int,
        default=70,
        help="去绿强度 0-100，70 为原先的固定强度",
    )
    p.add_argument("--min-alpha", type=int, default=16, help="低于该透明度的像素先变透明")
    p.add_argument("--denoise-mask", type=int, default=1, help="蒙版碎点清理 0-6")
    p.add_argument(
        "--denoise-pixels",
        type=int,
        default=0,
        help="成片上清除的最大噪点像素数，0 为关闭",
    )
    p.add_argument("--denoise-color", type=int, default=0, help="颜色噪点强度 0-100")
    p.add_argument("--frame-scale", type=int, default=100, help="每帧等比缩放百分比")
    p.add_argument("--outline", action="store_true", help="为角色加外侧描边")
    p.add_argument("--outline-color", default="000000", help="描边颜色 RRGGBB")
    p.add_argument("--outline-width", type=float, default=2.0)
    p.add_argument("--outline-opacity", type=float, default=100.0)
    p.add_argument("--outline-gradient", type=float, default=70.0)
    return p


def run_export(args: argparse.Namespace) -> int:
    from app.core.batch import BatchItem, export_items
    from app.core.pipeline import Settings

    chroma = args.mode == "chroma"
    settings = Settings(
        matte_mode=args.mode,
        chroma_color=_parse_color(args.chroma),
        ai_model=args.model,
        target_fps=args.fps,
        align=args.align,
        padding=args.padding,
        pixelate=not args.no_pixelate,
        target_height=args.height,
        palette_colors=args.colors,
        max_frames=args.max_frames,
        spill_strength=85 if chroma else 80,
        choke=2 if chroma else 1,
        feather=1,
        export_gif=not args.no_gif,
        strip_green=args.strip_green,
        strip_green_strength=args.strip_green_strength,
        min_alpha=args.min_alpha,
        despeckle=args.denoise_mask,
        denoise_pixels=args.denoise_pixels,
        denoise_color=args.denoise_color,
        frame_scale=args.frame_scale,
        outline=args.outline,
        outline_color=_parse_color(args.outline_color),
        outline_width=args.outline_width,
        outline_opacity=args.outline_opacity,
        outline_gradient=args.outline_gradient,
    )

    items = [
        BatchItem(
            path=str(Path(video).resolve()),
            name=Path(video).name,
            chroma_color=settings.chroma_color,
        )
        for video in args.export
    ]
    total = len(items)

    def progress(index: int, cur: int, step_total: int, msg: str) -> None:
        print(f"[{index + 1}/{total}] {items[index].name} {msg}", flush=True)

    def done(index: int) -> None:
        item = items[index]
        if item.out_root:
            print(f"OK {item.name} -> {item.out_root}", flush=True)
        else:
            print(f"FAIL {item.name}: {item.error or item.message}", flush=True)

    summary = export_items(
        items,
        settings,
        args.out,
        on_progress=progress,
        on_done=done,
    )
    print(summary.text(), flush=True)
    return 0 if summary.failed == 0 else 1


def run_gui() -> int:
    from PySide6.QtWidgets import QApplication

    from app.ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("视频抠像裁剪")
    win = MainWindow()
    win.show()
    return app.exec()


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.export:
        raise SystemExit(run_export(args))
    raise SystemExit(run_gui())


if __name__ == "__main__":
    main()
