"""Desktop and CLI entry points."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'codes'))


def main():
    parser = argparse.ArgumentParser(description='离线车牌识别系统')
    parser.add_argument('--image', help='启动后打开的图片')
    parser.add_argument('--cli', help='命令行识别图片')
    parser.add_argument('--output', default='results/prediction', help='命令行结果保存目录')
    parser.add_argument('--self-test', help='运行 GUI 测试并将截图保存到该目录')
    args = parser.parse_args()
    if args.cli:
        from plate_system import PlateSystem, export_results, read_image
        try:
            image = read_image(args.cli)
            plates, timings = PlateSystem().process(image)
            export_results(args.output, image, plates, timings)
            print('\n'.join(f'{i + 1}  {p.text}  {p.color}  {len(p.text)} 字' for i, p in enumerate(plates)))
            print(f'{len(plates)} 张车牌，{timings["total_ms"]:.1f} ms')
        except (ValueError, OSError) as error:
            parser.exit(1, str(error) + '\n')
        return
    from gui import launch
    raise SystemExit(launch(args.image, args.self_test))


if __name__ == '__main__':
    main()
