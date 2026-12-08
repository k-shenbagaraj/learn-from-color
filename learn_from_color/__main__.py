import argparse
from itertools import islice
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(
        description="Open-vocabulary Ouster LiDAR segmentation"
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--prompts", nargs="+", default=["car", "tree", "person"])
    common.add_argument(
        "--model", type=Path, help="Local TorchScript file (default: Hugging Face)"
    )
    common.add_argument(
        "--text-encoder", type=Path, help="Local copy of the pinned SigLIP2 encoder"
    )
    common.add_argument("--threshold", type=float, default=0.5)
    common.add_argument("--metadata", type=Path, help="Ouster sensor JSON")
    inputs = common.add_mutually_exclusive_group()
    inputs.add_argument("--points", nargs="?", const="/ouster/points", metavar="TOPIC",
                        help="Read native Ouster PointCloud2 messages (default topic: /ouster/points)")
    common.add_argument("--sensor-frame", default="os_sensor")
    common.add_argument("--lidar-frame", default="os_lidar")
    inputs.add_argument("--topic", default="/ouster/lidar_packets")
    common.add_argument("--return-index", type=int, choices=(1, 2), default=1)
    commands = parser.add_subparsers(dest="mode", required=True)
    files = commands.add_parser("file", parents=[common], help="Process a recording")
    files.add_argument("input", type=Path)
    files.add_argument("--output", type=Path, default=Path("results"))
    files.add_argument("--frames", type=int, help="Stop after this many frames")
    live = commands.add_parser(
        "ros", parents=[common], help="Subscribe to a ROS 2 sensor"
    )
    live.add_argument("--metadata-topic", default="/ouster/metadata")
    args = parser.parse_args()
    if args.mode == "file" and (
        not args.input.exists() or (args.frames is not None and args.frames < 1)
    ):
        parser.error("Provide an existing recording and a positive frame limit")
    from .predictor import Predictor

    predictor = Predictor(args.prompts, args.threshold, args.model, args.text_encoder)
    if args.mode == "ros":
        from .ros import run

        run(predictor, args)
        return
    from .recordings import recording

    args.output.mkdir(parents=True, exist_ok=False)
    scans = recording(args.input, args.metadata, args.points or args.topic, args.return_index,
                      points=bool(args.points), sensor_frame=args.sensor_frame, lidar_frame=args.lidar_frame)
    count = 0
    try:
        for count, scan in enumerate(islice(scans, args.frames), 1):
            scores, masks = predictor.predict(scan)
            if count == 1:
                from .preview import save_preview

                save_preview(
                    args.output / "preview.png", scan, masks, predictor.prompts, predictor.fov
                )
            np.savez_compressed(
                args.output / f"frame_{count - 1:06}.npz",
                prompts=predictor.prompts,
                scores=scores.astype(np.float16),
                masks=masks,
            )
    finally:
        scans.close()
    if not count:
        raise ValueError(
            f"No LiDAR frames decoded from {args.input}; check the selected topic"
        )
    print(f"Saved {count} frames to {args.output}")


if __name__ == "__main__":
    main()
