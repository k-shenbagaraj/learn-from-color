<h1 align="center"><a href="https://k-shenbagaraj.github.io/learn-from-color/"><img src="assets/project-logo.png" width="38" height="31" alt="Project page"></a>&nbsp;Learn from Color, Deploy without it</h1>
<p align="center"><strong>Open-Vocabulary LiDAR Segmentation across Sensors</strong></p>

<p align="center">
  <a href="https://k-shenbagaraj.github.io/learn-from-color/"><img alt="Project page" height="26" src="assets/link-project-page.svg"></a>
  <a href="https://arxiv.org/abs/2612.14063"><img alt="Paper" height="26" src="assets/link-paper.svg"></a>
  <a href="https://k-shenbagaraj.github.io/learn-from-color/data/"><img alt="Download data" height="26" src="assets/link-download-data.svg"></a>
  <a href="https://huggingface.co/shenbax/learn-from-color"><img alt="Model weights" height="26" src="assets/link-model-weights.svg"></a>
</p>

![Color LiDAR supervision and text-conditioned LiDAR segmentation on a different sensor](assets/overview.jpg)

Query an Ouster scan with phrases like `tree` and `"tree trunk"`. The model uses range, reflectivity, validity, and beam calibration to predict an independent mask for each prompt. A single return can match both queries.

**Get started** &nbsp; [Run one scan](#run-one-scan) · [Use your own data](#use-your-own-data) · [Live ROS 2](#live-ros-2) · [Citation](#citation)

## Run one scan

**Requirements** · Linux, Docker, NVIDIA Container Toolkit, and a BF16-capable NVIDIA GPU with CUDA 12.8 driver support.

From the repository root, build the container and run the bundled scan.

```bash
./build.bash
./run.bash file examples/ouster-scan.osf --prompts car tree "tree trunk"
```

Open **`results/preview.png`** to see each prompt’s mask in green over measured LiDAR reflectivity. The first run downloads the model weights from Hugging Face.

<details>
<summary><strong>Output files and model options</strong></summary>

- Each `frame_*.npz` stores the prompts, per-prompt scores, and Boolean masks in prompt order. The grid spans +25° to −25° across 128 elevation rows and 1,024 azimuth columns.
- Choose a new `--output` directory for each run. The default mask threshold is 0.5.
- The cached TorchScript file contains the network and weights. Pass `--model /data/learn-from-color.pt` to use a local copy.
- Built-in prompts use saved embeddings. A new phrase downloads the matching Google SigLIP2 encoder once. For offline custom prompts, pass a local copy via `--text-encoder`. Quote multiword prompts.

</details>

**Text queries across three project scenes.** Each row pairs a recorded color reference with three independently predicted LiDAR masks.

![Color references and predicted masks for prompts including chair, tree trunk, granite rock, and painted wall](assets/query-examples.webp)

## Use your own data

Set `LFC_DATA` to a directory on your host. Docker mounts it read-only at `/data`. For a downloaded dataset ZIP, extract the ZIP first. Point the command at the recording directory to process its MCAP segments in order.

```bash
export LFC_DATA=/absolute/path/to/recordings

./run.bash file /data/my_rosbag --frames 10 --prompts car "traffic light" --output results-car
./run.bash file /data/run_0.mcap --metadata /data/ouster_metadata.json --output results-segment
./run.bash file /data/run.osf --output results-osf
./run.bash file /data/run.pcap --metadata /data/run.json --output results-pcap
```

| Input | Calibration and topics |
| --- | --- |
| ROS 2 bag directory or individual MCAP | Reads Ouster `PacketMsg` messages on `/ouster/lidar_packets`. The reader checks the corresponding metadata topic in the first segment, then `ouster_metadata.json` beside the bag. For native PointCloud2 recordings, pass `--points` to read `/ouster/points` or `--points TOPIC` for a custom cloud topic. Use `--topic` for a custom packet topic or `--metadata` for a calibration file. |
| Ouster OSF | Reads the selected return from a single sensor using embedded calibration. |
| Ouster PCAP | Use the sensor JSON from the capture. |

Packet and native Ouster inputs use the first return by default. Use `--return-index 2` for a dual-return recording. For PointCloud2, select the topic for the desired return. Omit `--frames` to process the whole recording.

## Live ROS 2

Start the Ouster driver or play a packet bag on the same ROS domain. Run the node in another terminal.

```bash
./run.bash ros --prompts car tree "tree trunk"
```

The ROS 2 Jazzy node subscribes to `/ouster/lidar_packets` and transient-local `/ouster/metadata`. If the recording has no metadata publisher, pass `--metadata /data/ouster_metadata.json`. For a driver publishing native Ouster point clouds, use:

```bash
./run.bash ros --points /ouster/points --prompts person car
```

Point clouds must contain `x`, `y`, `z`, `range` (mm), `reflectivity`, and `ring` in sensor or lidar coordinates. Select the cloud topic for the desired return. The node processes the latest available scan and publishes `sensor_msgs/Image` masks on `/color_lidar/masks/query_0`, `query_1`, etc., in prompt order. Display a topic in RViz using the Image display. Mask pixels are 0 or 255.

## Citation

If you use this code, model, or dataset, please cite *Learn from Color, Deploy without it: Open-Vocabulary LiDAR Segmentation across Sensors* by Shenbagaraj Kannapiran, Junmin Liu, Ian Miller, Vibhor Sood, Eric Eaton, and Camillo Jose Taylor. [arXiv:2612.14063 (2026)](https://arxiv.org/abs/2612.14063)

```bibtex
@misc{kannapiran2026learncolordeployit,
  title={Learn from Color, Deploy without it: Open-Vocabulary LiDAR Segmentation across Sensors},
  author={Shenbagaraj Kannapiran and Junmin Liu and Ian Miller and Vibhor Sood and Eric Eaton and Camillo Jose Taylor},
  year={2026},
  eprint={2612.14063},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.14063},
}
```

This release covers inference. Training code is planned after paper acceptance.
