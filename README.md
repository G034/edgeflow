# EdgeFlow Public Core

This directory contains a minimal public version of the EdgeFlow pipeline used in the paper.

It keeps only the fast, core parts:

- `dataprocess.py`: convert cleaned single-flow PCAP files into `PNG + NPY` samples
- `model.py`: the EdgeFlow model
- `train.py`: a compact training and evaluation script
- `requirements.txt`: direct runtime dependencies from the `MVF` environment

The original project files in the repository root are not required for using this folder.

## 1. What This Release Expects

This public version does **not** include:

- raw traffic cleaning
- protocol filtering
- flow splitting
- anonymization
- extended report generation

It expects **cleaned single-flow PCAP files** already grouped by class:

```text
input_dir/
  class_a/
    sample_1.pcap
    sample_2.pcap
  class_b/
    sample_3.pcap
    sample_4.pcap
```

## 2. Environment

Tested with:

- Python `3.10.16`
- PyTorch `2.1.2+cu118`
- torchvision `0.16.2+cu118`

Install dependencies:

```bash
pip install -r requirements.txt
```

Note:

- `requirements.txt` is pinned to CUDA 11.8 wheels.
- If you use CPU-only PyTorch or a different CUDA version, install a matching `torch` and `torchvision` build first, then install the remaining packages manually.

## 3. Data Processing

Run:

```bash
python dataprocess.py \
  --input_dir /path/to/clean_flows \
  --output_dir /path/to/edgeflow_dataset \
  --train_ratio 0.8 \
  --seed 42 \
  --packets_per_flow 5
```

### Output format

```text
output_dir/
  dataset_meta.json
  train/
    class_a/
      sample_x.png
      sample_x.npy
  test/
    class_b/
      sample_y.png
      sample_y.npy
```

### Sample format

- Image shape: `30 x 32`
- Image type: grayscale PNG
- Stats shape: `(5, 5)`
- Packet count per flow: first `5` packets

The 5 statistical features are:

1. Direction
2. Inter-arrival time
3. TTL
4. IP total length
5. Transport payload length

Direction is inferred from the first packet in the flow:

- first source address -> `0`
- first destination address -> `1`

### Metadata

`dataset_meta.json` stores:

- split counts
- per-class split counts
- normalization values computed from the training split only
- image/stat shapes

### Important note

- If a class contains only one PCAP file, it is placed into `train` only.
- For training to work, the whole dataset must still produce a non-empty `test` split.

## 4. Training

Run:

```bash
python train.py \
  --data_dir /path/to/edgeflow_dataset \
  --out_dir /path/to/train_output \
  --epochs 30 \
  --batch_size 64 \
  --val_ratio 0.2 \
  --num_workers 0
```

Validation is sampled from the **training split only**. The `test` split stays untouched.

### Main outputs

The training script writes:

- `best_model.pth`
- `best_checkpoint.pth`
- `train.log`
- `results.json`

### Reported metrics

The compact training script reports only:

- train loss
- train accuracy
- validation accuracy
- test accuracy
- GPU throughput (`samples/s`) if CUDA is available
- GPU latency (`ms/sample`) if CUDA is available
- model parameter count

## 5. Model Interface

`model.py` exposes `EdgeFlow`.

Forward interface:

```python
logits = model(img, stats)
```

Expected input shapes:

- `img`: `[B, 1, 30, 32]`
- `stats`: `[B, 5, 5]`

## 6. Quick Smoke Test

After preparing a small dataset, you can test the whole pipeline with:

```bash
python dataprocess.py --input_dir /path/to/clean_flows --output_dir /tmp/edgeflow_data
python train.py --data_dir /tmp/edgeflow_data --out_dir /tmp/edgeflow_out --epochs 1 --batch_size 2
```

If everything is set up correctly, you should see:

- `dataset_meta.json` created
- paired `.png` and `.npy` files under `train/` and `test/`
- `best_model.pth` and `results.json` created after training

## 7. File Overview

- `dataprocess.py`: public dataset builder
- `model.py`: public EdgeFlow model
- `train.py`: public training script
- `requirements.txt`: pinned direct dependencies
