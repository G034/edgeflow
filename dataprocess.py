import argparse
import json
import logging
import os
import random

import dpkt
import numpy as np
from PIL import Image
from tqdm import tqdm


logger = logging.getLogger("edgeflow.dataprocess")

DEFAULT_PACKETS_PER_FLOW = 5
ROWS_PER_PACKET = 6
HEADER_ROWS = 2
PAYLOAD_ROWS = 4
IMAGE_WIDTH = 32
HEADER_BYTES_PER_PACKET = HEADER_ROWS * IMAGE_WIDTH
PAYLOAD_BYTES_PER_PACKET = PAYLOAD_ROWS * IMAGE_WIDTH
RAW_IP_LINKTYPES = {101, 12, 228}


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def parse_ip_packet(linktype: int, buf: bytes):
    try:
        if linktype == dpkt.pcap.DLT_EN10MB:
            eth = dpkt.ethernet.Ethernet(buf)
            if isinstance(eth.data, dpkt.ip.IP):
                return eth.data
        elif linktype == 0 and len(buf) > 4:
            try:
                return dpkt.ip.IP(buf[4:])
            except Exception:
                return None
        elif linktype == dpkt.pcap.DLT_LINUX_SLL:
            sll = dpkt.sll.SLL(buf)
            if isinstance(sll.data, dpkt.ip.IP):
                return sll.data
        elif linktype in RAW_IP_LINKTYPES:
            try:
                return dpkt.ip.IP(buf)
            except Exception:
                return None

        if len(buf) >= 20 and buf[0] == 0x45:
            try:
                return dpkt.ip.IP(buf)
            except Exception:
                return None
    except Exception:
        return None
    return None


def read_flow_packets(pcap_path: str, packets_per_flow: int):
    packets = []
    with open(pcap_path, "rb") as handle:
        reader = dpkt.pcap.Reader(handle)
        linktype = reader.datalink()
        for ts, buf in reader:
            if len(packets) >= packets_per_flow:
                break
            ip_packet = parse_ip_packet(linktype, buf)
            if ip_packet is not None:
                packets.append((float(ts), ip_packet))
    return packets


def collect_class_files(input_dir: str):
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    class_files = {}
    for class_name in sorted(os.listdir(input_dir)):
        class_dir = os.path.join(input_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        files = []
        with os.scandir(class_dir) as entries:
            for entry in entries:
                if entry.is_file() and entry.name.lower().endswith((".pcap", ".pcapng")):
                    files.append(entry.path)
        files.sort()
        if files:
            class_files[class_name] = files

    if not class_files:
        raise ValueError(f"No pcap files found under: {input_dir}")
    return class_files


def split_class_files(class_files, train_ratio: float, seed: int):
    rng = random.Random(seed)
    split_map = {}

    for class_name, files in class_files.items():
        shuffled = list(files)
        rng.shuffle(shuffled)

        if len(shuffled) == 1:
            logger.warning("Class '%s' has one file. It will be placed in train only.", class_name)
            split_map[class_name] = {"train": shuffled, "test": []}
            continue

        train_count = int(len(shuffled) * train_ratio)
        train_count = max(1, train_count)
        train_count = min(len(shuffled) - 1, train_count)

        split_map[class_name] = {
            "train": shuffled[:train_count],
            "test": shuffled[train_count:],
        }

    return split_map


def compute_train_stats(train_files, packets_per_flow: int):
    logger.info("Scanning training packets to compute normalization stats.")
    all_intervals = []
    all_ttls = []
    all_total_lengths = []
    all_payload_lengths = []

    for pcap_path in tqdm(train_files, desc="Compute stats"):
        try:
            packets = read_flow_packets(pcap_path, packets_per_flow)
        except Exception:
            continue

        prev_ts = None
        for ts, ip_packet in packets:
            if prev_ts is not None:
                diff = ts - prev_ts
                if diff > 0:
                    all_intervals.append(diff)
            prev_ts = ts

            if hasattr(ip_packet, "ttl"):
                all_ttls.append(float(ip_packet.ttl))
            if hasattr(ip_packet, "len"):
                all_total_lengths.append(float(ip_packet.len))
            if isinstance(ip_packet.data, (dpkt.tcp.TCP, dpkt.udp.UDP)):
                all_payload_lengths.append(float(len(ip_packet.data.data)))

    if all_intervals:
        interval_array = np.array(all_intervals, dtype=np.float64) * 1_000_000.0
        max_log_time = float(np.percentile(np.log1p(interval_array), 99.0))
    else:
        max_log_time = 20.0
    if max_log_time <= 0:
        max_log_time = 20.0

    if all_ttls:
        min_ttl = float(min(all_ttls))
        max_ttl = float(np.percentile(all_ttls, 99.0))
        if max_ttl <= min_ttl:
            max_ttl = min_ttl + 1.0
    else:
        min_ttl, max_ttl = 0.0, 255.0

    if all_total_lengths:
        min_len = float(min(all_total_lengths))
        max_len = float(np.percentile(all_total_lengths, 99.0))
        if max_len <= min_len:
            max_len = min_len + 1.0
    else:
        min_len, max_len = 0.0, 1500.0

    if all_payload_lengths:
        min_payload_len = float(min(all_payload_lengths))
        max_payload_len = float(np.percentile(all_payload_lengths, 99.0))
        if max_payload_len <= min_payload_len:
            max_payload_len = min_payload_len + 1.0
    else:
        min_payload_len, max_payload_len = 0.0, 1460.0

    stats = {
        "max_log_time": max_log_time,
        "min_ttl": min_ttl,
        "max_ttl": max_ttl,
        "min_len": min_len,
        "max_len": max_len,
        "min_payload_len": min_payload_len,
        "max_payload_len": max_payload_len,
    }
    logger.info("Normalization stats: %s", json.dumps(stats, indent=2))
    return stats


def clip_norm(value: float, min_value: float, max_value: float) -> float:
    if max_value <= min_value:
        return 0.0
    value = (value - min_value) / (max_value - min_value)
    return float(max(0.0, min(1.0, value)))


def make_unique_base(output_dir: str, sample_name: str) -> str:
    base_path = os.path.join(output_dir, sample_name)
    if not os.path.exists(base_path + ".png") and not os.path.exists(base_path + ".npy"):
        return base_path

    suffix = 1
    while True:
        candidate = f"{base_path}_{suffix}"
        if not os.path.exists(candidate + ".png") and not os.path.exists(candidate + ".npy"):
            return candidate
        suffix += 1


def pcap_to_sample(pcap_path: str, base_output_path: str, stats, packets_per_flow: int) -> bool:
    image_height = packets_per_flow * ROWS_PER_PACKET
    image_data = np.zeros((image_height, IMAGE_WIDTH), dtype=np.uint8)
    meta_data = np.zeros((packets_per_flow, 5), dtype=np.float32)

    try:
        packets = read_flow_packets(pcap_path, packets_per_flow)
    except Exception as exc:
        logger.warning("Failed to read %s: %s", pcap_path, exc)
        return False

    if not packets:
        Image.fromarray(image_data, mode="L").save(base_output_path + ".png")
        np.save(base_output_path + ".npy", meta_data)
        return True

    first_src = packets[0][1].src
    first_dst = packets[0][1].dst
    prev_ts = packets[0][0]

    for index, (ts, ip_packet) in enumerate(packets):
        direction = 0.0 if ip_packet.src == first_src else 1.0
        if ip_packet.src != first_src and ip_packet.src != first_dst:
            direction = 0.0

        delta_us = max(0.0, (ts - prev_ts) * 1_000_000.0)
        prev_ts = ts
        norm_time = float(np.log1p(delta_us) / stats["max_log_time"])
        norm_time = float(max(0.0, min(1.0, norm_time)))

        raw_ttl = float(getattr(ip_packet, "ttl", 64.0))
        raw_len = float(getattr(ip_packet, "len", 0.0))
        raw_payload_len = 0.0
        if isinstance(ip_packet.data, (dpkt.tcp.TCP, dpkt.udp.UDP)):
            raw_payload_len = float(len(ip_packet.data.data))

        meta_data[index] = [
            direction,
            norm_time,
            clip_norm(raw_ttl, stats["min_ttl"], stats["max_ttl"]),
            clip_norm(raw_len, stats["min_len"], stats["max_len"]),
            clip_norm(raw_payload_len, stats["min_payload_len"], stats["max_payload_len"]),
        ]

        ip_header_len = ip_packet.hl * 4
        transport_header_len = 0
        payload_data = b""
        if isinstance(ip_packet.data, dpkt.tcp.TCP):
            transport_header_len = ip_packet.data.off * 4
            payload_data = ip_packet.data.data
        elif isinstance(ip_packet.data, dpkt.udp.UDP):
            transport_header_len = 8
            payload_data = ip_packet.data.data

        packet_row = index * ROWS_PER_PACKET
        ip_bytes = bytes(ip_packet)

        header_bytes = ip_bytes[: min(ip_header_len, 20)]
        if isinstance(ip_packet.data, (dpkt.tcp.TCP, dpkt.udp.UDP)):
            room = HEADER_BYTES_PER_PACKET - len(header_bytes)
            if room > 0:
                header_bytes += bytes(ip_packet.data)[: min(transport_header_len, room)]
        header_bytes += b"\x00" * (HEADER_BYTES_PER_PACKET - len(header_bytes))

        payload_bytes = payload_data[:PAYLOAD_BYTES_PER_PACKET]
        payload_bytes += b"\x00" * (PAYLOAD_BYTES_PER_PACKET - len(payload_bytes))

        header_slice = image_data[packet_row : packet_row + HEADER_ROWS, :].ravel()
        header_arr = np.frombuffer(header_bytes, dtype=np.uint8)
        header_slice[: len(header_arr)] = header_arr
        image_data[packet_row : packet_row + HEADER_ROWS, :] = header_slice.reshape(HEADER_ROWS, IMAGE_WIDTH)

        if payload_data:
            payload_start = packet_row + HEADER_ROWS
            payload_slice = image_data[payload_start : payload_start + PAYLOAD_ROWS, :].ravel()
            payload_arr = np.frombuffer(payload_bytes, dtype=np.uint8)
            payload_slice[: len(payload_arr)] = payload_arr
            image_data[payload_start : payload_start + PAYLOAD_ROWS, :] = payload_slice.reshape(PAYLOAD_ROWS, IMAGE_WIDTH)

    Image.fromarray(image_data, mode="L").save(base_output_path + ".png")
    np.save(base_output_path + ".npy", meta_data)
    return True


def build_dataset(input_dir: str, output_dir: str, train_ratio: float, seed: int, packets_per_flow: int):
    class_files = collect_class_files(input_dir)
    split_map = split_class_files(class_files, train_ratio, seed)
    train_files = [path for class_split in split_map.values() for path in class_split["train"]]
    if not train_files:
        raise ValueError("No training files were produced from the split.")

    stats = compute_train_stats(train_files, packets_per_flow)
    split_counts = {"train": 0, "test": 0}
    class_split_counts = {split: {} for split in ("train", "test")}

    os.makedirs(output_dir, exist_ok=True)

    for split_name in ("train", "test"):
        items = []
        for class_name in sorted(split_map):
            for pcap_path in split_map[class_name][split_name]:
                items.append((class_name, pcap_path))

        for class_name, pcap_path in tqdm(items, desc=f"Build {split_name}"):
            class_output_dir = os.path.join(output_dir, split_name, class_name)
            os.makedirs(class_output_dir, exist_ok=True)
            sample_name = os.path.splitext(os.path.basename(pcap_path))[0]
            base_output_path = make_unique_base(class_output_dir, sample_name)

            if pcap_to_sample(pcap_path, base_output_path, stats, packets_per_flow):
                split_counts[split_name] += 1
                class_split_counts[split_name][class_name] = class_split_counts[split_name].get(class_name, 0) + 1
            else:
                logger.warning("Skipped invalid pcap: %s", pcap_path)

    metadata = {
        "input_dir": os.path.abspath(input_dir),
        "output_dir": os.path.abspath(output_dir),
        "train_ratio": train_ratio,
        "seed": seed,
        "packets_per_flow": packets_per_flow,
        "image_shape": [packets_per_flow * ROWS_PER_PACKET, IMAGE_WIDTH],
        "stats_shape": [packets_per_flow, 5],
        "header_bytes_per_packet": HEADER_BYTES_PER_PACKET,
        "payload_bytes_per_packet": PAYLOAD_BYTES_PER_PACKET,
        "normalization": stats,
        "split_counts": split_counts,
        "class_split_counts": class_split_counts,
    }

    metadata_path = os.path.join(output_dir, "dataset_meta.json")
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    logger.info("Finished. Metadata saved to %s", metadata_path)
    logger.info("Split counts: %s", split_counts)


def parse_args():
    parser = argparse.ArgumentParser(description="Build the public EdgeFlow dataset.")
    parser.add_argument("--input_dir", required=True, help="Directory with class folders of cleaned flow pcaps.")
    parser.add_argument("--output_dir", required=True, help="Directory for the final train/test dataset.")
    parser.add_argument("--train_ratio", type=float, default=0.8, help="Train split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for the split.")
    parser.add_argument(
        "--packets_per_flow",
        type=int,
        default=DEFAULT_PACKETS_PER_FLOW,
        help="Number of packets to keep from each flow.",
    )
    return parser.parse_args()


def main():
    configure_logging()
    args = parse_args()

    if not 0.0 < args.train_ratio < 1.0:
        raise ValueError("--train_ratio must be between 0 and 1.")
    if args.packets_per_flow <= 0:
        raise ValueError("--packets_per_flow must be positive.")

    build_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        seed=args.seed,
        packets_per_flow=args.packets_per_flow,
    )


if __name__ == "__main__":
    main()
