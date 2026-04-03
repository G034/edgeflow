import argparse
import json
import logging
import math
import os
import random
import sys
import time

import numpy as np
from PIL import Image as PILImage
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, Subset


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from model import EdgeFlow


logger = logging.getLogger("edgeflow.train")


def setup_logging(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(os.path.join(out_dir, "train.log"), encoding="utf-8")
    file_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(stream_handler)
    root_logger.addHandler(file_handler)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(self, logits, targets):
        logprobs = nn.functional.log_softmax(logits, dim=-1)
        nll_loss = -logprobs.gather(dim=-1, index=targets.unsqueeze(1)).squeeze(1)
        smooth_loss = -logprobs.mean(dim=-1)
        return (self.confidence * nll_loss + self.smoothing * smooth_loss).mean()


def get_lr_scheduler(optimizer, warmup_epochs: int, max_epochs: int, base_lr: float, min_lr: float):
    if max_epochs <= 1:
        return optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)

    def lr_lambda(epoch: int):
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return max(epoch, 1) / warmup_epochs
        progress_denominator = max(max_epochs - warmup_epochs, 1)
        progress = (epoch - warmup_epochs) / progress_denominator
        progress = max(0.0, min(1.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr / base_lr + (1.0 - min_lr / base_lr) * cosine

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class EdgeFlowDataset(Dataset):
    def __init__(self, base_dir: str, split: str, transform=None, packets_per_flow: int = 5, image_size=(30, 32)):
        self.data_dir = os.path.join(base_dir, split)
        self.transform = transform
        self.packets_per_flow = packets_per_flow
        self.image_size = image_size
        self.stats_shape = (packets_per_flow, 5)
        self.samples = []

        if not os.path.isdir(self.data_dir):
            raise FileNotFoundError(f"Split directory not found: {self.data_dir}")

        self.classes = sorted(
            class_name
            for class_name in os.listdir(self.data_dir)
            if os.path.isdir(os.path.join(self.data_dir, class_name))
        )
        self.class_to_idx = {class_name: index for index, class_name in enumerate(self.classes)}

        for class_name in self.classes:
            class_dir = os.path.join(self.data_dir, class_name)
            with os.scandir(class_dir) as entries:
                for entry in entries:
                    if not entry.is_file() or not entry.name.endswith(".png"):
                        continue
                    stats_path = os.path.join(class_dir, entry.name[:-4] + ".npy")
                    if os.path.exists(stats_path):
                        self.samples.append((entry.path, stats_path, self.class_to_idx[class_name]))

        logger.info("%s split: %d samples across %d classes", split, len(self.samples), len(self.classes))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, stats_path, label = self.samples[index]
        try:
            with PILImage.open(image_path) as image:
                image = image.convert("L")
                tensor_image = self.transform(image) if self.transform else transforms.ToTensor()(image)
            tensor_stats = torch.from_numpy(np.load(stats_path)).float()
            if tuple(tensor_stats.shape) != self.stats_shape:
                tensor_stats = torch.zeros(self.stats_shape, dtype=torch.float32)
        except Exception:
            tensor_image = torch.zeros(1, self.image_size[0], self.image_size[1], dtype=torch.float32)
            tensor_stats = torch.zeros(self.stats_shape, dtype=torch.float32)
        return {"image": tensor_image, "stats": tensor_stats, "label": label}


def stratified_train_val_split(dataset: EdgeFlowDataset, val_ratio: float, seed: int):
    label_to_indices = {}
    for index, sample in enumerate(dataset.samples):
        label_to_indices.setdefault(sample[2], []).append(index)

    rng = random.Random(seed)
    train_indices = []
    val_indices = []

    for label in sorted(label_to_indices):
        indices = list(label_to_indices[label])
        rng.shuffle(indices)

        if val_ratio <= 0.0 or len(indices) == 1:
            train_indices.extend(indices)
            continue

        val_count = int(len(indices) * val_ratio)
        val_count = max(1, val_count)
        val_count = min(len(indices) - 1, val_count)
        val_indices.extend(indices[:val_count])
        train_indices.extend(indices[val_count:])

    if not train_indices:
        raise ValueError("Training split is empty after validation split.")

    if not val_indices:
        if len(train_indices) > 1:
            val_indices.append(train_indices.pop(0))
            logger.warning("Validation split was empty. Moved one sample from train to validation.")
        else:
            val_indices = list(train_indices)
            logger.warning("Only one training sample is available. Validation reuses the training sample.")

    return train_indices, val_indices


def build_loader(dataset, batch_size: int, shuffle: bool, num_workers: int):
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available() and num_workers > 0,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **loader_kwargs)


def evaluate_accuracy(model, loader, device, amp_enabled: bool) -> float:
    if len(loader.dataset) == 0:
        return 0.0

    model.eval()
    correct = 0
    total = 0
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=amp_enabled)
            stats = batch["stats"].to(device, non_blocking=amp_enabled)
            labels = batch["label"].to(device, non_blocking=amp_enabled)
            with autocast(enabled=amp_enabled):
                logits = model(images, stats)
            predictions = logits.argmax(dim=1)
            total += labels.size(0)
            correct += predictions.eq(labels).sum().item()
    return 100.0 * correct / total if total > 0 else 0.0


def calculate_gpu_inference_speed(model, dataset, device, batch_size: int, num_iterations: int = 50, warmup_iterations: int = 20):
    if device.type != "cuda":
        return None
    if len(dataset) == 0:
        return None

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
    cached_batches = []
    for batch in loader:
        images = batch["image"].to(device)
        stats = batch["stats"].to(device)
        cached_batches.append((images, stats))

    if not cached_batches:
        return None

    model.eval()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    with torch.inference_mode():
        for index in range(warmup_iterations):
            images, stats = cached_batches[index % len(cached_batches)]
            with autocast(enabled=True):
                _ = model(images, stats)
        torch.cuda.synchronize(device)

        latency_ms = []
        sample_counts = []
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        for index in range(num_iterations):
            images, stats = cached_batches[index % len(cached_batches)]
            start_event.record()
            with autocast(enabled=True):
                _ = model(images, stats)
            end_event.record()
            torch.cuda.synchronize(device)

            elapsed_ms = start_event.elapsed_time(end_event)
            latency_ms.append(elapsed_ms)
            sample_counts.append(images.size(0))

    throughput_values = [
        count / (elapsed / 1000.0)
        for count, elapsed in zip(sample_counts, latency_ms)
        if elapsed > 0
    ]
    per_sample_latency = [
        elapsed / count
        for count, elapsed in zip(sample_counts, latency_ms)
        if count > 0
    ]

    if not throughput_values or not per_sample_latency:
        return None

    return {
        "throughput_samples_per_sec": float(np.mean(throughput_values)),
        "latency_ms_per_sample": float(np.mean(per_sample_latency)),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train the public EdgeFlow model.")
    parser.add_argument("--data_dir", required=True, help="Directory with train/test EdgeFlow samples.")
    parser.add_argument("--out_dir", required=True, help="Directory for checkpoints and logs.")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=64, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--weight_decay", type=float, default=0.05, help="AdamW weight decay.")
    parser.add_argument("--val_ratio", type=float, default=0.2, help="Validation ratio sampled from train.")
    parser.add_argument("--seed", type=int, default=1, help="Random seed.")
    parser.add_argument("--num_workers", type=int, default=0, help="Data loader workers.")
    parser.add_argument("--packets_per_flow", type=int, default=5, help="Packets kept per flow.")
    parser.add_argument("--packet_shape", type=int, nargs=2, default=[6, 32], help="Single packet image shape.")
    parser.add_argument("--patch_size", type=int, nargs=2, default=[2, 2], help="Patch size.")
    parser.add_argument("--embed_dim", type=int, default=128, help="Embedding dimension.")
    parser.add_argument("--depth_local_blocks", type=int, default=2, help="Local block depth.")
    parser.add_argument("--depth_global_blocks", type=int, default=2, help="Global block depth.")
    parser.add_argument("--num_heads", type=int, default=4, help="Attention heads.")
    parser.add_argument("--mlp_ratio", type=float, default=2.0, help="MLP expansion ratio.")
    parser.add_argument("--drop_rate", type=float, default=0.2, help="Dropout rate.")
    parser.add_argument("--attn_drop_rate", type=float, default=0.2, help="Attention dropout rate.")
    parser.add_argument("--drop_path_rate", type=float, default=0.2, help="Drop path rate.")
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging(args.out_dir)
    seed_everything(args.seed)

    if not 0.0 <= args.val_ratio < 1.0:
        raise ValueError("--val_ratio must be in [0, 1).")

    metadata_path = os.path.join(args.data_dir, "dataset_meta.json")
    if os.path.exists(metadata_path):
        with open(metadata_path, "r", encoding="utf-8") as handle:
            dataset_meta = json.load(handle)
        logger.info("Loaded dataset metadata from %s", metadata_path)
        logger.info("Dataset split counts: %s", dataset_meta.get("split_counts", {}))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    logger.info("Using device: %s", device)

    image_size = (args.packets_per_flow * args.packet_shape[0], args.packet_shape[1])
    train_transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )

    train_full = EdgeFlowDataset(
        args.data_dir,
        "train",
        transform=train_transform,
        packets_per_flow=args.packets_per_flow,
        image_size=image_size,
    )
    test_dataset = EdgeFlowDataset(
        args.data_dir,
        "test",
        transform=eval_transform,
        packets_per_flow=args.packets_per_flow,
        image_size=image_size,
    )

    if len(train_full) == 0:
        raise ValueError("Training dataset is empty.")
    if len(test_dataset) == 0:
        raise ValueError("Test dataset is empty.")

    train_indices, val_indices = stratified_train_val_split(train_full, args.val_ratio, args.seed)
    train_dataset = Subset(train_full, train_indices)
    val_dataset = Subset(train_full, val_indices)

    logger.info(
        "Split sizes | train: %d | val: %d | test: %d",
        len(train_dataset),
        len(val_dataset),
        len(test_dataset),
    )

    train_loader = build_loader(train_dataset, args.batch_size, True, args.num_workers)
    val_loader = build_loader(val_dataset, args.batch_size, False, args.num_workers)
    test_loader = build_loader(test_dataset, args.batch_size, False, args.num_workers)

    model = EdgeFlow(
        num_classes=len(train_full.classes),
        packets_per_flow=args.packets_per_flow,
        img_size=image_size,
        packet_shape=tuple(args.packet_shape),
        patch_size=tuple(args.patch_size),
        embed_dim=args.embed_dim,
        depth_local_blocks=args.depth_local_blocks,
        depth_global_blocks=args.depth_global_blocks,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        drop_rate=args.drop_rate,
        attn_drop_rate=args.attn_drop_rate,
        drop_path_rate=args.drop_path_rate,
    ).to(device)

    model_info = model.get_model_info()
    model_params = model_info["trainable_params"]
    logger.info("Classes: %s", train_full.classes)
    logger.info("Model params: %.2fM", model_params / 1e6)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup_epochs = min(5, max(args.epochs // 10, 0))
    scheduler = get_lr_scheduler(
        optimizer,
        warmup_epochs=warmup_epochs,
        max_epochs=args.epochs,
        base_lr=args.lr,
        min_lr=max(args.lr * 0.01, 1e-6),
    )
    criterion = LabelSmoothingCrossEntropy(smoothing=0.1)
    scaler = GradScaler(enabled=amp_enabled)

    best_val_acc = -1.0
    best_epoch = 0
    best_model_path = os.path.join(args.out_dir, "best_model.pth")
    best_checkpoint_path = os.path.join(args.out_dir, "best_checkpoint.pth")
    last_train_loss = 0.0
    last_train_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch in train_loader:
            images = batch["image"].to(device, non_blocking=amp_enabled)
            stats = batch["stats"].to(device, non_blocking=amp_enabled)
            labels = batch["label"].to(device, non_blocking=amp_enabled)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=amp_enabled):
                logits = model(images, stats)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            predictions = logits.argmax(dim=1)
            total += labels.size(0)
            correct += predictions.eq(labels).sum().item()

        scheduler.step()
        last_train_loss = running_loss / max(len(train_loader), 1)
        last_train_acc = 100.0 * correct / total if total > 0 else 0.0
        val_acc = evaluate_accuracy(model, val_loader, device, amp_enabled)
        current_lr = optimizer.param_groups[0]["lr"]

        logger.info(
            "Epoch %d/%d | lr %.2e | loss %.4f | train_acc %.2f%% | val_acc %.2f%% | time %.1fs",
            epoch,
            args.epochs,
            current_lr,
            last_train_loss,
            last_train_acc,
            val_acc,
            time.time() - start_time,
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), best_model_path)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_acc": best_val_acc,
                    "args": vars(args),
                },
                best_checkpoint_path,
            )

    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        logger.info("Loaded best model from epoch %d with val_acc %.2f%%", best_epoch, best_val_acc)

    test_acc = evaluate_accuracy(model, test_loader, device, amp_enabled)

    gpu_metrics = None
    if amp_enabled:
        replaced = model.prepare_for_inference()
        logger.info("Prepared model for GPU inference by replacing %d DropPath/Dropout modules.", replaced)
        gpu_metrics = calculate_gpu_inference_speed(model, test_dataset, device, args.batch_size)
    else:
        logger.info("CUDA is not available. GPU benchmark is skipped.")

    results = {
        "train_loss": round(last_train_loss, 6),
        "train_accuracy": round(last_train_acc, 4),
        "best_validation_accuracy": round(best_val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "gpu_throughput_samples_per_sec": None if gpu_metrics is None else round(gpu_metrics["throughput_samples_per_sec"], 4),
        "gpu_latency_ms_per_sample": None if gpu_metrics is None else round(gpu_metrics["latency_ms_per_sample"], 6),
        "model_parameters": int(model_params),
        "best_epoch": best_epoch,
    }

    logger.info("Final train loss: %.4f", results["train_loss"])
    logger.info("Final train accuracy: %.2f%%", results["train_accuracy"])
    logger.info("Best validation accuracy: %.2f%%", results["best_validation_accuracy"])
    logger.info("Test accuracy: %.2f%%", results["test_accuracy"])
    logger.info("Model parameters: %d", results["model_parameters"])
    if gpu_metrics is not None:
        logger.info("GPU throughput: %.1f samples/s", gpu_metrics["throughput_samples_per_sec"])
        logger.info("GPU latency: %.4f ms/sample", gpu_metrics["latency_ms_per_sample"])

    results_path = os.path.join(args.out_dir, "results.json")
    with open(results_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    logger.info("Saved results to %s", results_path)


if __name__ == "__main__":
    main()
