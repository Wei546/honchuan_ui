"""Read-only dataset inspection and path-based repeated holdout plans."""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

from PIL import Image
import yaml


class ModelCancelled(Exception):
    pass


def check_cancel(event):
    if event.is_set():
        raise ModelCancelled()


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(fd, "wb") as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def save_json(path, value):
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"))


class TrainingDatasetModel:
    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

    def inspect(self, config, stop_event):
        root = Path(config["dataset_dir"]).resolve()
        names = config["class_names"]
        if not names or len(names) != len(set(names)):
            raise ValueError("類別名稱為空或重複")
        images, seen, records = {}, set(), []
        for image in sorted((root / "images").iterdir()):
            check_cancel(stop_event)
            if image.is_dir():
                raise ValueError("目前僅支援平面 images/labels 結構")
            if image.suffix.lower() not in self.EXTENSIONS:
                continue
            key = image.stem.casefold()
            if key in images:
                raise ValueError(f"圖片名稱衝突：{image.name}")
            images[key] = image
            label = root / "labels" / (image.stem + ".txt")
            if not label.is_file():
                raise ValueError(f"缺少標記：{label}")
            if any(c in str(image) for c in ("\n", "\r")):
                raise ValueError("圖片路徑不可含換行字元")
            with Image.open(image) as decoded:
                decoded.verify()
            with Image.open(image) as decoded:
                decoded.load()
                if min(decoded.size) < 10:
                    raise ValueError(f"圖片尺寸太小：{image}")
                if decoded.format == "JPEG":
                    with image.open("rb") as stream:
                        stream.seek(-2, 2)
                        if stream.read() != b"\xff\xd9":
                            raise ValueError(f"JPEG 缺少結束標記，請先修復：{image}")
            sha = digest(image)
            if sha in seen:
                raise ValueError(f"偵測到完全相同的圖片內容：{image.name}，請先去除重複")
            seen.add(sha)
            counts = [0] * len(names)
            for line in label.read_text(encoding="utf-8-sig").splitlines():
                check_cancel(stop_event)
                if not line.strip():
                    continue
                fields = line.split()
                if len(fields) != 5:
                    raise ValueError(f"不是 Detection 標記：{label}")
                class_id = int(fields[0])
                x, y, w, h = map(float, fields[1:])
                if not (0 <= class_id < len(names) and all(math.isfinite(v) for v in (x, y, w, h))
                        and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    raise ValueError(f"標記數值錯誤：{label}")
                counts[class_id] += 1
            records.append({"image": str(image), "label": str(label), "image_sha256": sha,
                            "label_sha256": digest(label), "counts": counts})
        classes_file = Path(config["classes_path"]).resolve()
        for label in (root / "labels").iterdir():
            if label.is_dir():
                raise ValueError("目前僅支援平面 labels 結構")
            if label.suffix.lower() == ".txt" and label.resolve() != classes_file:
                if label.stem.casefold() not in images:
                    raise ValueError(f"孤立標記：{label}")
        if not records:
            raise ValueError("沒有可用圖片")
        return records

    def split(self, records, ratio, runs, stop_event, seed=None):
        if tuple(ratio) not in ((7, 1, 2), (8, 1, 1)) or not 1 <= runs <= 5:
            raise ValueError("不支援的拆分設定")
        n = len(records)
        a, b = n * ratio[0] // 10, n * ratio[1] // 10
        if min(a, b, n - a - b) <= 0:
            raise ValueError("資料量不足，拆分會產生空集合")
        randomizer = random.Random(seed if seed is not None else random.SystemRandom().getrandbits(64))
        plans = []
        for run in range(1, runs + 1):
            for _ in range(2000):
                check_cancel(stop_event)
                run_seed = randomizer.randrange(2**31)
                indexes = list(range(n))
                random.Random(run_seed).shuffle(indexes)
                parts = {"train": sorted(indexes[:a]), "val": sorted(indexes[a:a+b]),
                         "test": sorted(indexes[a+b:])}
                # Require a different membership for EACH split, not only order/seed.
                if any(any(parts[k] == previous["parts"][k] for k in parts) for previous in plans):
                    continue
                if any(sum(records[i]["counts"][c] for i in parts["train"]) == 0
                       for c in range(len(records[0]["counts"]))):
                    continue
                plans.append({"run": run, "seed": run_seed, "parts": parts, "phase": "pending"})
                break
            else:
                raise ValueError("無法找到各回合不同且 Train 包含所有類別的拆分；請增加資料或減少回合")
        return plans

    def write_lists(self, project, records, plans, names):
        for plan in plans:
            folder = Path(project) / f"run_{plan['run']:02d}"
            spec = {"path": str(folder), "names": names}
            artifacts = {}
            for split, indexes in plan["parts"].items():
                path = folder / f"{split}.txt"
                atomic_write(path, ("\n".join(records[i]["image"] for i in indexes) + "\n").encode("utf-8"))
                spec[split] = str(path)
                artifacts[str(path)] = digest(path)
            data_yaml = folder / "data.yaml"
            atomic_write(data_yaml, yaml.safe_dump(spec, allow_unicode=True, sort_keys=False).encode("utf-8"))
            artifacts[str(data_yaml)] = digest(data_yaml)
            plan.update(data_yaml=str(data_yaml), artifacts=artifacts)

    def verify_snapshot(self, manifest, stop_event):
        if digest(manifest["class_source"]["path"]) != manifest["class_source"]["sha256"]:
            raise ValueError("類別來源檔已變更，拒絕沿用原訓練")
        for record in manifest["records"]:
            check_cancel(stop_event)
            for key in ("image", "label"):
                if digest(record[key]) != record[key + "_sha256"]:
                    raise ValueError(f"資料已變更，拒絕沿用原訓練：{record[key]}")
        for plan in manifest["plans"]:
            for path, sha in plan["artifacts"].items():
                if digest(path) != sha:
                    raise ValueError(f"拆分清單或 YAML 已變更：{path}")
