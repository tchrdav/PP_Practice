"""Готовит кадры, рамки и точки A из разметки CVAT для PyTorch."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def _read_annotations(dataset_dir):
    """Загружает общую разметку изображений, объектов и классов."""
    path = Path(dataset_dir) / "annotations_cvat.json"
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _read_categories(coco):
    """Проверяет категории и упорядочивает их по идентификаторам COCO."""
    items = coco["categories"]
    categories = {}
    for item in items:
        category_id = item["id"]
        name = item["name"]
        if (
            not isinstance(category_id, int)
            or not isinstance(name, str)
            or not name.strip()
            or category_id in categories
        ):
            raise ValueError("Некорректный идентификатор или имя класса CVAT.")
        categories[category_id] = name
    if not categories or len(set(categories.values())) != len(categories):
        raise ValueError("В разметке CVAT нужны уникальные непустые классы.")
    return dict(sorted(categories.items()))


def load_class_names(dataset_dir):
    """Возвращает имена классов в порядке возрастания их ID в CVAT."""
    return tuple(_read_categories(_read_annotations(dataset_dir)).values())


def _image_layout(size, input_size):
    """Возвращает размер после масштабирования и смещение по осям."""
    height, width = size
    out_h, out_w = input_size
    if width * 9 == height * 16:
        return out_w, out_h + 8, 0, -4

    scale = min(out_w / width, out_h / height)
    scaled_w = max(1, round(width * scale))
    scaled_h = max(1, round(height * scale))
    return scaled_w, scaled_h, (out_w - scaled_w) // 2, (out_h - scaled_h) // 2


def prepare_input_frame(frame, input_size):
    """Готовит BGR-кадр и возвращает параметры перевода координат."""
    out_h, out_w = input_size
    layout = _image_layout(frame.shape[:2], input_size)
    scaled_w, scaled_h, dx, dy = layout
    resized = frame
    if frame.shape[:2] != (scaled_h, scaled_w):
        resized = cv2.resize(frame, (scaled_w, scaled_h))
    if dy == -4:
        # После масштабирования кадра 16:9 убираем по четыре строки.
        return resized[4:-4], layout
    if (scaled_h, scaled_w) == input_size:
        return resized, layout
    # Дополняем кадр полями, сохраняя его пропорции.
    prepared = np.full((out_h, out_w, 3), 114, dtype=np.uint8)
    prepared[dy:dy + scaled_h, dx:dx + scaled_w] = resized
    return prepared, layout


def _transform_boxes(objects, size, layout, input_size):
    """Переводит рамки в пиксели входа и отмечает видимые объекты."""
    height, width = size
    out_h, out_w = input_size
    scaled_w, scaled_h, dx, dy = layout
    rows = torch.tensor(objects, dtype=torch.float32).reshape(-1, 5)
    x1, y1, x2, y2, labels = rows.unbind(dim=1)
    x1 = (x1 * (scaled_w / width) + dx).clamp(0, out_w)
    x2 = (x2 * (scaled_w / width) + dx).clamp(0, out_w)
    y1 = (y1 * (scaled_h / height) + dy).clamp(0, out_h)
    y2 = (y2 * (scaled_h / height) + dy).clamp(0, out_h)
    keep = (x2 > x1) & (y2 > y1)
    return torch.stack((x1, y1, x2, y2), dim=1), labels.long(), keep


class CvatDataset(Dataset):
    """Читает JPEG и рамки одной выборки из общей разметки CVAT.

    Координаты COCO (x, y, ширина, высота) переводятся в xyxy.
    Изображение и рамки приводятся к размеру input_size (высота,
    ширина). У фоновых кадров список рамок пуст.
    """

    def __init__(self, root, split, *, class_names, input_size):
        self.root = Path(root).resolve()
        self.input_size = input_size
        coco = _read_annotations(self.root)
        categories = _read_categories(coco)
        names = tuple(class_names)
        if sorted(categories.values()) != sorted(names):
            raise ValueError("Классы CVAT отличаются от классов модели.")
        class_ids = {
            key: names.index(name) for key, name in categories.items()
        }

        # Сохраняем порядок объектов для рамок и их точек A.
        targets = {}
        for ann in coco["annotations"]:
            if not ann.get("iscrowd", 0):
                targets.setdefault(ann["image_id"], []).append(ann)

        self.samples = []
        self._sample_annotations = []
        for item in coco["images"]:
            relative = Path(item["file_name"])
            if relative.parts[:2] != ("images", split):
                continue
            path = (self.root / relative).resolve()
            if not path.is_relative_to(self.root / "images" / split):
                raise ValueError(f"Недопустимый путь в разметке — {relative}")
            size = item["height"], item["width"]
            frame_annotations = targets.get(item["id"], ())
            boxes = []
            for ann in frame_annotations:
                x, y, width, height = ann["bbox"]
                label = class_ids[ann["category_id"]]
                boxes.append((x, y, x + width, y + height, label))
            self.samples.append((path, size, boxes))
            self._sample_annotations.append(frame_annotations)
        if not self.samples:
            raise ValueError(f"В разметке нет выборки {split}.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, size, objects = self.samples[index]
        # NumPy позволяет читать пути с кириллицей в Windows.
        encoded = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != size:
            raise ValueError(f"Размер изображения отличается от CVAT — {path}")
        image, layout = prepare_input_frame(image, self.input_size)

        boxes, labels, keep = _transform_boxes(
            objects, size, layout, self.input_size,
        )
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(rgb).permute(2, 0, 1)
        return image, boxes[keep], labels[keep]


def _clip_approach_ray(point, center, limits):
    """Переносит виртуальную A на границу кадра по лучу C→A."""
    point = np.asarray(point, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    maximum = np.asarray(limits, dtype=np.float64) - 1
    if center.shape != (2,) or not np.isfinite(center).all():
        return None
    if not ((center >= 0) & (center <= maximum)).all():
        return None
    direction = point - center
    fraction = 1.0
    for axis in range(2):
        if direction[axis] > 0:
            fraction = min(fraction, (maximum[axis] - center[axis]) / direction[axis])
        elif direction[axis] < 0:
            fraction = min(fraction, -center[axis] / direction[axis])
    if fraction <= 0:
        return None
    return np.clip(center + fraction * direction, 0, maximum).astype(np.float32)


def _frame_points(annotations, size, layout, boxes, input_size):
    """Готовит цели A в долях рамки и отмечает пригодные точки."""
    height, width = size
    scaled_w, scaled_h, dx, dy = layout
    out_h, out_w = input_size
    scale = np.array((scaled_w / width, scaled_h / height), dtype=np.float32)
    offset = np.array((dx, dy), dtype=np.float32)
    limits = np.array((out_w, out_h), dtype=np.float32)
    targets = np.zeros((len(boxes), 2), dtype=np.float32)
    valid = np.zeros(len(boxes), dtype=np.bool_)
    references = []
    for index, (ann, box) in enumerate(zip(annotations, boxes, strict=True)):
        vector = ann.get("flight_vector") or {}
        point = np.asarray(vector.get("start"), dtype=np.float32)
        if point.shape != (2,) or not np.isfinite(point).all():
            references.append(None)
            continue
        source_visible = ((point >= 0) & (point < (width, height))).all()
        point = point * scale + offset
        references.append(point)
        if ann.get("direction_status") == "unverified_2d":
            continue
        if not ((point >= 0) & (point < limits)).all():
            if not source_visible or not (dx < 0 or dy < 0):
                continue
            try:
                center = np.asarray(vector.get("end"), dtype=np.float32)
            except (TypeError, ValueError):
                continue
            if center.shape != (2,) or not np.isfinite(center).all():
                continue
            clipped = _clip_approach_ray(point, center * scale + offset, limits)
            if clipped is None:
                continue
            point = clipped
            references[-1] = point
        # Точка A допустима вне рамки кольца, пока она видна на кадре.
        targets[index] = (point - box[:2]) / (box[2:] - box[:2])
        valid[index] = True
    return torch.from_numpy(targets), torch.from_numpy(valid), references


class PoseDataset(CvatDataset):
    """Дополняет общую разметку рамок целевой точкой A."""

    def __init__(self, root, split, *, class_names, input_size=(352, 640)):
        super().__init__(
            root, split, class_names=class_names, input_size=input_size,
        )
        if any(
            "keypoints" in ann and "flight_vector" not in ann
            for frame in self._sample_annotations for ann in frame
        ):
            raise ValueError(
                "В датасете ключевые точки проёма, а PoseDataset ожидает точку A. "
                "Для этого набора требуется обучение Pose с шестью точками."
            )
        self._points = []
        for (_, size, boxes), annotations in zip(
            self.samples, self._sample_annotations, strict=True,
        ):
            layout = _image_layout(size, input_size)
            coordinates, _, keep = _transform_boxes(
                boxes, size, layout, input_size,
            )
            visible = [
                ann for ann, visible_box in zip(annotations, keep, strict=True)
                if visible_box
            ]
            self._points.append(_frame_points(
                visible, size, layout, coordinates[keep].numpy(), input_size,
            ))

    def __getitem__(self, index):
        """Возвращает общие цели детектора, точку A и маску разметки."""
        image, boxes, labels = super().__getitem__(index)
        points, valid, _ = self._points[index]
        return image, boxes, labels, points, valid

    def reference_geometry(self, index):
        """Возвращает точку A в пикселях входного кадра для каждой рамки."""
        return self._points[index][2]


def _collate(samples):
    """Собирает кадры и дополняет списки объектов меткой −1."""
    images, frames, classes = zip(*samples)
    count = max(1, max(map(len, frames)))
    boxes = torch.zeros((len(images), count, 4), dtype=torch.float32)
    labels = torch.full((len(images), count), -1, dtype=torch.long)
    for index, (frame_boxes, frame_labels) in enumerate(zip(frames, classes)):
        boxes[index, :len(frame_boxes)] = frame_boxes
        labels[index, :len(frame_labels)] = frame_labels
    return torch.stack(images), boxes, labels


def _collate_pose(samples):
    """Добавляет точки и их маски к батчу рамок и классов."""
    images, boxes, labels = _collate([sample[:3] for sample in samples])
    targets = torch.zeros((*labels.shape, 2), dtype=torch.float32)
    valid = torch.zeros(labels.shape, dtype=torch.bool)
    for index, (_, _, _, points, mask) in enumerate(samples):
        targets[index, :len(points)] = points
        valid[index, :len(mask)] = mask
    return images, boxes, labels, targets, valid


def make_loader(
    dataset_dir, split, batch_size, device, *, class_names, input_size,
    workers=0, pose=False,
):
    """Создаёт батчи RGB с рамками и, при необходимости, с точками."""
    dataset_type, collate = (
        (PoseDataset, _collate_pose) if pose else (CvatDataset, _collate)
    )
    return DataLoader(
        dataset_type(
            dataset_dir, split, class_names=class_names, input_size=input_size,
        ),
        batch_size=batch_size,
        shuffle=split == "train",
        collate_fn=collate,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=device.type == "cuda",
    )
