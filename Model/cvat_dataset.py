"""Подготавливает изображения и рамки CVAT для PyTorch."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def _read_annotations(dataset_dir):
    """Загружает общую разметку изображений, объектов и классов."""
    # Используется COCO-разметка: images, annotations и categories.
    # Путь к изображению берётся из images, рамки — из annotations.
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
    # Порядок классов должен совпадать у датасета, весов и подписей.
    # Сортировка по ID COCO сохраняет его при повторных загрузках.
    return dict(sorted(categories.items()))


def load_class_names(dataset_dir):
    """Возвращает имена классов в порядке возрастания их ID в CVAT."""
    return tuple(_read_categories(_read_annotations(dataset_dir)).values())


def _image_layout(size, input_size):
    """Возвращает размер после масштабирования и смещение по осям."""
    height, width = size
    out_h, out_w = input_size
    # Размеры входа заданы как (высота, ширина), координаты — как (x, y).
    # Для видео 16:9 используется центральная обрезка: при входе
    # 352×640 сначала получается 360×640, затем убираются 8 строк.
    if width * 9 == height * 16:
        return out_w, out_h + 8, 0, -4

    # Остальные пропорции вписываются без растяжения; оставшееся место
    # станет полями. Смещения dx, dy нужны также для разметки.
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
    prepared[dy : dy + scaled_h, dx : dx + scaled_w] = resized
    return prepared, layout


def _transform_boxes(objects, size, layout, input_size):
    """Переводит рамки в пиксели входа и отмечает видимые объекты."""
    height, width = size
    out_h, out_w = input_size
    scaled_w, scaled_h, dx, dy = layout
    # Каждый объект содержит [x1, y1, x2, y2, индекс класса].
    # К рамкам применяются те же масштаб и сдвиг, что к изображению.
    rows = torch.tensor(objects, dtype=torch.float32).reshape(-1, 5)
    x1, y1, x2, y2, labels = rows.unbind(dim=1)
    x1 = (x1 * (scaled_w / width) + dx).clamp(0, out_w)
    x2 = (x2 * (scaled_w / width) + dx).clamp(0, out_w)
    y1 = (y1 * (scaled_h / height) + dy).clamp(0, out_h)
    y2 = (y2 * (scaled_h / height) + dy).clamp(0, out_h)
    # Полностью обрезанные рамки исключаются. Эта же маска в Pose
    # исключает точки соответствующего объекта, сохраняя их порядок.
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
        # ID категории COCO может начинаться с 1 и иметь пропуски.
        # Для выхода сети преобразуем его в непрерывный индекс класса.
        class_ids = {
            key: names.index(name) for key, name in categories.items()
        }

        # Сохраняем порядок объектов для рамок и ключевых точек.
        targets = {}
        for ann in coco["annotations"]:
            if not ann.get("iscrowd", 0):
                targets.setdefault(ann["image_id"], []).append(ann)

        # При создании датасета читается только описание файлов.
        # Сами JPEG декодируются при обращении к __getitem__.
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
            objects,
            size,
            layout,
            self.input_size,
        )
        # OpenCV использует BGR/HWC, сеть — RGB/CHW. Здесь остаётся
        # uint8; перевод в float и деление на 255 выполняются в эпохе.
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(rgb).permute(2, 0, 1)
        return image, boxes[keep], labels[keep]


def _collate(samples):
    """Собирает кадры и дополняет списки объектов меткой −1."""
    images, frames, classes = zip(*samples)
    # У кадров разное число объектов, а батчу нужны общие размеры:
    # изображения [B, 3, H, W], рамки [B, M, 4], классы [B, M].
    # Хотя бы один слот нужен и для батча только с фоновыми кадрами.
    count = max(1, max(map(len, frames)))
    boxes = torch.zeros((len(images), count, 4), dtype=torch.float32)
    # Метка -1 обозначает дополнение до M, а не класс объекта.
    # Функции потерь и оценки отбрасывают такие позиции по маске.
    labels = torch.full((len(images), count), -1, dtype=torch.long)
    for index, (frame_boxes, frame_labels) in enumerate(zip(frames, classes)):
        boxes[index, : len(frame_boxes)] = frame_boxes
        labels[index, : len(frame_labels)] = frame_labels
    return torch.stack(images), boxes, labels
