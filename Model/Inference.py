"""Подготавливает кадры сравнения и записывает видео с разметкой."""

import errno
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from shutil import move
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from .cvat_dataset import prepare_input_frame


@dataclass(frozen=True)
class FrameDetection:
    """Параметры объекта, нарисованного на исходном кадре."""

    class_name: str
    score: float | None
    point: tuple[int, int] | None


def draw_boxes(
    frame, boxes, labels, class_names, scores=None, y_offset=0, *,
    target_points=None,
):
    """Рисует рамки xyxy на кадре BGR и возвращает число рамок.

    Смещение по вертикали возвращает координаты с обрезанного входа
    модели к исходному видео. Для эталонной разметки scores не нужны.
    target_points задаёт точку A для каждой отображаемой рамки.
    """
    return len(_paint_boxes(
        frame, boxes, labels, class_names, scores, y_offset,
        target_points=target_points,
    ))


def _paint_boxes(
    frame, boxes, labels, class_names, scores, y_offset, *, target_points,
):
    """Рисует видимые объекты и возвращает сведения о каждой рамке."""
    colors = ((45, 55, 240), (65, 215, 75), (245, 145, 55),
              (30, 220, 240), (210, 95, 245))  # Цвета классов в BGR.
    height, width = frame.shape[:2]
    bounds = (width - 1, height - 1) * 2
    drawn = []
    for index, (box, label) in enumerate(zip(boxes, labels)):
        coords = np.asarray(box) + (0, y_offset, 0, y_offset)
        x1, y1, x2, y2 = np.rint(np.clip(coords, 0, bounds)).astype(int)
        if x2 <= x1 or y2 <= y1:
            continue
        label = int(label)
        color = colors[label % len(colors)]
        class_name = class_names[label]
        score = float(scores[index]) if scores is not None else None
        caption = class_name if score is None else f"{class_name} {score:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        position = (x1, max(16, y1 - 5))
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, caption, position, font, 0.55, (0, 0, 0), 3)
        cv2.putText(frame, caption, position, font, 0.55, color, 1)
        point = None
        if target_points is not None:
            point = _draw_target_point(frame, target_points[index], y_offset)
        drawn.append(FrameDetection(class_name, score, point))
    return drawn


def _draw_target_point(frame, point, y_offset):
    """Рисует точку A и возвращает её координаты с учётом границ."""
    if point is None:
        return None
    coords = np.asarray(point, dtype=np.float64)
    if coords.shape != (2,) or not np.isfinite(coords).all():
        return None

    # Переводим точку в координаты исходного кадра и ограничиваем краем.
    height, width = frame.shape[:2]
    x, y = np.clip(coords + (0, y_offset), 0, (width - 1, height - 1))
    center = (round(x), round(y))
    cv2.circle(frame, center, 9, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(frame, center, 6, (0, 255, 255), -1, cv2.LINE_AA)
    return center


def _predict_rows(model, image, threshold, *, include_target):
    """Возвращает рамки и точки, прошедшие порог уверенности."""
    if include_target:
        detections, targets = model.decode(*model.raw(image))
    else:
        detections, targets = model(image), None
    rows = detections[0]
    visible = rows[:, 4] >= threshold
    points = targets[0, visible].cpu().numpy() if targets is not None else None
    return rows[visible].cpu().numpy(), points


@torch.inference_mode()
def make_pose_frame_predictor(model, *, opening=False):
    """Создаёт предиктор CUDA Graph или возвращает None без захвата."""
    device = model.head.grid.device
    if device.type != "cuda":
        return None

    try:
        with torch.cuda.device(device):
            static_input = torch.zeros(
                model.input_shape, device=device, dtype=torch.float32,
            )
            current = torch.cuda.current_stream(device)
            warmup = torch.cuda.Stream(device=device)
            warmup.wait_stream(current)
            # Прогреваем операции CUDA на отдельном потоке перед захватом.
            with torch.cuda.stream(warmup):
                for _ in range(4):
                    model.decode(*model.raw(static_input))
            current.wait_stream(warmup)
            current.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = model.decode(*model.raw(static_input))
                if opening:
                    detections, points, confidence = outputs
                    packed = torch.cat((detections[0], points[0].flatten(1), confidence[0]), dim=1)
                else:
                    detections, points = outputs
                    packed = torch.cat((detections[0], points[0]), dim=1)
            graph.replay()
            current.synchronize()
    except RuntimeError:
        return None

    @torch.inference_mode()
    def predict(image, threshold):
        with torch.cuda.device(model.head.grid.device):
            static_input.copy_(image)
            graph.replay()
            values = packed.cpu().numpy()

        # Один массив фиксированной формы передаём на CPU и фильтруем.
        visible = values[values[:, 4] >= threshold]
        if opening:
            return visible[:, :6], visible[:, 6:20].reshape(-1, 7, 2), visible[:, 20:27]
        return visible[:, :6], visible[:, 6:]

    return predict


def _draw_predictions(
    model, image, frame, threshold, y_offset=0, *, include_target=False,
):
    """Рисует прошедшие порог рамки и при необходимости точки A."""
    rows, points = _predict_rows(
        model, image, threshold, include_target=include_target,
    )
    return draw_boxes(
        frame, rows[:, :4], rows[:, 5], model.class_names, rows[:, 4],
        y_offset=y_offset, target_points=points,
    )


def _draw_pose_predictions(model, image, frame, threshold, y_offset=0):
    """Добавляет к рамкам предсказанную точку A."""
    return _draw_predictions(
        model, image, frame, threshold, y_offset, include_target=True,
    )


def _video_tensor(frame, device):
    """Преобразует входной кадр OpenCV в нормализованный RGB-тензор."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
    return image.to(
        device=device, dtype=torch.float32,
        memory_format=torch.contiguous_format,
    ).div_(255)


@torch.inference_mode()
def annotate_pose_frame(
    model, frame, threshold=0.25, *, predictor=None,
) -> list[FrameDetection]:
    """Наносит рамки и точки A и возвращает список нарисованных объектов."""
    prepared, layout = prepare_input_frame(frame, model.input_shape[2:])
    image = _video_tensor(prepared, model.head.grid.device)
    if predictor is None:
        rows, points = _predict_rows(
            model, image, threshold, include_target=True,
        )
    else:
        rows, points = predictor(image, threshold)
    scaled_w, scaled_h, dx, dy = layout
    height, width = frame.shape[:2]
    scale = (scaled_w / width, scaled_h / height)
    offset = (dx, dy)
    # Возвращаем координаты из входа сети в пиксели исходного видео.
    boxes = (rows[:, :4] - offset * 2) / (scale * 2)
    if points is not None:
        points = (points - offset) / scale
    return _paint_boxes(
        frame, boxes, rows[:, 5], model.class_names, rows[:, 4], 0,
        target_points=points,
    )


@torch.inference_mode()
def compare_with_cvat(detector, sample, threshold=0.25):
    """Возвращает два RGB-кадра с разметкой CVAT и предсказаниями."""
    image, boxes, labels = sample
    rgb = image.permute(1, 2, 0).numpy()
    reference = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    predicted = reference.copy()

    # Рамки CVAT и модели относятся к одному размеру входного кадра.
    draw_boxes(reference, boxes, labels, detector.class_names)
    device = detector.head.grid.device
    batch = image[None].to(device, dtype=torch.float32).div_(255)
    rows = detector(batch)[0]
    visible = rows[rows[:, 4] >= threshold].cpu().numpy()
    draw_boxes(
        predicted, visible[:, :4], visible[:, 5], detector.class_names,
        visible[:, 4],
    )
    return (
        cv2.cvtColor(reference, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(predicted, cv2.COLOR_BGR2RGB),
    )


@torch.inference_mode()
def write_annotated_video(
    model, source, destination, threshold=0.25, *, progress=None,
    render_frame=None,
):
    """Записывает MP4 с рамками в размере исходного видео.

    Возвращает число обработанных кадров и нарисованных рамок.
    Частота кадров сохраняется, видео кодируется в H.264.
    Обработчик progress получает число записанных и общее число кадров.
    Если длина видео неизвестна, общее число передаётся как None.
    render_frame позволяет отрисовать дополнительные выходы модели.
    """
    destination = Path(destination)
    if render_frame is None:
        render_frame = _draw_predictions
    device = model.head.grid.device
    _, _, input_height, input_width = model.input_shape
    frames = detections = 0
    with TemporaryDirectory(prefix="yolo26n_video_") as scratch:
        temporary = Path(scratch) / destination.name
        capture = cv2.VideoCapture(str(source))
        writer = None
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
                raise RuntimeError(f"Не удалось открыть видео — {source}")
            if width != input_width or height not in (input_height, 360):
                size = f"{width}×{height}"
                raise ValueError(f"Неожиданный размер видео — {size}")

            # У кадра 640×360 срезаем по 4 строки, как на плате.
            top = (height - input_height) // 2
            # На Windows H.264 кодируется через Media Foundation.
            backend = cv2.CAP_MSMF if sys.platform == "win32" else cv2.CAP_ANY
            writer = cv2.VideoWriter(
                str(temporary), backend, cv2.VideoWriter_fourcc(*"avc1"),
                fps, (width, height),
            )
            if not writer.isOpened():
                raise RuntimeError(
                    "OpenCV не смог открыть MP4 с кодеком H.264."
                )

            if progress is not None:
                frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
                total = (
                    int(frame_count)
                    if math.isfinite(frame_count) and frame_count >= 1
                    else None
                )
                progress(0, total)

            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                image = _video_tensor(frame[top:top + input_height], device)
                count = render_frame(model, image, frame, threshold, top)
                writer.write(frame)
                frames += 1
                detections += count
                if progress is not None:
                    progress(frames, total)
        finally:
            capture.release()
            if writer is not None:
                writer.release()
        if not frames:
            raise RuntimeError("В видео не удалось прочитать ни одного кадра.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            temporary.replace(destination)
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            move(temporary, destination)
    return frames, detections


def write_pose_video(
    model, source, destination, threshold=0.25, *, progress=None,
):
    """Записывает исходный поток с рамками и жёлтыми точками A."""
    return write_annotated_video(
        model, source, destination, threshold, progress=progress,
        render_frame=_draw_pose_predictions,
    )
