"""Подготавливает кадры сравнения и записывает видео с разметкой."""

import errno
import math
import sys
from pathlib import Path
from shutil import move
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch


def draw_boxes(
    frame, boxes, labels, class_names, scores=None, y_offset=0, *,
    target_points=None,
):
    """Рисует рамки xyxy на кадре BGR и возвращает число рамок.

    Смещение по вертикали возвращает координаты с обрезанного входа
    модели к исходному видео. Для эталонной разметки scores не нужны.
    target_points задаёт точку A для каждой отображаемой рамки.
    """
    colors = ((45, 55, 240), (65, 215, 75), (245, 145, 55),
              (30, 220, 240), (210, 95, 245))  # Цвета классов в BGR.
    height, width = frame.shape[:2]
    bounds = (width - 1, height - 1) * 2
    count = 0
    for index, (box, label) in enumerate(zip(boxes, labels)):
        coords = np.asarray(box) + (0, y_offset, 0, y_offset)
        x1, y1, x2, y2 = np.rint(np.clip(coords, 0, bounds)).astype(int)
        if x2 <= x1 or y2 <= y1:
            continue
        label = int(label)
        color = colors[label % len(colors)]
        caption = class_names[label]
        if scores is not None:
            caption += f" {float(scores[index]):.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        position = (x1, max(16, y1 - 5))
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, caption, position, font, 0.55, (0, 0, 0), 3)
        cv2.putText(frame, caption, position, font, 0.55, color, 1)
        if target_points is not None:
            _draw_target_point(frame, target_points[index], y_offset)
        count += 1
    return count


def _draw_target_point(frame, point, y_offset):
    """Рисует точку A, ограничивая её положение границами кадра."""
    if point is None:
        return
    coords = np.asarray(point, dtype=np.float64)
    if coords.shape != (2,) or not np.isfinite(coords).all():
        return

    # Переводим точку в координаты исходного кадра и ограничиваем краем.
    height, width = frame.shape[:2]
    x, y = np.clip(coords + (0, y_offset), 0, (width - 1, height - 1))
    center = (round(x), round(y))
    cv2.circle(frame, center, 9, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(frame, center, 6, (0, 255, 255), -1, cv2.LINE_AA)


def _draw_predictions(
    model, image, frame, threshold, y_offset=0, *, include_target=False,
):
    """Рисует прошедшие порог рамки и при необходимости точки A."""
    if include_target:
        detections, targets = model.decode(*model.raw(image))
    else:
        detections, targets = model(image), None
    rows = detections[0]
    visible = rows[:, 4] >= threshold
    points = targets[0, visible].cpu().numpy() if targets is not None else None
    rows = rows[visible].cpu().numpy()
    return draw_boxes(
        frame, rows[:, :4], rows[:, 5], model.class_names, rows[:, 4],
        y_offset=y_offset, target_points=points,
    )


def _draw_pose_predictions(model, image, frame, threshold, y_offset=0):
    """Добавляет к рамкам предсказанную точку A."""
    return _draw_predictions(
        model, image, frame, threshold, y_offset, include_target=True,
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
                rgb = cv2.cvtColor(
                    frame[top:top + input_height], cv2.COLOR_BGR2RGB
                )
                image = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
                image = image.to(
                    device=device, dtype=torch.float32,
                    memory_format=torch.contiguous_format,
                ).div_(255)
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
