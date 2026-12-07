"""Общая отрисовка, подготовка кадров и быстрый инференс моделей."""

import cv2
import numpy as np
import torch

from .cvat_dataset import prepare_input_frame

GROUND_TRUTH_COLOR = (0, 0, 255)  # Красная эталонная разметка, BGR.
PREDICTION_COLOR = (0, 255, 128)  # Ярко-салатовый прогноз, BGR.
CLASS_COLORS = (
    (45, 55, 240),
    (65, 215, 75),
    (245, 145, 55),
    (30, 220, 240),
    (210, 95, 245),
)


def draw_boxes(
    frame, boxes, labels, class_names, scores=None, *, color=None, thickness=2
):
    """Рисует рамки и подписи классов в пикселях текущего кадра."""
    # Рамки уже должны быть в координатах рисуемого кадра.
    # Ограничение границ здесь относится только к отображению.
    height, width = frame.shape[:2]
    drawn = 0
    for index, (box, label) in enumerate(zip(boxes, labels)):
        x1, y1, x2, y2 = np.rint(
            np.clip(box, 0, (width - 1, height - 1) * 2)
        ).astype(int)
        if x2 <= x1 or y2 <= y1:
            continue
        label = int(label)
        draw_color = (
            CLASS_COLORS[label % len(CLASS_COLORS)] if color is None else color
        )
        caption = class_names[label]
        if scores is not None:
            caption += f" {float(scores[index]):.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), draw_color, thickness)
        position = (x1, max(16, y1 - 5))
        cv2.putText(
            frame,
            caption,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            3,
        )
        cv2.putText(
            frame,
            caption,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            draw_color,
            1,
        )
        drawn += 1
    return drawn


def frame_tensor(frame, device):
    """Переводит кадр BGR в нормализованный RGB-тензор NCHW."""
    # Из [H, W, 3] uint8 получаем [1, 3, H, W] float в диапазоне 0–1.
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return (
        torch.from_numpy(rgb)
        .permute(2, 0, 1)[None]
        .to(device)
        .float()
        .div_(255)
    )


def _prediction_tensor(model, image):
    """Упаковывает все выходы для одной передачи с GPU на CPU."""
    if hasattr(model, "pose_heads"):
        detections, points, confidence = model.decode(*model.raw(image))
        # Для семи точек строка содержит 6 полей детекции, 14 координат
        # и 7 вероятностей пригодности. Одна передача уменьшает
        # число синхронизаций GPU с CPU при обработке видео.
        return torch.cat((detections, points.flatten(-2), confidence), dim=-1)
    return model(image)


@torch.inference_mode()
def make_frame_predictor(model):
    """Захватывает CUDA Graph; на CPU оставляет обычный прогон."""
    device = next(model.parameters()).device
    if device.type != "cuda":
        return None
    try:
        with torch.cuda.device(device):
            # CUDA Graph повторяет один набор операций с фиксированными
            # адресами тензоров. Для нового кадра меняется содержимое
            # static_input, а не структура вычислений.
            static_input = torch.zeros(model.input_shape, device=device)
            current = torch.cuda.current_stream(device)
            warmup = torch.cuda.Stream(device=device)
            # Прогрев на отдельном потоке завершает подготовку CUDA
            # до захвата графа, не включая её в повторяемый проход.
            warmup.wait_stream(current)
            with torch.cuda.stream(warmup):
                for _ in range(4):
                    _prediction_tensor(model, static_input)
            current.wait_stream(warmup)
            current.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                packed = _prediction_tensor(model, static_input)
            graph.replay()
            current.synchronize()
    except RuntimeError:
        return None

    @torch.inference_mode()
    def predict(image):
        with torch.cuda.device(device):
            # packed принадлежит захваченному графу; перенос на CPU
            # возвращает результат именно текущего повторения.
            static_input.copy_(image)
            graph.replay()
            return packed[0].cpu().numpy()

    return predict


@torch.inference_mode()
def predict_image(model, image, threshold=0.25, *, predictor=None):
    """Возвращает прошедшие порог рамки, точки и пригодность точек."""
    values = (
        predictor(image)
        if predictor
        else _prediction_tensor(model, image)[0].cpu().numpy()
    )
    # Порог одинаков для обычного и захваченного прогона.
    # У детектора нет точек, поэтому возвращаются два значения None.
    values = values[values[:, 4] >= threshold]
    rows = values[:, :6]
    if not hasattr(model, "point_count"):
        return rows, None, None
    count = model.point_count
    points = values[:, 6 : 6 + 2 * count].reshape(-1, count, 2)
    confidence = values[:, 6 + 2 * count :]
    return rows, points, confidence


@torch.inference_mode()
def predict_frame(model, frame, threshold=0.25, *, predictor=None):
    """Возвращает прогнозы в координатах исходного видео."""
    prepared, layout = prepare_input_frame(frame, model.input_shape[2:])
    image = frame_tensor(prepared, next(model.parameters()).device)
    rows, points, confidence = predict_image(
        model, image, threshold, predictor=predictor
    )
    # Выход сети относится к подготовленному входу. Обратный сдвиг
    # и масштаб возвращают рамки и точки в пиксели исходного видео,
    # включая случай центральной обрезки с отрицательным dy.
    scaled_w, scaled_h, dx, dy = layout
    height, width = frame.shape[:2]
    scale = np.array((scaled_w / width, scaled_h / height))
    offset = np.array((dx, dy))
    rows[:, :4] = (rows[:, :4] - np.tile(offset, 2)) / np.tile(scale, 2)
    if points is not None:
        points = (points - offset) / scale
    return rows, points, confidence


@torch.inference_mode()
def compare_with_cvat(detector, sample, threshold=0.25):
    """Готовит кадры с эталонными и предсказанными рамками."""
    image, boxes, labels = sample
    reference = cv2.cvtColor(image.permute(1, 2, 0).numpy(), cv2.COLOR_RGB2BGR)
    predicted = reference.copy()
    draw_boxes(reference, boxes.numpy(), labels.numpy(), detector.class_names)
    tensor = (
        image[None].to(next(detector.parameters()).device).float().div_(255)
    )
    rows, _, _ = predict_image(detector, tensor, threshold)
    draw_boxes(
        predicted, rows[:, :4], rows[:, 5], detector.class_names, rows[:, 4]
    )
    return cv2.cvtColor(reference, cv2.COLOR_BGR2RGB), cv2.cvtColor(
        predicted, cv2.COLOR_BGR2RGB
    )


def fit_opening_ellipse(points, usable=None):
    """Строит эллипс по минимум пяти точкам границы, без центральной C."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    valid = np.isfinite(points).all(axis=1)
    if usable is not None:
        valid &= np.asarray(usable, dtype=bool).reshape(-1)
    points = points[valid]
    if len(points) < 5 or len(np.unique(points, axis=0)) < 5:
        raise ValueError(
            "Для эллипса нужны минимум пять различных точек границы."
        )
    # В эллипс входят только пригодные точки границы. Центр C
    # предсказывается отдельно и не должен стягивать к себе границу.
    # OpenCV возвращает полные длины осей и угол поворота в градусах.
    center, axes, angle = cv2.fitEllipseDirect(points.astype(np.float32))
    if min(axes) <= 0.01 or max(axes) > 100000:
        raise ValueError("Точки не задают устойчивый эллипс.")
    phase = np.deg2rad(angle)
    rotation = np.array(
        [[np.cos(phase), -np.sin(phase)], [np.sin(phase), np.cos(phase)]]
    )
    # Матрица shape хранит квадраты полуосей с учётом поворота.
    # Её собственные значения и векторы задают размеры и направления.
    shape = rotation @ np.diag((np.asarray(axes) / 2) ** 2) @ rotation.T
    center = np.asarray(center)
    delta = points - center
    # После приведения к единичному кругу хорошая точка имеет радиус 1.
    # Среднее отклонение радиуса оценивает согласованность точек
    # с эллипсом, а не физическую точность плоскости в пространстве.
    radius = np.sqrt(
        np.maximum(
            np.einsum(
                "ni,ij,nj->n",
                delta,
                np.linalg.inv(shape),
                delta,
            ),
            0,
        )
    )
    return dict(
        center=center,
        shape=shape,
        axes=np.asarray(axes),
        angle_deg=float(angle),
        point_count=len(points),
        radial_residual=float(np.mean(np.abs(radius - 1))),
    )


def ellipse_curve(ellipse, count=96):
    """Возвращает точки эллипса для отрисовки."""
    # Масштабируем единичную окружность по полуосям, поворачиваем
    # и переносим в центр: так получается контур для cv2.polylines.
    values, vectors = np.linalg.eigh(ellipse["shape"])
    phase = np.arange(count) * 2 * np.pi / count
    circle = np.stack([np.cos(phase), np.sin(phase)], axis=1)
    return ellipse["center"] + circle @ (vectors * np.sqrt(values)).T
