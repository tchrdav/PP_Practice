"""Pose окна: шесть точек границы и центр C; обучение и оценка без цели A."""

import json
import math

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import SequentialSampler

from .cvat_dataset import (
    CvatDataset,
    _collate,
    _image_layout,
    _transform_boxes,
)
from .Inference import (
    GROUND_TRUTH_COLOR,
    PREDICTION_COLOR,
    draw_boxes,
    ellipse_curve,
    fit_opening_ellipse,
    predict_image,
)
from .Train import (
    TrainableYolo26n,
    _detection_terms,
    _load_inference_weights,
    _match_detections,
    _run_epoch,
    restore_inference_model,
    save_best_weights,
    summarize_detections,
)

# Порядок целей фиксирован: шесть точек границы и последняя точка C.
# Тот же порядок используется при обучении, оценке и экспорте.
POINT_NAMES = tuple(f"opening_{i}" for i in range(1, 7)) + ("opening_center",)
# Число точек на одно кольцо, включая отдельный центр.
POINT_COUNT = 7
# Вес потери пригодности точек в общей потере Pose.
VISIBILITY_WEIGHT = 0.1


class OpeningPoseDataset(CvatDataset):
    """Читает 7 COCO keypoints; visibility=0 исключает точку из loss."""

    def __init__(self, root, split, *, class_names, input_size=(352, 640)):
        super().__init__(
            root, split, class_names=class_names, input_size=input_size
        )
        self._keypoints = []
        for (_, size, objects), annotations in zip(
            self.samples, self._sample_annotations, strict=True
        ):
            layout = _image_layout(size, input_size)
            boxes, _, keep = _transform_boxes(
                objects, size, layout, input_size
            )
            visible = [
                ann for ann, k in zip(annotations, keep, strict=True) if k
            ]
            boxes = boxes[keep].numpy()
            # targets хранит координаты относительно рамки для loss.
            # references сохраняет пиксельные эталоны для оценки ошибок.
            # valid отличает размеченную точку от заполнителя нулями.
            targets = np.zeros((len(visible), POINT_COUNT, 2), np.float32)
            valid = np.zeros((len(visible), POINT_COUNT), bool)
            references = np.zeros_like(targets)
            height, width = size
            sw, sh, dx, dy = layout
            scale = np.array([sw / width, sh / height], np.float32)
            for index, (ann, box) in enumerate(
                zip(visible, boxes, strict=True)
            ):
                raw = np.asarray(ann.get("keypoints", []), np.float32)
                if (
                    raw.shape != (POINT_COUNT * 3,)
                    or not np.isfinite(raw).all()
                ):
                    raise ValueError(
                        f"Объект {ann.get('id')}: "
                        "нужны 6 точек границы и центр C."
                    )
                points = raw.reshape(POINT_COUNT, 3)
                # Координаты проходят то же преобразование, что рамка:
                # масштабирование исходного кадра и обрезку либо поля.
                coordinates = points[:, :2] * scale + [dx, dy]
                references[index] = coordinates
                # visibility=0 и выход за подготовленный кадр исключают
                # координату из обучения. Такие точки не заменяются
                # центром рамки или ближайшей точкой на её границе.
                mask = (
                    (points[:, 2] > 0)
                    & (coordinates >= 0).all(1)
                    & (coordinates < input_size[::-1]).all(1)
                )
                # Левый верхний угол рамки соответствует (0, 0),
                # правый нижний — (1, 1). Размер кольца отделяется
                # от относительного расположения его семи точек.
                targets[index, mask] = (coordinates[mask] - box[:2]) / (
                    box[2:] - box[:2]
                )
                valid[index] = mask
            self._keypoints.append(
                (
                    torch.from_numpy(targets),
                    torch.from_numpy(valid),
                    references,
                )
            )

    def __getitem__(self, index):
        image, boxes, labels = super().__getitem__(index)
        targets, valid, _ = self._keypoints[index]
        return image, boxes, labels, targets, valid

    # Оценка использует исходные пиксельные цели, а не повторное
    # восстановление координат из относительных значений рамки.
    def reference_keypoints(self, index):
        return self._keypoints[index][2]


def _collate_opening(samples):
    # Базовая сборка батча уже определила M — максимум объектов.
    # Дополняем его целями [B, M, 7, 2] и масками [B, M, 7].
    images, boxes, labels = _collate([sample[:3] for sample in samples])
    targets = torch.zeros((*labels.shape, POINT_COUNT, 2), dtype=torch.float32)
    valid = torch.zeros((*labels.shape, POINT_COUNT), dtype=torch.bool)
    for index, (_, _, _, points, mask) in enumerate(samples):
        targets[index, : len(points)] = points
        valid[index, : len(mask)] = mask
    return images, boxes, labels, targets, valid


class OpeningPoseYolo26n(TrainableYolo26n):
    """Предсказывает рамку, класс и семь троек [x,y,логит пригодности]."""

    keypoint_names = POINT_NAMES
    point_count = POINT_COUNT
    point_parameters = POINT_COUNT * 3

    def __init__(self, class_names):
        super().__init__(class_names)
        # Каждая из трёх карт детектора получает лёгкую ветку Pose.
        # В одной позиции выдаются 7 троек: относительные x, y
        # и логит пригодности, всего 21 выходной канал.
        self.pose_heads = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(channels, 24, 1),
                nn.SiLU(),
                nn.Conv2d(24, 24, 3, padding=1, groups=24),
                nn.SiLU(),
                nn.Conv2d(24, self.point_parameters, 1),
            )
            for channels in (64, 128, 256)
        )
        # Начальное смещение шести точек образует контур внутри рамки,
        # а C располагается посередине. Это начальные значения головы,
        # а не дополнительная разметка и не ограничение после обучения.
        phase = torch.arange(6) * math.pi / 3 - math.pi / 2
        initial = torch.zeros(POINT_COUNT, 3)
        initial[:6, 0] = 0.5 + 0.43 * phase.cos()
        initial[:6, 1] = 0.5 + 0.43 * phase.sin()
        initial[6, :2] = 0.5
        initial[:, 2] = 2.0
        with torch.no_grad():
            for head in self.pose_heads:
                head[-1].weight.mul_(0.1)
                head[-1].bias.copy_(initial.flatten())

    def raw(self, images):
        features = self._features(images)
        distances, logits = self.head.raw(features)
        # Порядок позиций трёх карт совпадает с порядком детектора.
        # Форма результата [B, N, 21] позволяет затем выбрать точки
        # по тем же индексам, по которым выбраны рамки.
        points = torch.cat(
            [
                head(feature).flatten(2)
                for head, feature in zip(self.pose_heads, features)
            ],
            dim=2,
        ).transpose(1, 2)
        return distances, logits, points

    def decode(self, distances, logits, points):
        detections, anchors = self.head._decode_with_anchors(
            distances.float(), logits.float()
        )
        # Top-K уже выбрал рамки; берём точки из тех же позиций сетки,
        # чтобы они оставались привязаны к своему кольцу.
        indices = anchors.unsqueeze(-1).expand(-1, -1, self.point_parameters)
        chosen = (
            points.float()
            .gather(1, indices)
            .reshape(*anchors.shape, POINT_COUNT, 3)
        )
        start = detections[..., :2].unsqueeze(-2)
        size = (
            (detections[..., 2:4] - detections[..., :2])
            .clamp_min(0.001)
            .unsqueeze(-2)
        )
        # Из долей рамки получаем пиксели входного изображения сети.
        # Sigmoid применяется только к пригодности; x и y не зажимаются.
        coordinates = start + chosen[..., :2] * size
        return detections, coordinates, chosen[..., 2].sigmoid()

    @torch.no_grad()
    def initialize_from_best(self, weights_path):
        """Переносит общие веса, пропуская несовместимый выход старой A."""
        weights = dict(_load_inference_weights(weights_path, self.class_names))
        # Из детектора переносятся общие признаки и рамки. Если формы
        # выхода Pose не совпадают, остаётся новая инициализация головы.
        for name, value in self.state_dict().items():
            if name.startswith("pose_heads.") and (
                name not in weights or weights[name].shape != value.shape
            ):
                weights[name] = value
        if "stem.0.conv.weight" in weights:
            self._load_fused_weights(weights)
        else:
            self.load_state_dict(weights, strict=True)


def _opening_batch_loss(model, predictions, targets):
    distances, logits, raw_points = predictions
    boxes, labels, expected, valid = targets
    detection, class_loss, box_loss, matched = _detection_terms(
        model.head, distances, logits, boxes, labels
    )
    # Назначение рамок общее для детекции и Pose: координатная потеря
    # относится к той позиции, которая обучается находить этот объект.
    indices = matched.unsqueeze(-1).expand(-1, -1, model.point_parameters)
    chosen = (
        raw_points.float()
        .gather(1, indices)
        .reshape(*matched.shape, POINT_COUNT, 3)
    )
    objects = labels >= 0
    valid = valid & objects.unsqueeze(-1)
    errors = F.smooth_l1_loss(
        chosen[..., :2], expected, reduction="none"
    ).mean(-1)
    # Неизвестные координаты не участвуют в среднем: их нулевые
    # заполнители не должны притягивать прогноз к началу рамки.
    point_loss = (errors * valid).sum() / valid.sum().clamp_min(1)
    visibility = F.binary_cross_entropy_with_logits(
        chosen[..., 2], valid.float(), reduction="none"
    )
    # Пригодность обучается для всех семи точек реального объекта,
    # включая неразмеченные. Слоты дополнения батча исключаются.
    visibility_loss = (visibility * objects.unsqueeze(-1)).sum() / (
        objects.sum() * POINT_COUNT
    ).clamp_min(1)
    return (
        detection + point_loss + VISIBILITY_WEIGHT * visibility_loss,
        class_loss,
        box_loss,
        point_loss,
        visibility_loss,
    )


def run_opening_epoch(
    model,
    loader,
    device,
    amp_dtype,
    *,
    optimizer=None,
    scaler=None,
    progress=None,
):
    return _run_epoch(
        model,
        loader,
        device,
        amp_dtype,
        _opening_batch_loss,
        ("loss", "class_loss", "box_loss", "point_loss", "visibility_loss"),
        optimizer=optimizer,
        scaler=scaler,
        progress=progress,
    )


def save_opening_best(model, path, *, epoch, val_loss):
    """Сохраняет лучшие веса Pose тем же способом, что и детектор."""
    save_best_weights(model, path, epoch=epoch, val_loss=val_loss)


def load_opening_model(path, device, *, class_names, fuse=False):
    """Загружает модель шести точек границы и центра C."""
    weights = _load_inference_weights(path, class_names)
    model = OpeningPoseYolo26n(class_names)
    return restore_inference_model(model, weights, device, fuse=fuse)


def _point_metrics(errors, eligible, tolerances):
    # Каждая строка содержит ошибку в пикселях и долю диагонали рамки.
    # Пропуски представлены бесконечностью: в MAE они не входят,
    # но остаются в общем знаменателе PCK и ухудшают его.
    values = np.asarray(errors, float)
    finite = (
        values[np.isfinite(values[:, 0])] if len(values) else np.empty((0, 2))
    )
    px, relative = finite[:, 0], finite[:, 1]
    summary = dict(
        eligible=int(eligible),
        matched=len(finite),
        missed=int(eligible - len(finite)),
        MAE_px=float(px.mean()) if len(px) else None,
        median_px=float(np.median(px)) if len(px) else None,
        P95_px=float(np.percentile(px, 95)) if len(px) else None,
        MAE_relative=float(relative.mean()) if len(px) else None,
    )
    # all_curve учитывает все пригодные эталоны, found_curve — только
    # найденные точки. Это разделяет качество координат и пропуски.
    all_curve = [
        float(np.sum(relative <= t) / eligible) if eligible else None
        for t in tolerances
    ]
    found_curve = [
        float(np.mean(relative <= t)) if len(relative) else None
        for t in tolerances
    ]
    return summary, all_curve, found_curve


@torch.inference_mode()
def evaluate_opening_pose(
    path,
    loader,
    device,
    threshold=0.25,
    *,
    class_names,
    point_threshold=0.5,
    tolerances=None,
    progress=None,
):
    """Считает PCK границы и C, включая пропуски, и пригодность эллипса."""
    # Записи ошибок связываются с аннотациями по порядку кадров.
    # Перемешивание loader нарушило бы эту связь.
    if not isinstance(loader.sampler, SequentialSampler):
        raise ValueError("Для оценки нужен последовательный val/test loader.")
    if not 0 <= threshold <= 1 or not 0 <= point_threshold <= 1:
        raise ValueError("Пороги должны находиться в диапазоне 0–1.")
    tolerances = (
        np.linspace(0, 0.5, 51)
        if tolerances is None
        else np.asarray(tolerances, float)
    )
    if (
        not len(tolerances)
        or not np.isfinite(tolerances).all()
        or (tolerances < 0).any()
    ):
        raise ValueError("Нужны конечные неотрицательные допуски.")
    model = load_opening_model(path, device, class_names=class_names)
    records = []
    boundary_errors = []
    center_errors = []
    window_errors = []
    keypoint_errors = [[] for _ in POINT_NAMES]
    observations = [[] for _ in class_names]
    totals = np.zeros(len(class_names), int)
    image_index = 0
    ellipse_eligible = ellipse_valid = 0
    dataset = loader.dataset
    for images, boxes, labels, _, point_valid in loader:
        predictions, points, confidence = model.decode(
            *model.raw(images.to(device).float().div_(255))
        )
        predictions, points, confidence = (
            predictions.cpu(),
            points.cpu(),
            confidence.cpu(),
        )
        if not all(
            torch.isfinite(x).all() for x in [predictions, points, confidence]
        ):
            raise FloatingPointError(
                "Pose выдала неконечные координаты или оценки."
            )
        for batch_index, predicted in enumerate(predictions):
            present = labels[batch_index] >= 0
            gt_boxes = boxes[batch_index][present]
            gt_labels = labels[batch_index][present]
            matched = _match_detections(predicted, gt_boxes, gt_labels)
            selected = predicted[:, 4].numpy() >= threshold
            totals += np.bincount(
                gt_labels.numpy(), minlength=len(class_names)
            )
            for row, target in zip(predicted, matched):
                observations[int(row[5])].append((float(row[4]), target >= 0))
            path_frame, _, _ = dataset.samples[image_index]
            refs = dataset.reference_keypoints(image_index)
            annotations = dataset._sample_annotations[image_index]
            if len(annotations) != len(gt_boxes):
                raise ValueError(
                    "После подготовки исчезла рамка: "
                    "требуется явное сопоставление аннотаций."
                )
            for target, (ann, reference) in enumerate(
                zip(annotations, refs, strict=True)
            ):
                valid = point_valid[batch_index, target].numpy()
                candidates = np.flatnonzero((matched == target) & selected)
                is_matched = bool(len(candidates))
                diagonal = max(
                    float(
                        torch.linalg.vector_norm(
                            gt_boxes[target, 2:] - gt_boxes[target, :2]
                        )
                    ),
                    0.001,
                )
                # Пока кольцо или точка не найдены, ошибка остаётся inf.
                # Обнаружение рамки само по себе не означает, что все
                # координаты пригодны по point_threshold.
                error = np.full(POINT_COUNT, np.inf)
                usable = np.zeros(POINT_COUNT, bool)
                predicted_points = predicted_confidence = None
                if is_matched:
                    index = int(candidates[0])
                    predicted_points = points[batch_index, index].numpy()
                    predicted_confidence = confidence[
                        batch_index, index
                    ].numpy()
                    usable = valid & (predicted_confidence >= point_threshold)
                    error[usable] = np.linalg.norm(
                        predicted_points[usable] - reference[usable], axis=1
                    )
                for k in np.flatnonzero(valid[:6]):
                    boundary_errors.append([error[k], error[k] / diagonal])
                if valid[6]:
                    center_errors.append([error[6], error[6] / diagonal])
                # Знаменатель включает все пригодные эталоны точки,
                # в том числе пропущенные моделью.
                for k in np.flatnonzero(valid):
                    keypoint_errors[k].append([error[k], error[k] / diagonal])
                gt_ellipse = valid[:6].sum() >= 5
                if gt_ellipse:
                    ellipse_eligible += 1
                    # Окно считается попавшим в допуск, только если
                    # попали все размеченные точки его границы:
                    # поэтому используется максимальная ошибка.
                    window_errors.append(
                        float(np.max(error[:6][valid[:6]]) / diagonal)
                    )
                    if is_matched:
                        try:
                            fitted = fit_opening_ellipse(
                                predicted_points[:6],
                                predicted_confidence[:6] >= point_threshold,
                            )
                            if fitted["radial_residual"] <= 0.15:
                                ellipse_valid += 1
                        except (ValueError, np.linalg.LinAlgError, cv2.error):
                            pass
                finite = error[:6][np.isfinite(error[:6])]
                records.append(
                    dict(
                        sample_index=image_index,
                        annotation_id=ann["id"],
                        image=path_frame.relative_to(dataset.root).as_posix(),
                        color=class_names[int(gt_labels[target])],
                        reference_box=gt_boxes[target].tolist(),
                        reference_keypoints=reference.tolist(),
                        valid_keypoints=valid.tolist(),
                        matched=is_matched,
                        predicted_keypoints=predicted_points.tolist()
                        if is_matched
                        else None,
                        point_confidence=predicted_confidence.tolist()
                        if is_matched
                        else None,
                        errors_px=[
                            float(v) if math.isfinite(v) else None
                            for v in error
                        ],
                        boundary_mean_error_px=float(finite.mean())
                        if len(finite)
                        else None,
                    )
                )
            image_index += 1
        if progress is not None:
            progress(image_index, len(dataset))
    detection, per_class, detection_curves = summarize_detections(
        observations,
        totals,
        class_names,
        threshold,
    )
    boundary, pck, conditional = _point_metrics(
        boundary_errors, len(boundary_errors), tolerances
    )
    center, center_pck, _ = _point_metrics(
        center_errors, len(center_errors), tolerances
    )
    metrics = dict(
        frames=image_index,
        objects=int(totals.sum()),
        threshold=threshold,
        point_threshold=point_threshold,
        **detection,
        boundary=boundary,
        center=center,
        ellipse_eligible=ellipse_eligible,
        ellipse_valid=ellipse_valid,
        ellipse_valid_fraction=ellipse_valid / max(ellipse_eligible, 1),
    )
    curve = dict(
        tolerances=tolerances.tolist(),
        boundary_PCK_all=pck,
        boundary_PCK_matched=conditional,
        center_PCK_all=center_pck,
        window_PCK_all=[
            float(np.mean(np.asarray(window_errors) <= t))
            if window_errors
            else None
            for t in tolerances
        ],
    )
    per_keypoint = []
    for index, (name, errors) in enumerate(zip(POINT_NAMES, keypoint_errors)):
        summary, point_pck, _ = _point_metrics(errors, len(errors), tolerances)
        per_keypoint.append(
            dict(
                name=name,
                label="C" if index == 6 else str(index + 1),
                **summary,
                PCK_all=point_pck,
            )
        )
    return dict(
        metrics=metrics,
        curve=curve,
        records=records,
        per_class=per_class,
        detection_curves=detection_curves,
        per_keypoint=per_keypoint,
    )


def draw_opening_points(
    frame,
    points,
    usable=None,
    *,
    y_offset=0,
    color=GROUND_TRUTH_COLOR,
    thickness=2,
    radius=6,
):
    """Рисует границу и C одним цветом; неразмеченные точки пропускаются."""
    points = np.asarray(points, float).reshape(POINT_COUNT, 2).copy()
    points[:, 1] += y_offset
    usable = (
        np.ones(POINT_COUNT, bool)
        if usable is None
        else np.asarray(usable, bool)
    )
    usable = usable & np.isfinite(points).all(axis=1)
    # Соединяем противоположные точки границы. C имеет индекс 6
    # и рисуется отдельно; маска скрывает отсутствующие координаты.
    for first, second in [(0, 3), (1, 4), (2, 5)]:
        if usable[first] and usable[second]:
            start = tuple(np.rint(points[first]).astype(int))
            end = tuple(np.rint(points[second]).astype(int))
            cv2.line(frame, start, end, color, thickness)
    for index, point in enumerate(points):
        if not usable[index] or not np.isfinite(point).all():
            continue
        position = tuple(np.rint(point).astype(int))
        label = "C" if index == 6 else str(index + 1)
        cv2.circle(frame, position, radius, color, -1)
        cv2.putText(
            frame,
            label,
            (position[0] + radius, position[1] - radius),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color,
            thickness,
        )
    try:
        ellipse = fit_opening_ellipse(points[:6], usable[:6])
        if ellipse["radial_residual"] <= 0.15:
            curve = np.rint(ellipse_curve(ellipse)).astype(np.int32)
            cv2.polylines(frame, [curve], True, color, thickness)
    except (ValueError, np.linalg.LinAlgError, cv2.error):
        pass


@torch.inference_mode()
def compare_opening_sample(model, sample, threshold=0.25, point_threshold=0.5):
    """Рисует красный эталон и салатовый прогноз с одинаковой толщиной."""
    image, boxes, labels, expected, valid = sample
    reference = cv2.cvtColor(image.permute(1, 2, 0).numpy(), cv2.COLOR_RGB2BGR)
    predicted = reference.copy()
    draw_boxes(
        reference,
        boxes.numpy(),
        labels.numpy(),
        model.class_names,
        color=GROUND_TRUTH_COLOR,
        thickness=4,
    )
    # Цели датасета хранятся в долях рамки; возвращаем их в пиксели
    # для пары изображений «эталон — прогноз» одного масштаба.
    for box, points, mask in zip(boxes, expected, valid):
        pixels = box[:2] + points * (box[2:] - box[:2])
        draw_opening_points(reference, pixels.numpy(), mask.numpy())
    tensor = image[None].to(next(model.parameters()).device).float().div_(255)
    rows, points, confidence = predict_image(model, tensor, threshold)
    draw_boxes(
        predicted,
        rows[:, :4],
        rows[:, 5],
        model.class_names,
        rows[:, 4],
        color=PREDICTION_COLOR,
        thickness=4,
    )
    for coordinates, usable in zip(points, confidence):
        draw_opening_points(
            predicted,
            coordinates,
            usable >= point_threshold,
            color=PREDICTION_COLOR,
        )
    return cv2.cvtColor(reference, cv2.COLOR_BGR2RGB), cv2.cvtColor(
        predicted, cv2.COLOR_BGR2RGB
    )


def export_opening_onnx(weights_path, destination, class_names):
    """Экспортирует рамки, классы, координаты точек и их пригодность."""
    from .Export import OpeningExportHead, _export_onnx

    model = load_opening_model(
        weights_path, torch.device("cpu"), class_names=class_names
    )
    # Экспорт сохраняет порядок точек и смысл координат. Декодирование
    # относительных x, y по рамкам выполняется уже после сырых выходов.
    metadata = {
        "keypoint_names": json.dumps(POINT_NAMES),
        "center_index": "6",
        "opening_points": "x1,y1,...,x6,y6,cx,cy in bbox-relative units",
    }
    return _export_onnx(OpeningExportHead(model), destination, metadata)
