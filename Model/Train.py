"""Обучение, оценка и инференс YOLO26n средствами PyTorch."""

import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

from .yolo26n import Yolo26nRings, _Conv


def _check_class_names(state, class_names):
    """Проверяет порядок классов у весов с метаданными."""
    saved_names = state.get("class_names")
    if saved_names is not None and tuple(saved_names) != tuple(class_names):
        raise ValueError(
            f"Порядок классов в весах {tuple(saved_names)} отличается "
            f"от порядка классов датасета {tuple(class_names)}."
        )


def _load_inference_weights(weights_path, class_names):
    """Читает новые и прежние файлы с весами для инференса."""
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    _check_class_names(state, class_names)
    return state.get("weights", state.get("model", state))


class TrainableYolo26n(Yolo26nRings):
    """Вариант YOLO26n для обучения на батчах.

    Перед активацией свёрток BatchNorm стабилизирует обучение
    со случайных весов. Сеть возвращает расстояния и логиты
    формата [B, 4620, 4] и [B, 4620, C], где C — число классов.
    При экспорте BatchNorm объединяется со свёртками.
    """

    def __init__(self, class_names):
        super().__init__(class_names)
        for block in tuple(self.modules()):
            if isinstance(block, _Conv):
                conv = block.conv
                norm = nn.BatchNorm2d(conv.out_channels)
                block.conv = nn.Sequential(conv, norm)

        # Низкая уверенность фона и положительные начальные размеры.
        for box_branch, class_branch in zip(
            self.head.one2one_cv2, self.head.one2one_cv3
        ):
            nn.init.constant_(box_branch[-1].bias, 1.0)
            nn.init.constant_(class_branch[-1].bias, math.log(0.01 / 0.99))
        self.requires_grad_(True).train()

    def forward(self, images):
        """Обрабатывает батч RGB и возвращает предсказания до Top-K."""
        return self.raw(images)

    def raw(self, images):
        """Возвращает сырые предсказания рамок и классов."""
        return self.head.raw(self._features(images))

    @torch.no_grad()
    def initialize_from_best(self, weights_path):
        """Восстанавливает обучаемую модель из весов для инференса."""
        weights = _load_inference_weights(weights_path, self.class_names)
        self._load_fused_weights(weights)

    @torch.no_grad()
    def _load_fused_weights(self, weights):
        """Разворачивает слитые свёртки с тождественным BatchNorm."""
        weights = dict(weights)
        for name, block in self.named_modules():
            if not isinstance(block, _Conv):
                continue
            _, norm = block.conv
            prefix = f"{name}.conv."
            for key in ("weight", "bias"):
                weights[f"{prefix}0.{key}"] = weights.pop(prefix + key)
            weights[prefix + "1.weight"] = torch.full_like(
                norm.weight, math.sqrt(1 + norm.eps)
            )
            weights[prefix + "1.bias"] = torch.zeros_like(norm.bias)
            weights[prefix + "1.running_mean"] = torch.zeros_like(
                norm.running_mean
            )
            weights[prefix + "1.running_var"] = torch.ones_like(
                norm.running_var
            )
            weights[prefix + "1.num_batches_tracked"] = torch.zeros_like(
                norm.num_batches_tracked
            )
        self.load_state_dict(weights, strict=True)

    @torch.no_grad()
    def inference_weights(self):
        """Возвращает CPU-веса для строгой загрузки в Yolo26nRings."""
        weights = {
            key: value.detach().cpu().clone()
            for key, value in self.state_dict().items()
        }
        for name, block in self.named_modules():
            if isinstance(block, _Conv):
                conv, norm = block.conv
                # Слияние использует накопленные статистики BatchNorm.
                fused = fuse_conv_bn_eval(conv.eval(), norm.eval())
                prefix = f"{name}.conv."
                for key in tuple(weights):
                    if key.startswith(prefix):
                        del weights[key]
                weights[prefix + "weight"] = fused.weight.detach().cpu()
                weights[prefix + "bias"] = fused.bias.detach().cpu()
                conv.train(block.training)
                norm.train(block.training)
        return weights


def _point_coordinates(boxes, points):
    """Переводит точки A из долей рамки в пиксели входного кадра."""
    starts = boxes[..., :2]
    sizes = (boxes[..., 2:] - starts).clamp_min(1e-3)
    return starts + points * sizes


class PoseYolo26n(TrainableYolo26n):
    """Предсказывает рамку, класс кольца и целевую точку A.

    Ветка Pose использует карты P3, P4 и P5. Для каждой позиции
    она выдаёт две координаты относительно рамки. При декодировании
    точку переводим в пиксели и сопоставляем с выбранной рамкой.
    """

    point_parameters = 2  # Координаты Ax и Ay.

    def __init__(self, class_names):
        super().__init__(class_names)
        # На всех масштабах точки предсказываются по тем же признакам.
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
        # Начальное приближение — точка ближе к нижней стороне рамки.
        with torch.no_grad():
            for output in self.pose_heads:
                output[-1].weight.mul_(0.1)
                output[-1].bias.copy_(torch.tensor((0.5, 0.8)))

    def raw(self, images):
        """Возвращает сырые рамки, логиты классов и координаты точек."""
        features = self._features(images)
        distances, logits = self.head.raw(features)
        points = torch.cat([
            head(feature).flatten(2)
            for head, feature in zip(self.pose_heads, features)
        ], dim=2).transpose(1, 2)
        return distances, logits, points

    def decode(self, distances, logits, points):
        """Привязывает точки A к тем же кандидатам, что и рамки."""
        detections, anchors = self.head._decode_with_anchors(
            distances.float(), logits.float(),
        )
        indices = anchors.unsqueeze(-1).expand(-1, -1, self.point_parameters)
        chosen = points.float().gather(1, indices)
        return detections, _point_coordinates(detections[..., :4], chosen)

    @torch.no_grad()
    def initialize_from_best(self, weights_path):
        """Загружает веса Pose или переносит общие слои детектора."""
        weights = _load_inference_weights(weights_path, self.class_names)
        if not any(name.startswith("pose_heads.") for name in weights):
            weights.update({
                name: value for name, value in self.state_dict().items()
                if name.startswith("pose_heads.")
            })
        self._load_fused_weights(weights)


def _iou(first, second):
    """Вычисляет IoU пар рамок xyxy с поддержкой broadcasting."""
    near = torch.maximum(first[..., :2], second[..., :2])
    far = torch.minimum(first[..., 2:], second[..., 2:])
    intersection = (far - near).clamp_min(0).prod(dim=-1)
    area_first = (first[..., 2:] - first[..., :2]).clamp_min(0).prod(dim=-1)
    area_second = (second[..., 2:] - second[..., :2]).clamp_min(0).prod(dim=-1)
    return intersection / (area_first + area_second - intersection).clamp_min(
        1e-6
    )


@torch.no_grad()
def _match(centers, predicted, logits, boxes, labels):
    """Назначает каждой рамке одну свободную позицию сетки."""
    used = torch.zeros_like(logits[..., 0], dtype=torch.bool)
    indices = []
    for target, label in zip(boxes.unbind(1), labels.unbind(1)):
        low, high = target[:, None, :2], target[:, None, 2:]
        delta = (centers - (low + high) / 2).square().sum(dim=-1)
        inside = ((centers >= low) & (centers <= high)).all(dim=-1)
        valid = inside & ~used

        # Качество класса и рамки определяет позицию внутри объекта.
        class_index = label.clamp_min(0)[:, None, None].expand(
            -1, logits.shape[1], 1
        )
        probability = logits.gather(2, class_index).squeeze(2).sigmoid()
        overlap = _iou(predicted, target[:, None, :])
        quality = probability.sqrt() * overlap.pow(6)
        quality += 1e-6 / (1 + delta)
        # Для мелких рамок без центра сетки берём ближайшую позицию.
        score = torch.where(
            valid.any(dim=1, keepdim=True),
            quality.masked_fill(~valid, -torch.inf),
            (-delta).masked_fill(used, -torch.inf),
        )
        index = score.argmax(dim=1, keepdim=True)
        indices.append(index)
        used.scatter_(1, index, (label >= 0)[:, None] | used.gather(1, index))
    return torch.cat(indices, dim=1)


def _detection_terms(head, distances, logits, boxes, labels):
    """Возвращает потери детекции и назначения для веток геометрии."""
    # Декодирование, назначение и loss считаются в FP32 даже при AMP.
    distances, logits = distances.float(), logits.float()
    centers = head.grid.float() * head.strides.float()
    strides = head.strides.float()
    left, right = (distances * strides).chunk(2, dim=-1)
    predicted = torch.cat((centers - left, centers + right), dim=-1)
    matched = _match(centers, predicted, logits, boxes, labels)
    foreground = labels >= 0
    normalizer = foreground.sum().clamp_min(1)

    class_targets = torch.zeros_like(logits).flatten(1)
    flat_index = matched * head.classes + labels.clamp_min(0)
    class_targets.scatter_add_(1, flat_index, foreground.float())
    class_targets = class_targets.reshape_as(logits)
    bce = F.binary_cross_entropy_with_logits(
        logits, class_targets, reduction="none"
    )
    probability = logits.sigmoid()
    error = torch.where(class_targets.bool(), 1 - probability, probability)
    alpha = torch.where(class_targets.bool(), 0.25, 0.75)
    classification = (alpha * error.square() * bce).sum() / normalizer

    chosen = predicted.gather(1, matched.unsqueeze(2).expand(-1, -1, 4))
    overlap = _iou(chosen, boxes)
    scale = strides[matched]
    coordinates = F.smooth_l1_loss(
        chosen / scale, boxes / scale, reduction="none"
    ).mean(dim=-1)
    box_error = ((1 - overlap + coordinates) * foreground).sum()
    regression = box_error / normalizer
    box_loss = 2.0 * regression
    return classification + box_loss, classification, box_loss, matched


def detection_loss(
    head, distances, logits, boxes, labels, *, components=False,
):
    """Считает суммарные потери и по запросу возвращает их слагаемые."""
    loss, classification, box_loss, _ = _detection_terms(
        head, distances, logits, boxes, labels,
    )
    if components:
        return loss, classification.detach(), box_loss.detach()
    return loss


def _detection_batch_loss(model, predictions, targets):
    """Вычисляет три слагаемых потерь обычного детектора."""
    return detection_loss(
        model.head, *predictions, *targets, components=True,
    )


def run_epoch(
    model, loader, device, amp_dtype, *, optimizer=None, scaler=None,
    progress=None,
):
    """Выполняет одну эпоху обучения или один проход валидации.

    Возвращает средние потери. При наличии progress передаёт номер
    батча, число батчей и кадров, длительность и средние потери.
    """
    return _run_epoch(
        model, loader, device, amp_dtype, _detection_batch_loss,
        ("loss", "class_loss", "box_loss"),
        optimizer=optimizer, scaler=scaler, progress=progress,
    )


def _pose_batch_loss(model, predictions, targets):
    """Считает потери рамок, классов и размеченных точек A."""
    distances, logits, points = predictions
    boxes, labels, expected, valid = targets
    detection, class_loss, box_loss, matched = _detection_terms(
        model.head, distances, logits, boxes, labels,
    )
    # Координаты A берём из той же позиции сетки, что и рамку.
    indices = matched.unsqueeze(-1).expand(-1, -1, model.point_parameters)
    chosen = points.float().gather(1, indices)
    errors = F.smooth_l1_loss(chosen, expected, reduction="none")
    # Учитываем только точки с пригодной разметкой.
    point_error = (errors.mean(dim=-1) * valid).sum()
    point_loss = point_error / valid.sum().clamp_min(1)
    return detection + point_loss, class_loss, box_loss, point_loss


def run_pose_epoch(
    model, loader, device, amp_dtype, *, optimizer=None, scaler=None,
    progress=None,
):
    """Выполняет общий цикл эпохи с дополнительной ошибкой точки A."""
    return _run_epoch(
        model, loader, device, amp_dtype, _pose_batch_loss,
        ("loss", "class_loss", "box_loss", "point_loss"),
        optimizer=optimizer, scaler=scaler, progress=progress,
    )


def _run_epoch(
    model, loader, device, amp_dtype, loss_function, names, *,
    optimizer=None, scaler=None, progress=None,
):
    """Выполняет общие шаги эпохи для детектора и модели с геометрией."""
    training = optimizer is not None
    model.train(training)
    amp = amp_dtype is not None
    totals = torch.zeros(len(names), device=device, dtype=torch.float32)
    batch_count = len(loader)
    if batch_count == 0:
        raise ValueError("В выборке нет батчей.")
    seen = 0
    started = last_update = perf_counter()
    for batch, (images, *targets) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=amp).float().div_(255)
        targets = [target.to(device, non_blocking=amp) for target in targets]
        with torch.set_grad_enabled(training):
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp):
                predictions = model(images)
            losses = loss_function(model, predictions, targets)
            loss = losses[0]
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        detached = torch.stack([term.detach() for term in losses])
        totals += detached * len(images)
        seen += len(images)
        # Передаём промежуточные данные не чаще раза в две секунды.
        refresh = progress is not None and (
            batch == 1 or perf_counter() - last_update >= 2
        )
        if batch == batch_count or refresh:
            values = (totals / seen).tolist()
            if not all(map(math.isfinite, values)):
                raise FloatingPointError(f"Неконечные потери в батче {batch}.")
            stats = dict(zip(names, values))
            if progress is not None:
                last_update = perf_counter()
                elapsed = last_update - started
                progress(batch, batch_count, seen, elapsed, stats)
    return stats


def _save_checkpoint(state, path):
    """Заменяет файл чекпоинта после завершения записи."""
    temporary = path.with_suffix(".tmp")
    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_training(model, device, learning_rate):
    """Настраивает AdamW и смешанную точность для устройства."""
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    amp_dtype = None
    if device.type == "cuda":
        # BF16 имеет больший диапазон и не требует масштабирования loss.
        with torch.cuda.device(device):
            if torch.cuda.is_bf16_supported():
                amp_dtype = torch.bfloat16
            else:
                amp_dtype = torch.float16
    scaler = torch.amp.GradScaler(
        device.type, enabled=amp_dtype == torch.float16, init_scale=1024.0
    )
    return optimizer, scaler, amp_dtype


def setup_training(model, device, learning_rate, initial_path=None):
    """Начинает новый запуск, при необходимости загружая только веса."""
    loaded_path = None
    if initial_path is not None:
        loaded_path = Path(initial_path)
        if not loaded_path.is_file():
            raise FileNotFoundError(f"Начальная модель не найдена — {loaded_path}")
        model.initialize_from_best(loaded_path)
    optimizer, scaler, amp_dtype = prepare_training(
        model, device, learning_rate
    )
    return optimizer, scaler, amp_dtype, loaded_path


def save_best_weights(model, best_path, *, epoch, val_loss):
    """Записывает лучшие веса без истории и состояния обучения."""
    best_path = Path(best_path).resolve()
    best_path.parent.mkdir(parents=True, exist_ok=True)
    _save_checkpoint(
        {
            "weights": model.inference_weights(),
            "class_names": model.class_names,
            "epoch": int(epoch),
            "val_loss": float(val_loss),
        },
        best_path,
    )


def load_inference_model(weights_path, device, *, class_names):
    """Загружает веса лучшей эпохи в детектор для инференса."""
    weights = _load_inference_weights(weights_path, class_names)
    model = Yolo26nRings(class_names)
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval()


def load_pose_model(weights_path, device, *, class_names, fuse=False):
    """Загружает веса Pose с возможностью объединить свёртки и BatchNorm."""
    weights = _load_inference_weights(weights_path, class_names)
    model = PoseYolo26n(class_names)
    fused_weights = "stem.0.conv.weight" in weights
    if fused_weights and not fuse:
        model._load_fused_weights(weights)
    elif not fused_weights:
        model.load_state_dict(weights, strict=True)

    model.eval()
    if fuse:
        model.float()
        for block in model.modules():
            if isinstance(block, _Conv):
                conv, norm = block.conv
                block.conv = conv if fused_weights else fuse_conv_bn_eval(
                    conv, norm,
                )
        if fused_weights:
            model.load_state_dict(weights, strict=True)
    return model.to(device)


@torch.inference_mode()
def evaluate(weights_path, loader, device, threshold=0.25, *, class_names,
             pose=False, details=False, progress=None):
    """Считает precision, recall и mAP50 на отложенных кадрах.

    AP50 использует все 300 кандидатов на изображение, упорядоченных
    по уверенности для каждого класса. Precision и recall выводятся
    для заданного порога уверенности. IoU совпадения равен 0,5.
    details добавляет показатели классов и интерполированные PR-кривые,
    сохраняя прежний формат результата при details=False.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("Порог уверенности должен находиться в диапазоне 0–1.")
    loader_function = load_pose_model if pose else load_inference_model
    model = loader_function(weights_path, device, class_names=class_names)
    class_count = len(model.class_names)
    observations = [[] for _ in range(class_count)]
    totals = np.zeros(class_count, dtype=np.int64)
    count = 0
    for images, boxes, labels, *_ in loader:
        images = images.to(device).float().div_(255)
        detections = model.head(model._features(images)).cpu()
        count += len(images)
        for predicted, target_boxes, target_labels in zip(
            detections, boxes, labels
        ):
            valid = target_labels >= 0
            target_boxes = target_boxes[valid]
            target_labels = target_labels[valid]
            totals += np.bincount(target_labels.numpy(), minlength=class_count)
            classes = predicted[:, 5].long()
            matched = np.zeros(len(predicted), dtype=np.bool_)
            if len(target_labels):
                same_class = classes[:, None] == target_labels
                overlaps = (
                    _iou(predicted[:, None, :4], target_boxes) * same_class
                ).numpy()
                for index in np.flatnonzero(overlaps.max(axis=1) >= 0.5):
                    best = overlaps[index].argmax()
                    if overlaps[index, best] >= 0.5:
                        matched[index] = True
                        overlaps[:, best] = 0.0
            for label, score, hit in zip(
                classes.tolist(), predicted[:, 4].tolist(), matched.tolist()
            ):
                observations[label].append((score, hit))
        if progress is not None:
            progress(count, len(loader.dataset))

    aps, predicted_count, hits = [], 0, 0
    per_class, curves = [], []
    recall_grid = np.linspace(0, 1, 101)
    for class_name, rows, total in zip(model.class_names, observations, totals):
        if rows:
            scores, correct = np.array(
                sorted(rows, key=lambda row: row[0], reverse=True)
            ).T
        else:
            scores, correct = np.empty(0), np.empty(0)
        selected = scores >= threshold
        class_count = int(selected.sum())
        class_hits = int(correct[selected].sum())
        predicted_count += class_count
        hits += class_hits
        interpolated = None
        if total:
            recall = correct.cumsum() / total
            precision = correct.cumsum() / np.arange(1, len(correct) + 1)
            interpolated = np.array([
                precision[recall >= value].max(initial=0)
                for value in recall_grid
            ])
            aps.append(float(interpolated.mean()))
        if details:
            per_class.append({
                "class_name": class_name, "objects": int(total),
                "TP": class_hits, "FP": class_count - class_hits,
                "FN": int(total) - class_hits,
                "Precision": class_hits / max(class_count, 1),
                "Recall": class_hits / max(int(total), 1),
                "AP50": float(interpolated.mean()) if interpolated is not None else None,
            })
            curves.append({
                "class_name": class_name,
                "recall": recall_grid.tolist(),
                "precision": interpolated.tolist() if interpolated is not None else None,
            })
    metrics = {
        "Кадры": count,
        "Объекты": int(totals.sum()),
        "Порог": threshold,
        "Precision": hits / max(predicted_count, 1),
        "Recall": hits / max(totals.sum(), 1),
        "mAP50": float(np.mean(aps)) if aps else 0.0,
    }
    if not details:
        return metrics
    metrics.update(TP=hits, FP=predicted_count - hits, FN=int(totals.sum()) - hits)
    return {"metrics": metrics, "per_class": per_class, "curves": curves}


def _pose_matches(predicted, boxes, labels, overlap_threshold=0.5):
    """Сопоставляет рамки одного класса по уверенности, один к одному."""
    matches = np.full(len(predicted), -1, dtype=np.int64)
    if not len(boxes) or not len(predicted):
        return matches
    overlaps = _iou(predicted[:, None, :4], boxes).numpy()
    overlaps *= (predicted[:, 5:6].long() == labels).numpy()
    order = np.argsort(-predicted[:, 4].numpy(), kind="stable")
    for index in order:
        best = int(overlaps[index].argmax())
        if overlaps[index, best] >= overlap_threshold:
            matches[index] = best
            overlaps[:, best] = 0.0
    return matches


def _pose_point_summary(records, tolerances):
    """Разделяет ошибку найденных A и сквозной PCK с учётом пропусков."""
    found = [row for row in records if row["matched"]]
    count = len(records)

    def aggregate(key, operation=np.mean):
        return float(operation([row[key] for row in found])) if found else None

    def accuracy(key, denominator):
        if not denominator:
            return [None for _ in tolerances]
        return [sum(row[key] <= tolerance for row in found) / denominator
                for tolerance in tolerances]

    pck = accuracy("error_relative", count)
    conditional = accuracy("error_relative", len(found))
    center = accuracy("center_error_relative", count)
    errors = [row["error_px"] for row in found]
    return {
        "A_eligible": count,
        "A_matched": len(found),
        "A_missed": count - len(found),
        "A_MAE_px": aggregate("error_px"),
        "A_median_px": aggregate("error_px", np.median),
        "A_P95_px": float(np.percentile(errors, 95)) if errors else None,
        "A_MAE_source_px": aggregate("error_source_px"),
        "A_MAE_relative": aggregate("error_relative"),
        "center_MAE_relative": aggregate("center_error_relative"),
    }, {
        "tolerances": list(map(float, tolerances)),
        "PCK_all": pck,
        "PCK_matched": conditional,
        "center_PCK_all": center,
    }


@torch.inference_mode()
def evaluate_pose(
    weights_path, loader, device, threshold=0.25, *, class_names,
    point_tolerances=(0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50),
    progress=None,
):
    """Оценивает обнаружение и точку A готовой Pose без обучения.

    Пиксельная ошибка относится к входу сети; отдельно возвращается ошибка
    в исходном изображении. Относительная ошибка нормируется диагональю
    эталонной рамки на входе. Для сопоставления нужны совпадение класса,
    IoU >= 0,5 и уверенность >= threshold. Пропуски входят в сквозной PCK.

    C берётся только из разметки для диагностики стороны и длины A–C.
    Направление не оценивается при |A–C| < 5 пикселей входа. Это диагностика
    двумерных аннотаций, а не проверка пространственной безопасности.
    """
    from torch.utils.data import SequentialSampler
    from .cvat_dataset import _image_layout, _transform_boxes

    tolerances = tuple(float(value) for value in point_tolerances)
    if not tolerances or any(not math.isfinite(t) or t < 0 for t in tolerances):
        raise ValueError("Допуски A должны быть конечными неотрицательными числами.")
    if not 0 <= threshold <= 1:
        raise ValueError("Порог уверенности должен быть от 0 до 1.")
    if not isinstance(loader.sampler, SequentialSampler):
        raise ValueError("Оценивайте Pose с shuffle=False, как в val и test.")
    dataset = loader.dataset
    if not hasattr(dataset, "reference_geometry"):
        raise ValueError("Для оценки A требуется PoseDataset (pose=True).")

    # Детекция считается тем же кодом, что и в базовом ноутбуке.
    detection = evaluate(
        weights_path, loader, device, threshold, class_names=class_names,
        pose=True,
    )
    model = load_pose_model(weights_path, device, class_names=class_names)
    records = []
    image_index = 0
    predicted_count = true_positives = object_count = 0
    for images, boxes, labels, _, valid_points in loader:
        inputs = images.to(device).float().div_(255)
        predicted, predicted_points = model.decode(*model.raw(inputs))
        predicted = predicted.cpu()
        predicted_points = predicted_points.cpu()
        if not torch.isfinite(predicted).all() or not torch.isfinite(predicted_points).all():
            raise FloatingPointError("Модель выдала неконечные координаты или оценки.")
        for batch_index, predictions in enumerate(predicted):
            present = labels[batch_index] >= 0
            target_boxes = boxes[batch_index][present]
            target_labels = labels[batch_index][present]
            matches = _pose_matches(predictions, target_boxes, target_labels)
            selected = predictions[:, 4].numpy() >= threshold
            object_count += len(target_boxes)
            predicted_count += int(selected.sum())
            true_positives += int(((matches >= 0) & selected).sum())

            path, source_size, original_boxes = dataset.samples[image_index]
            layout = _image_layout(source_size, dataset.input_size)
            _, _, keep = _transform_boxes(
                original_boxes, source_size, layout, dataset.input_size,
            )
            annotations = [ann for ann, visible in zip(
                dataset._sample_annotations[image_index], keep, strict=True,
            ) if visible]
            references = dataset.reference_geometry(image_index)
            scale = np.array((layout[0] / source_size[1], layout[1] / source_size[0]))
            offset = np.array(layout[2:])
            for target, (ann, reference) in enumerate(zip(
                annotations, references, strict=True,
            )):
                if not bool(valid_points[batch_index, target]):
                    continue
                candidates = np.flatnonzero((matches == target) & selected)
                reference = np.asarray(reference, dtype=float)
                row = {
                    "sample_index": image_index,
                    "annotation_id": ann.get("id"),
                    "image": path.relative_to(dataset.root).as_posix(),
                    "color": class_names[int(target_labels[target])],
                    "direction_status": ann.get("direction_status"),
                    "pose_source": ann.get("pose_source"),
                    "reference_A": reference.tolist(),
                    "reference_box": target_boxes[target].tolist(),
                    "matched": bool(len(candidates)),
                    "reference_C": None,
                }
                center = (ann.get("flight_vector") or {}).get("end")
                if center is not None:
                    center = np.asarray(center, dtype=float)
                    if center.shape == (2,) and np.isfinite(center).all():
                        row["reference_C"] = (center * scale + offset).tolist()
                if len(candidates):
                    index = int(candidates[0])
                    point = predicted_points[batch_index, index].numpy().astype(float)
                    predicted_box = predictions[index, :4].numpy().astype(float)
                    box_center = (predicted_box[:2] + predicted_box[2:]) / 2
                    target_box = target_boxes[target].numpy()
                    diagonal = max(float(np.linalg.norm(target_box[2:] - target_box[:2])), 1e-8)
                    delta = point - reference
                    row.update({
                        "predicted_A": point.tolist(),
                        "predicted_box": predicted_box.tolist(),
                        "score": float(predictions[index, 4]),
                        "error_px": float(np.linalg.norm(delta)),
                        "error_source_px": float(np.linalg.norm(delta / scale)),
                        "error_relative": float(np.linalg.norm(delta) / diagonal),
                        "center_error_relative": float(np.linalg.norm(box_center - reference) / diagonal),
                        "wrong_side_2d": None,
                        "direction_error_deg": None,
                        "distance_ratio_AC": None,
                    })
                    if row["reference_C"] is not None:
                        center = np.asarray(row["reference_C"])
                        expected_direction = reference - center
                        actual_direction = point - center
                        expected_length = float(np.linalg.norm(expected_direction))
                        actual_length = float(np.linalg.norm(actual_direction))
                        if expected_length >= 5:
                            row["distance_ratio_AC"] = actual_length / expected_length
                            if actual_length > 1e-8:
                                cosine = float(np.dot(expected_direction, actual_direction) /
                                               (expected_length * actual_length))
                                row["wrong_side_2d"] = cosine < 0
                                row["direction_error_deg"] = math.degrees(math.acos(np.clip(cosine, -1, 1)))
                records.append(row)
            image_index += 1
        if progress is not None:
            progress(image_index, len(dataset))

    # Проверка согласованности сопоставления с прежним расчётом детекции.
    if abs(detection["Precision"] - true_positives / max(predicted_count, 1)) > 1e-10:
        raise RuntimeError("Расчёты сопоставления рамок расходятся.")
    if abs(detection["Recall"] - true_positives / max(object_count, 1)) > 1e-10:
        raise RuntimeError("Расчёты пропусков рамок расходятся.")
    summary, curve = _pose_point_summary(records, tolerances)
    metrics = {
        **detection,
        "TP": true_positives,
        "FP": predicted_count - true_positives,
        "FN": object_count - true_positives,
        **summary,
    }
    return {"metrics": metrics, "curve": curve, "records": records}
