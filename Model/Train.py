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
        # BatchNorm вставляется между свёрткой и её активацией.
        # При обучении он накапливает статистику, при сохранении
        # объединяется со свёрткой для более быстрого инференса.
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
            # Для переноса готовых весов BatchNorm сначала задаётся
            # тождественным: mean=0, var=1, gamma=sqrt(1+eps), beta=0.
            # В режиме eval это сохраняет выход загруженной свёртки.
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
        # Копия на CPU отделена от обучаемых тензоров: файл содержит
        # только веса для применения сети, без графа градиентов.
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


def _iou(first, second):
    """Вычисляет IoU пар рамок xyxy с поддержкой broadcasting."""
    # IoU — площадь пересечения, делённая на площадь объединения.
    # Broadcasting позволяет получить матрицу «прогноз × эталон».
    near = torch.maximum(first[..., :2], second[..., :2])
    far = torch.minimum(first[..., 2:], second[..., 2:])
    intersection = (far - near).clamp_min(0).prod(dim=-1)
    area_first = (first[..., 2:] - first[..., :2]).clamp_min(0).prod(dim=-1)
    area_second = (second[..., 2:] - second[..., :2]).clamp_min(0).prod(dim=-1)
    return intersection / (area_first + area_second - intersection).clamp_min(
        0.000001
    )


@torch.no_grad()
def _match(centers, predicted, logits, boxes, labels):
    """Назначает каждой рамке одну свободную позицию сетки."""
    # Назначение выполняется без градиентов отдельно в каждом кадре.
    # used не позволяет двум эталонным объектам занять одну позицию.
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
        # Выбираем позицию, которая одновременно уверена в классе
        # и уже даёт рамку с хорошим IoU. Малое добавление ниже
        # предпочитает центр объекта при близких оценках качества.
        quality = probability.sqrt() * overlap.pow(6)
        quality += 0.000001 / (1 + delta)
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
    # Сеть выдаёт расстояния до сторон в единицах шага карты.
    # Для назначения и IoU переводим центры и стороны в пиксели.
    centers = head.grid.float() * head.strides.float()
    strides = head.strides.float()
    left, right = (distances * strides).chunk(2, dim=-1)
    predicted = torch.cat((centers - left, centers + right), dim=-1)
    matched = _match(centers, predicted, logits, boxes, labels)
    foreground = labels >= 0
    normalizer = foreground.sum().clamp_min(1)

    # Положительная цель ставится только назначенной паре
    # «позиция, класс». Остальные выходы считаются фоном.
    class_targets = torch.zeros_like(logits).flatten(1)
    flat_index = matched * head.classes + labels.clamp_min(0)
    class_targets.scatter_add_(1, flat_index, foreground.float())
    class_targets = class_targets.reshape_as(logits)
    bce = F.binary_cross_entropy_with_logits(
        logits, class_targets, reduction="none"
    )
    probability = logits.sigmoid()
    # Множитель error² уменьшает вклад уже лёгких примеров.
    # Разные alpha задают веса положительных и фоновых ответов.
    error = torch.where(class_targets.bool(), 1 - probability, probability)
    alpha = torch.where(class_targets.bool(), 0.25, 0.75)
    classification = (alpha * error.square() * bce).sum() / normalizer

    chosen = predicted.gather(1, matched.unsqueeze(2).expand(-1, -1, 4))
    overlap = _iou(chosen, boxes)
    scale = strides[matched]
    # Потеря рамки объединяет несовпадение по IoU с ошибкой сторон.
    # Деление координат на stride согласует три масштаба карт.
    coordinates = F.smooth_l1_loss(
        chosen / scale, boxes / scale, reduction="none"
    ).mean(dim=-1)
    box_error = ((1 - overlap + coordinates) * foreground).sum()
    regression = box_error / normalizer
    box_loss = 2.0 * regression
    return classification + box_loss, classification, box_loss, matched


def detection_loss(
    head,
    distances,
    logits,
    boxes,
    labels,
    *,
    components=False,
):
    """Считает суммарные потери и по запросу возвращает их слагаемые."""
    loss, classification, box_loss, _ = _detection_terms(
        head,
        distances,
        logits,
        boxes,
        labels,
    )
    if components:
        return loss, classification.detach(), box_loss.detach()
    return loss


def _detection_batch_loss(model, predictions, targets):
    """Вычисляет три слагаемых потерь обычного детектора."""
    return detection_loss(
        model.head,
        *predictions,
        *targets,
        components=True,
    )


def run_epoch(
    model,
    loader,
    device,
    amp_dtype,
    *,
    optimizer=None,
    scaler=None,
    progress=None,
):
    """Выполняет одну эпоху обучения или один проход валидации.

    Возвращает средние потери. При наличии progress передаёт номер
    батча, число батчей и кадров, длительность и средние потери.
    """
    return _run_epoch(
        model,
        loader,
        device,
        amp_dtype,
        _detection_batch_loss,
        ("loss", "class_loss", "box_loss"),
        optimizer=optimizer,
        scaler=scaler,
        progress=progress,
    )


def _run_epoch(
    model,
    loader,
    device,
    amp_dtype,
    loss_function,
    names,
    *,
    optimizer=None,
    scaler=None,
    progress=None,
):
    """Выполняет общие шаги эпохи для детектора и модели с геометрией."""
    # Наличие оптимизатора отличает обучение от валидации.
    # Валидация не меняет веса и статистики BatchNorm.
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
            # AMP ускоряет прямой проход. Слагаемые потерь переводят
            # чувствительные вычисления координат и ошибок в FP32.
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp):
                predictions = model(images)
            losses = loss_function(model, predictions, targets)
            loss = losses[0]
            if training:
                # Новый батч не должен накапливать градиенты прошлого.
                # Scaler защищает FP16 от потери слишком малых чисел.
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        # Статистику считаем без графа и взвешиваем числом кадров,
        # чтобы неполный последний батч не получил лишний вес.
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
    # Здесь создаётся оптимизатор с начальным шагом. Снижение LR
    # на плато задаётся планировщиком в ячейке обучения ноутбука.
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


def save_best_weights(model, best_path, *, epoch, val_loss):
    """Записывает лучшие веса и сведения о модели в один файл."""
    best_path = Path(best_path).resolve()
    best_path.parent.mkdir(parents=True, exist_ok=True)
    # Решение, стала ли эпоха лучшей, принимает ноутбук. Функция
    # только записывает веса и сведения о выбранной эпохе; состояние
    # оптимизатора и история обучения в файл не включаются.
    state = dict(
        weights=model.inference_weights(),
        class_names=model.class_names,
        epoch=int(epoch),
        val_loss=float(val_loss),
    )
    if hasattr(model, "keypoint_names"):
        state["keypoint_names"] = model.keypoint_names
    _save_checkpoint(state, best_path)


def load_inference_model(weights_path, device, *, class_names):
    """Загружает лучший детектор для обработки изображений."""
    weights = _load_inference_weights(weights_path, class_names)
    return restore_inference_model(Yolo26nRings(class_names), weights, device)


@torch.inference_mode()
def evaluate(
    weights_path,
    loader,
    device,
    threshold=0.25,
    *,
    class_names,
    details=False,
    progress=None,
):
    """Оценивает рамки; details добавляет таблицу классов и PR-кривые."""
    model = load_inference_model(weights_path, device, class_names=class_names)
    # Для AP сохраняются все кандидаты с их уверенностью и признаком
    # совпадения. Порог отображения не должен обрезать PR-кривую.
    observations = [[] for _ in class_names]
    totals = np.zeros(len(class_names), dtype=np.int64)
    count = 0
    for images, boxes, labels in loader:
        images = images.to(device).float().div_(255)
        predicted_batch = model.head(model._features(images)).cpu()
        count += len(images)
        for predicted, target_boxes, target_labels in zip(
            predicted_batch, boxes, labels
        ):
            valid = target_labels >= 0
            target_boxes, target_labels = (
                target_boxes[valid],
                target_labels[valid],
            )
            totals += np.bincount(
                target_labels.numpy(), minlength=len(class_names)
            )
            matches = _match_detections(predicted, target_boxes, target_labels)
            for row, target in zip(predicted, matches):
                observations[int(row[5])].append((float(row[4]), target >= 0))
        if progress is not None:
            progress(count, len(loader.dataset))
    overall, per_class, curves = summarize_detections(
        observations, totals, class_names, threshold
    )
    metrics = {
        "Кадры": count,
        "Объекты": int(totals.sum()),
        "Порог": threshold,
        **{name: overall[name] for name in ("Precision", "Recall", "mAP50")},
    }
    if not details:
        return metrics
    metrics.update({name: overall[name] for name in ("TP", "FP", "FN")})
    return dict(metrics=metrics, per_class=per_class, curves=curves)


def _match_detections(predicted, boxes, labels, overlap_threshold=0.5):
    """Сопоставляет рамки одного класса по уверенности, один к одному."""
    matches = np.full(len(predicted), -1, dtype=np.int64)
    if not len(boxes) or not len(predicted):
        return matches
    overlaps = _iou(predicted[:, None, :4], boxes).numpy()
    overlaps *= (predicted[:, 5:6].long() == labels).numpy()
    # Сначала сопоставляются самые уверенные прогнозы того же класса.
    # Один эталон может дать только одно верное обнаружение.
    order = np.argsort(-predicted[:, 4].numpy(), kind="stable")
    for index in order:
        best = int(overlaps[index].argmax())
        if overlaps[index, best] >= overlap_threshold:
            matches[index] = best
            overlaps[:, best] = 0.0
    return matches


def restore_inference_model(model, weights, device, *, fuse=False):
    """Загружает веса; при инференсе объединяет Conv и BatchNorm."""
    # Обучаемый вариант содержит Conv+BatchNorm, сохранённые веса
    # могут содержать уже объединённую Conv. Подстраиваем структуру
    # под файл; fuse=True убирает BatchNorm из рабочего инференса.
    if hasattr(model, "_load_fused_weights"):
        fused_weights = "stem.0.conv.weight" in weights
        if fused_weights and not fuse:
            model._load_fused_weights(weights)
        elif not fused_weights:
            model.load_state_dict(weights, strict=True)
        model.eval()
        if fuse:
            for block in model.modules():
                if isinstance(block, _Conv):
                    conv, norm = block.conv
                    block.conv = (
                        conv
                        if fused_weights
                        else fuse_conv_bn_eval(conv, norm)
                    )
            if fused_weights:
                model.load_state_dict(weights, strict=True)
    else:
        model.load_state_dict(weights, strict=True)
    return model.to(device).eval()


def summarize_detections(observations, totals, class_names, threshold):
    """Общие Precision, Recall, AP50 и PR-кривые для детектора и Pose."""
    # AP50 усредняет интерполированную Precision на 101 уровне Recall.
    # IoU=0.5 уже применён при сопоставлении прогнозов с эталонами.
    recall_grid = np.linspace(0, 1, 101)
    per_class, curves, average_precisions = [], [], []
    hits = predictions = 0
    for name, rows, total in zip(class_names, observations, totals):
        rows = sorted(rows, key=lambda row: row[0], reverse=True)
        scores = np.asarray([row[0] for row in rows], dtype=float)
        correct = np.asarray([row[1] for row in rows], dtype=float)
        # Precision/Recall/TP/FP/FN относятся к выбранному порогу;
        # AP ниже использует полный упорядоченный список кандидатов.
        selected = scores >= threshold
        class_hits = int(correct[selected].sum())
        class_predictions = int(selected.sum())
        hits += class_hits
        predictions += class_predictions
        interpolated = None
        if total:
            recall = correct.cumsum() / total
            precision = correct.cumsum() / np.arange(1, len(correct) + 1)
            # Оболочка Precision заменяет повторные поиски максимума
            # для каждого уровня Recall.
            envelope = np.maximum.accumulate(precision[::-1])[::-1]
            indices = np.searchsorted(recall, recall_grid, side="left")
            available = indices < len(envelope)
            interpolated = np.zeros(len(recall_grid))
            interpolated[available] = envelope[indices[available]]
            average_precisions.append(float(interpolated.mean()))
        per_class.append(
            dict(
                class_name=name,
                objects=int(total),
                TP=class_hits,
                FP=class_predictions - class_hits,
                FN=int(total) - class_hits,
                Precision=class_hits / max(class_predictions, 1),
                Recall=class_hits / max(int(total), 1),
                AP50=float(interpolated.mean())
                if interpolated is not None
                else None,
            )
        )
        curves.append(
            dict(
                class_name=name,
                recall=recall_grid.tolist(),
                precision=interpolated.tolist()
                if interpolated is not None
                else None,
            )
        )
    total = int(np.sum(totals))
    metrics = dict(
        Precision=hits / max(predictions, 1),
        Recall=hits / max(total, 1),
        mAP50=float(np.mean(average_precisions))
        if average_precisions
        else 0.0,
        TP=hits,
        FP=predictions - hits,
        FN=total - hits,
    )
    return metrics, per_class, curves
