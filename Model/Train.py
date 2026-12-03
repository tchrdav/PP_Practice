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


def latest_checkpoint(train_dir):
    """Возвращает путь к чекпоинту с наибольшим номером эпохи."""
    checkpoints = {
        int(path.stem[6:]): path for path in Path(train_dir).glob("epoch_*.pt")
        if path.is_file() and path.stem[6:].isdigit()
    }
    if not checkpoints:
        raise FileNotFoundError(f"В {train_dir} нет сохранённых эпох.")
    return checkpoints[max(checkpoints)]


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


def load_training_checkpoint(train_dir, model, optimizer, scaler):
    """Восстанавливает параметры обучения и возвращает историю эпох."""
    state = torch.load(
        latest_checkpoint(train_dir), map_location="cpu", weights_only=True
    )
    _check_class_names(state, model.class_names)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if state["scaler"]:
        scaler.load_state_dict(state["scaler"])
    return state["history"]


def setup_training(model, device, learning_rate, train_dir, data_dir, name):
    """Готовит оптимизатор, восстанавливает эпоху или начальные веса."""
    optimizer, scaler, amp_dtype = prepare_training(
        model, device, learning_rate
    )
    try:
        history = load_training_checkpoint(
            train_dir, model, optimizer, scaler,
        )
    except FileNotFoundError:
        if name and (Path(name).name != name or name == ".."):
            raise ValueError("Укажите имя файла модели в каталоге data.")
        initial_path = data_dir / name
        loaded_path = None
        if name and initial_path.is_file():
            if initial_path.resolve().parent != data_dir.resolve():
                raise ValueError("Файл модели должен находиться в data.")
            model.initialize_from_best(initial_path)
            loaded_path = initial_path
        train_dir.mkdir(parents=True, exist_ok=True)
        return optimizer, scaler, amp_dtype, [], loaded_path

    # При продолжении используем шаг из параметров текущего запуска.
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
    return optimizer, scaler, amp_dtype, history, None


def save_training_checkpoint(
    train_dir, best_path, model, optimizer, scaler, history, *, save_best
):
    """Сохраняет отдельный чекпоинт эпохи и лучшие веса инференса."""
    train_dir = Path(train_dir)
    epoch = int(history[-1]["epoch"])
    if save_best:
        _save_checkpoint(
            {
                "weights": model.inference_weights(),
                "class_names": model.class_names,
            },
            Path(best_path),
        )
    _save_checkpoint(
        {
            "model": model.state_dict(),
            "class_names": model.class_names,
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "history": history,
        },
        train_dir / f"epoch_{epoch:03d}.pt",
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
def evaluate(weights_path, loader, device, threshold=0.25, *, class_names):
    """Считает precision, recall и mAP50 на отложенных кадрах.

    AP50 использует все 300 кандидатов на изображение, упорядоченных
    по уверенности для каждого класса. Precision и recall выводятся
    для заданного порога уверенности. IoU совпадения равен 0,5.
    """
    model = load_inference_model(weights_path, device, class_names=class_names)
    class_count = len(model.class_names)
    observations = [[] for _ in range(class_count)]
    totals = np.zeros(class_count, dtype=np.int64)
    count = 0
    for images, boxes, labels in loader:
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

    aps, predicted_count, hits = [], 0, 0
    recall_grid = np.linspace(0, 1, 101)
    for rows, total in zip(observations, totals):
        if rows:
            scores, correct = np.array(
                sorted(rows, key=lambda row: row[0], reverse=True)
            ).T
        else:
            scores, correct = np.empty(0), np.empty(0)
        selected = scores >= threshold
        predicted_count += int(selected.sum())
        hits += int(correct[selected].sum())
        if total:
            recall = correct.cumsum() / total
            precision = correct.cumsum() / np.arange(1, len(correct) + 1)
            aps.append(np.mean([
                precision[recall >= value].max(initial=0)
                for value in recall_grid
            ]))
    return {
        "Кадры": count,
        "Объекты": int(totals.sum()),
        "Порог": threshold,
        "Precision": hits / max(predicted_count, 1),
        "Recall": hits / max(totals.sum(), 1),
        "mAP50": float(np.mean(aps)) if aps else 0.0,
    }
