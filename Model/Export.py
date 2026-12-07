"""Экспорт вариантов YOLO26n в ONNX для конвертера TPU-MLIR."""

import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import torch

from .Train import load_inference_model


class ExportHead(torch.nn.Module):
    """Выдаёт расстояния до сторон и вероятности классов до Top-K."""

    # Сохраняются карты до отбора Top-K: их удобно передавать
    # конвертеру, а выбор лучших рамок выполнять после модели.
    output_names = ("box_distances", "class_probabilities")

    def __init__(self, detector):
        super().__init__()
        self.detector = detector

    def _raw_outputs(self, images):
        """Возвращает сырые выходы детектора в порядке позиций."""
        features = self.detector._features(images)
        return self.detector.head.raw(features)

    def forward(self, images):
        """Возвращает карты в формате [батч, канал, позиция]."""
        # Общий формат: расстояния до сторон, вероятности классов
        # и, для Pose, дополнительные карты координат и пригодности.
        # Ось позиций переносится последней: [B, C, N].
        distances, logits, *extra = self._raw_outputs(images)
        outputs = (distances, logits.sigmoid(), *extra)
        return tuple(value.transpose(1, 2).contiguous() for value in outputs)


def _export_onnx(head, onnx_path, extra_metadata=None) -> Path:
    """Формирует статический ONNX-граф в едином файле с метаданными."""
    head.eval()
    detector = head.detector
    # Пример задаёт фиксированную форму входа ONNX. На CPU граф
    # формируется без зависимости от текущего устройства обучения.
    example = torch.zeros(detector.input_shape, dtype=torch.float32)

    # Opset 17 соответствует версии TPU-MLIR на целевой платформе.
    with BytesIO() as buffer, torch.no_grad():
        torch.onnx.export(
            head,
            example,
            buffer,
            dynamo=False,
            opset_version=17,
            external_data=False,
            input_names=["images"],
            output_names=list(head.output_names),
        )
        graph = onnx.load_model_from_string(buffer.getvalue())
    # Имена классов нужны для правильной расшифровки каналов сети.
    # Pose добавляет сюда имена точек и индекс центра.
    metadata = {
        "class_names": json.dumps(detector.class_names, ensure_ascii=False),
    }
    if extra_metadata is not None:
        metadata.update(extra_metadata)
    onnx.helper.set_model_props(graph, metadata)

    # Запись рядом с результатом позволяет заменить файл одной операцией.
    destination = Path(onnx_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix="pp-onnx-", dir=destination.parent
    ) as temporary:
        staged = Path(temporary) / destination.name
        staged.write_bytes(graph.SerializeToString())
        staged.replace(destination)
    return destination


def export_onnx(weights_path, onnx_path, class_names) -> Path:
    """Сохраняет статический граф детектора до Top-K."""
    cpu = torch.device("cpu")
    model = load_inference_model(weights_path, cpu, class_names=class_names)
    return _export_onnx(ExportHead(model), onnx_path)


class OpeningExportHead(ExportHead):
    """Использует общий экспорт, добавляя координаты и пригодность точек."""

    output_names = (
        *ExportHead.output_names,
        "opening_points",
        "point_confidence",
    )

    def _raw_outputs(self, images):
        distances, logits, raw = self.detector.raw(images)
        # Сырые тройки разделяются на 14 координат и 7 вероятностей.
        # Координаты остаются в долях рамки; перевод в пиксели
        # и построение векторов не включаются в экспортируемый граф.
        points = raw.reshape(
            raw.shape[0], raw.shape[1], self.detector.point_count, 3
        )
        return (
            distances,
            logits,
            points[..., :2].flatten(-2),
            points[..., 2].sigmoid(),
        )
