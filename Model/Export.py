"""Экспорт вариантов YOLO26n в ONNX для конвертера TPU-MLIR."""

import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import torch

from .Train import load_inference_model, load_pose_model


class ExportHead(torch.nn.Module):
    """Выдаёт расстояния до сторон и вероятности классов до Top-K."""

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
        distances, logits, *extra = self._raw_outputs(images)
        outputs = (distances, logits.sigmoid(), *extra)
        return tuple(value.transpose(1, 2).contiguous() for value in outputs)


class PoseExportHead(ExportHead):
    """Дополняет детекцию координатами точки A в долях рамки."""

    output_names = (*ExportHead.output_names, "target_points")

    def _raw_outputs(self, images):
        """Возвращает сырые выходы детекции и точки A."""
        return self.detector.raw(images)


def _export_onnx(head, onnx_path, extra_metadata=None) -> Path:
    """Формирует статический ONNX-граф в едином файле с метаданными."""
    head.eval()
    detector = head.detector
    example = torch.zeros(detector.input_shape, dtype=torch.float32)

    # Opset 17 соответствует версии TPU-MLIR на целевой платформе.
    with BytesIO() as buffer, torch.no_grad():
        torch.onnx.export(
            head, example, buffer, dynamo=False, opset_version=17,
            external_data=False, input_names=["images"],
            output_names=list(head.output_names),
        )
        graph = onnx.load_model_from_string(buffer.getvalue())
    metadata = {
        "class_names": json.dumps(detector.class_names, ensure_ascii=False),
    }
    if extra_metadata is not None:
        metadata.update(extra_metadata)
    onnx.helper.set_model_props(graph, metadata)

    # Промежуточный файл лежит рядом с проектом до завершения записи.
    destination = Path(onnx_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    workspace = Path(__file__).resolve().parents[2]
    with TemporaryDirectory(prefix="pp-onnx-", dir=workspace) as temporary:
        staged = Path(temporary) / destination.name
        staged.write_bytes(graph.SerializeToString())
        staged.replace(destination)
    return destination


def export_onnx(weights_path, onnx_path, class_names) -> Path:
    """Сохраняет статический граф детектора до Top-K."""
    cpu = torch.device("cpu")
    model = load_inference_model(weights_path, cpu, class_names=class_names)
    return _export_onnx(ExportHead(model), onnx_path)


def export_pose_onnx(weights_path, destination, class_names) -> Path:
    """Сохраняет статический граф с детекцией и координатами точки A."""
    cpu = torch.device("cpu")
    model = load_pose_model(weights_path, cpu, class_names=class_names)
    metadata = {"target_points": "ax,ay"}
    return _export_onnx(PoseExportHead(model), destination, metadata)
