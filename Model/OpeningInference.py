"""Точки окна и геометрический расчёт для покадрового просмотра в симуляторе."""

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .cvat_dataset import prepare_input_frame
from .Inference import _video_tensor
from .OpeningGeometry import fit_opening_ellipse, opening_plane_candidates
from .OpeningPose import draw_opening_points


@dataclass(frozen=True)
class CameraCalibration:
    """K относится к image_size; диаметр окна, если задан, указан в метрах."""

    matrix: np.ndarray
    image_size: tuple[int, int]
    distortion: np.ndarray | None = None
    ring_diameter: float | None = None

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
        matrix = np.asarray(data['camera_matrix'], dtype=float)
        raw_size = np.asarray(data['image_size'], dtype=float)
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
                or not np.allclose(matrix[2], [0, 0, 1])):
            raise ValueError('Нужна калиброванная camera_matrix 3×3 с положительными fx, fy.')
        if (raw_size.shape != (2,) or not np.isfinite(raw_size).all()
                or (raw_size <= 0).any() or (raw_size != np.round(raw_size)).any()):
            raise ValueError('image_size должен содержать ширину и высоту калиброванного изображения.')
        distortion = data.get('distortion')
        if distortion is not None:
            distortion = np.asarray(distortion, dtype=float).reshape(-1)
            if len(distortion) not in (4, 5, 8, 12, 14) or not np.isfinite(distortion).all():
                raise ValueError('Некорректные коэффициенты дисторсии.')
        diameter = data.get('ring_diameter')
        if diameter is not None:
            diameter = float(diameter)
            if not np.isfinite(diameter) or diameter <= 0:
                raise ValueError('ring_diameter должен быть положительным диаметром окна в метрах.')
        return cls(matrix, tuple(raw_size.astype(int)), distortion, diameter)

    def matrix_for_frame(self, frame_size, input_size, layout):
        """Возвращает K в координатах видео, включая обратный crop/letterbox."""
        width, height = frame_size
        if self.image_size == (width, height):
            return self.matrix.copy()
        input_h, input_w = input_size
        if self.image_size == (input_w, input_h):
            scaled_w, scaled_h, dx, dy = layout
            transform = np.array([[scaled_w / width, 0, dx],
                                  [0, scaled_h / height, dy], [0, 0, 1]])
            return np.linalg.solve(transform, self.matrix)
        cw, ch = self.image_size
        if not np.isclose(cw / ch, width / height, rtol=0.001):
            raise ValueError('Размер калибровки не соответствует видео или входу модели.')
        return np.diag([width / cw, height / ch, 1]) @ self.matrix


@dataclass(frozen=True)
class ApproachCandidate:
    center_3d: np.ndarray
    normal: np.ndarray
    entry_3d: np.ndarray
    center_image: np.ndarray
    entry_image: np.ndarray | None
    plane_outline: np.ndarray
    units: str


@dataclass(frozen=True)
class OpeningDetection:
    class_name: str
    score: float
    center: tuple[float, float] | None
    points: np.ndarray
    usable: np.ndarray
    candidates: tuple[ApproachCandidate, ...]
    geometry_status: str
    ellipse: dict | None


def calculate_opening_geometry(points, usable, *, frame_size, calibration=None,
                               input_size=(352, 640), layout=None,
                               approach_ratio=1.0):
    """По границе строит эллипс и A=G+k·D·n для всех допустимых плоскостей.

    G — восстановленный пространственный центр круга. Предсказанная C —
    отдельная 2D-точка; она не подменяет G и не выбирает неоднозначное решение.
    Без K доступны только 2D-точки и эллипс. k задаётся пользователем.
    """
    points = np.asarray(points, float).reshape(7, 2)
    usable = np.asarray(usable, bool).reshape(7)
    if not np.isfinite(approach_ratio) or approach_ratio <= 0:
        raise ValueError('Удаление точки A должно быть положительным числом диаметров.')
    try:
        ellipse = fit_opening_ellipse(points[:6], usable[:6])
    except (ValueError, np.linalg.LinAlgError, cv2.error):
        return None, (), 'Недостаточно пригодных точек границы'
    if ellipse['radial_residual'] > 0.15:
        return ellipse, (), 'Граница не согласуется с эллипсом'
    if calibration is None:
        return ellipse, (), '2D-окно; загрузите калибровку для 3D'
    width, height = frame_size
    layout = layout or (width, height, 0, 0)
    try:
        K = calibration.matrix_for_frame(frame_size, input_size, layout)
        solved = opening_plane_candidates(points[:6], K, usable=usable[:6],
            diameter=calibration.ring_diameter, distortion=calibration.distortion)
        if solved['ellipse']['radial_residual'] > 0.15:
            return ellipse, (), 'Граница после коррекции не согласуется с эллипсом'
    except (ValueError, np.linalg.LinAlgError, cv2.error) as error:
        return ellipse, (), str(error)
    diameter = calibration.ring_diameter or 1.0
    candidates = []
    for solution in solved['candidates']:
        G, normal = solution['center'], solution['normal']
        A = G + approach_ratio * diameter * normal
        # Возвращаем проекции в исходные, в том числе искажённые, пиксели видео.
        def project(points_3d):
            return cv2.projectPoints(np.asarray(points_3d).reshape(-1, 3),
                np.zeros(3), np.zeros(3), K, calibration.distortion)[0].reshape(-1, 2)
        center_image = project(G)[0]
        entry_image = project(A)[0] if A[2] > 0.000001 else None
        # Контур в плоскости получен из недисторсированного эллипса.
        n = normal; u = np.cross(n, [0, 1, 0])
        if np.linalg.norm(u) < 0.000001:
            u = np.cross(n, [1, 0, 0])
        u /= np.linalg.norm(u); v = np.cross(n, u)
        phase = np.arange(72) * np.pi / 36
        circle = G + diameter / 2 * (np.cos(phase)[:, None] * u + np.sin(phase)[:, None] * v)
        candidates.append(ApproachCandidate(G, n, A, center_image, entry_image,
            project(circle), 'м' if calibration.ring_diameter is not None else 'D'))
    status = 'Два решения плоскости' if len(candidates) == 2 else 'Плоскость восстановлена'
    if any(c.entry_image is None for c in candidates):
        status += '; A за камерой — уменьшите удаление'
    return ellipse, tuple(candidates), status


def _draw_candidate(frame, candidate, index):
    """Рисует проекцию нормали A→G, сохраняя сторону при обрезке краем кадра."""
    height, width = frame.shape[:2]
    color = [(0, 225, 255), (230, 170, 255)][index % 2]
    outline = candidate.plane_outline
    if np.isfinite(outline).all() and np.abs(outline).max() < 1000000:
        cv2.polylines(frame, [np.rint(outline).astype(np.int32)], True, color, 1, cv2.LINE_AA)
    if candidate.entry_image is None:
        return
    center, entry = candidate.center_image, candidate.entry_image
    if not np.isfinite([*center, *entry]).all():
        return
    def pixel(point):
        return tuple(np.rint(np.clip(point, -1000000, 1000000)).astype(int))
    visible, start, end = cv2.clipLine((0, 0, width, height), pixel(entry), pixel(center))
    if visible:
        cv2.arrowedLine(frame, start, end, color, 2, cv2.LINE_AA, tipLength=0.15)
        cv2.circle(frame, start, 4, color, -1)
        cv2.putText(frame, f'G{index + 1}', (max(0, end[0] - 22), max(14, end[1] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        cv2.putText(frame, f'A{index + 1}', (min(start[0] + 4, width - 28), max(14, start[1] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


@torch.inference_mode()
def annotate_opening_frame(model, frame, threshold=0.25, *, predictor=None,
                           calibration=None, approach_ratio=1.0, point_threshold=0.5):
    """Рисует прогноз семи точек и вычисленную геометрию текущего кадра."""
    prepared, layout = prepare_input_frame(frame, model.input_shape[2:])
    image = _video_tensor(prepared, model.head.grid.device)
    if predictor is None:
        detections, coordinates, confidence = model.decode(*model.raw(image))
        mask = detections[0, :, 4] >= threshold
        rows = detections[0, mask].cpu().numpy()
        points = coordinates[0, mask].cpu().numpy()
        confidence = confidence[0, mask].cpu().numpy()
    else:
        rows, points, confidence = predictor(image, threshold)
    sw, sh, dx, dy = layout
    height, width = frame.shape[:2]
    scale = np.array([sw / width, sh / height])
    offset = np.array([dx, dy])
    boxes = (rows[:, :4] - np.tile(offset, 2)) / np.tile(scale, 2)
    points = (points - offset) / scale
    results = []
    for row, box, keypoints, scores in zip(rows, boxes, points, confidence, strict=True):
        if not np.isfinite(box).all() or not np.isfinite(keypoints).all():
            continue
        usable = (scores >= point_threshold) & np.isfinite(scores)
        ellipse, candidates, status = calculate_opening_geometry(keypoints, usable,
            frame_size=(width, height), calibration=calibration,
            input_size=model.input_shape[2:], layout=layout, approach_ratio=approach_ratio)
        coords = np.rint(np.clip(box, 0, [width-1, height-1, width-1, height-1])).astype(int)
        class_name = model.class_names[int(row[5])]
        cv2.rectangle(frame, tuple(coords[:2]), tuple(coords[2:]), (0, 180, 255), 1)
        cv2.putText(frame, f'{class_name} {row[4]:.2f}', (coords[0], max(15, coords[1]-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 180, 255), 1)
        safe = usable & (np.abs(keypoints) < 1000000).all(1)
        draw_opening_points(frame, keypoints, safe)
        for index, candidate in enumerate(candidates):
            _draw_candidate(frame, candidate, index)
        center = tuple(float(v) for v in keypoints[6]) if usable[6] else None
        results.append(OpeningDetection(class_name, float(row[4]), center,
            keypoints.copy(), usable.copy(), candidates, status, ellipse))
    return results
