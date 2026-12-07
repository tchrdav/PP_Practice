"""Эллипс и кандидаты плоскости круглого окна по граничным точкам."""

import cv2
import numpy as np


def fit_opening_ellipse(points, usable=None):
    """Строит эллипс по минимум пяти точкам границы, без центральной C."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    valid = np.isfinite(points).all(axis=1)
    if usable is not None:
        valid &= np.asarray(usable, dtype=bool).reshape(-1)
    points = points[valid]
    if len(points) < 5 or len(np.unique(points, axis=0)) < 5:
        raise ValueError("Для эллипса нужны минимум пять различных точек границы.")
    center, axes, angle = cv2.fitEllipseDirect(points.astype(np.float32))
    if min(axes) <= 0.01 or max(axes) > 100000:
        raise ValueError("Точки не задают устойчивый эллипс.")
    phase = np.deg2rad(angle)
    rotation = np.array([[np.cos(phase), -np.sin(phase)],
                         [np.sin(phase), np.cos(phase)]])
    shape = rotation @ np.diag((np.asarray(axes) / 2) ** 2) @ rotation.T
    center = np.asarray(center)
    delta = points - center
    radius = np.sqrt(np.maximum(np.einsum(
        'ni,ij,nj->n', delta, np.linalg.inv(shape), delta,
    ), 0))
    return dict(center=center, shape=shape, axes=np.asarray(axes),
                angle_deg=float(angle), point_count=len(points),
                radial_residual=float(np.mean(np.abs(radius - 1))))


def ellipse_curve(ellipse, count=96):
    """Возвращает точки эллипса для отрисовки."""
    values, vectors = np.linalg.eigh(ellipse['shape'])
    phase = np.arange(count) * 2 * np.pi / count
    circle = np.stack([np.cos(phase), np.sin(phase)], axis=1)
    return ellipse['center'] + circle @ (vectors * np.sqrt(values)).T


def project_camera(points, camera_matrix):
    """Проецирует точки из системы камеры; точки должны быть перед ней."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if not np.isfinite(points).all() or np.any(points[:, 2] <= 0.000001):
        raise ValueError("Проецируемая точка должна находиться перед камерой.")
    homogeneous = points @ np.asarray(camera_matrix, dtype=float).T
    return homogeneous[:, :2] / homogeneous[:, 2:]


def opening_plane_candidates(boundary_points, camera_matrix, *,
                             usable=None, diameter=None, distortion=None):
    """Восстанавливает все допустимые плоскости кругового отверстия.

    K должна соответствовать именно координатам переданного JPEG.
    При неизвестном диаметре координаты выражены в единицах диаметра.
    Центральная точка C не включается в контур. По одному эллипсу возможны
    два решения; функция не выдаёт один из вариантов за достоверный.
    """
    K = np.asarray(camera_matrix, dtype=float)
    if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("Нужна калиброванная матрица камеры K размера 3×3.")
    if not np.allclose(K[2], [0, 0, 1]):
        raise ValueError("Последняя строка матрицы K должна быть [0, 0, 1].")
    size = 1.0 if diameter is None else float(diameter)
    if not np.isfinite(size) or size <= 0:
        raise ValueError("Диаметр должен быть положительным.")
    points = np.asarray(boundary_points, dtype=float).reshape(-1, 2)
    if distortion is not None:
        points = cv2.undistortPoints(
            points.reshape(-1, 1, 2), K, np.asarray(distortion, dtype=float), P=K,
        ).reshape(-1, 2)
    ellipse = fit_opening_ellipse(points, usable)
    q = np.linalg.inv(ellipse['shape']); c = ellipse['center']
    conic = np.zeros((3, 3)); conic[:2, :2] = q
    conic[:2, 2] = conic[2, :2] = -q @ c
    conic[2, 2] = c @ q @ c - 1
    cone = K.T @ conic @ K; cone = (cone + cone.T) / 2
    values, vectors = np.linalg.eigh(cone)
    if not (values[0] < 0 < values[1] <= values[2]):
        raise ValueError("Эллипс не задаёт круговое сечение перед камерой.")
    l3, l2, l1 = values; v3, v2, v1 = vectors.T
    a = np.sqrt(max(0, (l1 - l2) / (l1 - l3)))
    b = np.sqrt(max(0, (l2 - l3) / (l1 - l3)))
    solutions = []
    for sign in [-1, 1]:
        normal = sign * a * v1 + b * v3
        tangent = b * v1 - sign * a * v3
        basis = np.stack([v2, tangent], axis=1)
        cross = basis.T @ cone @ normal
        factor = cross @ cross / l2 ** 2 - (normal @ cone @ normal) / l2
        if factor <= 0:
            continue
        distance = size / 2 / np.sqrt(factor)
        center = distance * (normal - basis @ cross / l2)
        if center[2] < 0:
            center = -center
        if normal @ center > 0:
            normal = -normal
        normal /= np.linalg.norm(normal)
        phase = np.arange(96) * np.pi / 48
        circle = center + size / 2 * (
            np.cos(phase)[:, None] * v2 + np.sin(phase)[:, None] * tangent
        )
        if circle[:, 2].min() <= 0:
            continue
        if any(np.linalg.norm(center - s['center']) < 0.000001 and
               np.linalg.norm(normal - s['normal']) < 0.000001 for s in solutions):
            continue
        solutions.append(dict(center=center, normal=normal,
                              plane_offset=float(normal @ center),
                              center_image=project_camera(center, K)[0],
                              circle_image=project_camera(circle, K),
                              units='diameter' if diameter is None else 'diameter_units'))
    if not solutions:
        raise ValueError("Нет допустимой плоскости круглого окна перед камерой.")
    return dict(ellipse=ellipse, candidates=solutions, ambiguous=len(solutions) > 1)
