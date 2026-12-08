"""Показывает центр окна и пространственный вариант подлёта на видео."""

import json
import math
import queue
import threading
import tkinter as tk
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
import torch
from PIL import Image, ImageTk

from Model.Inference import (
    PREDICTION_COLOR,
    draw_boxes,
    fit_opening_ellipse,
    make_frame_predictor,
    predict_frame,
)
from Model.OpeningPose import OpeningPoseYolo26n
from Model.Train import restore_inference_model
from Model.yolo26n import Yolo26nRings

PROJECT_DIR = Path(__file__).resolve().parent  # Каталог программы.
DATA_DIR = PROJECT_DIR / "data"  # Видео и обученные модели.
MODEL_FILE = "yolo26n_pose_best.pt"  # Начальная модель симулятора.
DEFAULT_VIDEO = DATA_DIR / "Fly_by_02.mp4"  # Начальное видео.
CAMERA_FILE = PROJECT_DIR / "camera.json"  # Параметры объектива и кольца.
CONFIDENCE_THRESHOLD = 0.25  # Минимальная уверенность детекции.
POINT_THRESHOLD = 0.5  # Минимальная пригодность отдельной точки.
VECTOR_COLORS = ((0, 200, 255), (255, 160, 80))  # A1 и A2, BGR.


def load_camera(path=CAMERA_FILE):
    """Загружает измеренную калибровку и настройки геометрии из JSON."""
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def project_camera(points, matrix, distortion):
    """Проецирует пространственные точки с учётом дисторсии объектива."""
    pixels, _ = cv2.projectPoints(
        np.asarray(points, dtype=np.float64).reshape(-1, 1, 3),
        np.zeros(3),
        np.zeros(3),
        matrix,
        distortion,
    )
    return pixels.reshape(-1, 2)


def frame_camera_matrix(camera, frame_size):
    """Приводит калибровку к полному или обрезанному кадру платформы."""
    width, height = frame_size
    camera_width, camera_height = camera["image_size"]
    matrix = np.asarray(camera["camera_matrix"], dtype=np.float64).copy()
    if width * camera_height != height * camera_width:
        if (camera_width, camera_height) == (
            640,
            360,
        ) and width * 352 == height * 640:
            # Режим платформы 640×352 — центральная обрезка 640×360.
            # Убираются четыре строки сверху и снизу. Фокус не меняется,
            # а начало координат кадра сдвигается относительно калибровки.
            matrix[1, 2] -= 4
        else:
            raise ValueError(
                "Пропорции видео отличаются от калибровки камеры."
            )
    # После обрезки масштаб одинаков по обеим осям: например,
    # для 1280×704 множитель равен 2, а смещение центра — 8 пикселей.
    matrix[0] *= width / camera_width
    matrix[1] *= width / camera_width
    return matrix


def approach_vectors(points, usable, factor, camera, frame_size):
    """Восстанавливает круговые плоскости и выбирает вариант по центру C."""
    width = frame_size[0]
    camera_width = camera["image_size"][0]
    matrix = frame_camera_matrix(camera, frame_size)
    distortion = np.asarray(camera["distortion_coefficients"], dtype=float)
    diameter = camera["ring_diameter_mm"]

    # Расчёт плоскости использует исправленные лучи. Отрисовка ниже
    # возвращает дисторсию, чтобы совпадать с исходным видеокадром.
    corrected = cv2.undistortPoints(
        np.asarray(points[:6], dtype=np.float64).reshape(-1, 1, 2),
        matrix,
        distortion,
        P=matrix,
    ).reshape(-1, 2)
    try:
        ellipse = fit_opening_ellipse(corrected, usable[:6])
    except (ValueError, np.linalg.LinAlgError, cv2.error):
        return None
    if ellipse["radial_residual"] > 0.15:
        return None

    # Обратная проекция эллипса задаёт конус лучей из центра камеры.
    # Два круговых сечения конуса дают два допустимых положения кольца.
    inverse_shape = np.linalg.inv(ellipse["shape"])
    center = ellipse["center"]
    conic = np.zeros((3, 3))
    conic[:2, :2] = inverse_shape
    conic[:2, 2] = conic[2, :2] = -inverse_shape @ center
    conic[2, 2] = center @ inverse_shape @ center - 1
    cone = matrix.T @ conic @ matrix
    values, vectors = np.linalg.eigh((cone + cone.T) / 2)
    low, middle, high = values
    if not low < 0 < middle <= high:
        return None
    axis_low, axis_middle, axis_high = vectors.T
    first = np.sqrt(max(0, (high - middle) / (high - low)))
    second = np.sqrt(max(0, (middle - low) / (high - low)))

    # Направление короткой оси нужно только для прежних подписей A1/A2.
    _, axes = np.linalg.eigh(ellipse["shape"])
    direction = axes[:, 0]
    if direction[0] < 0 or (direction[0] == 0 and direction[1] < 0):
        direction = -direction
    if usable[6]:
        reference = points[6]
    else:
        ray = np.linalg.solve(matrix, np.r_[ellipse["center"], 1])
        reference = project_camera([ray], matrix, distortion)[0]
    candidates = []
    for sign in (-1, 1):
        normal = sign * first * axis_high + second * axis_low
        tangent = second * axis_high - sign * first * axis_low
        basis = np.stack((axis_middle, tangent), axis=1)
        cross = basis.T @ cone @ normal
        scale = cross @ cross / middle**2 - (normal @ cone @ normal) / middle
        if scale <= 0:
            continue
        plane_distance = diameter / 2 / np.sqrt(scale)
        center_3d = plane_distance * (normal - basis @ cross / middle)
        if center_3d[2] < 0:
            center_3d = -center_3d
        # Положительная Z направлена от камеры. Нормаль обращаем
        # в полупространство камеры: n·C < 0, A = C + k·D·n.
        if normal @ center_3d > 0:
            normal = -normal
        normal /= np.linalg.norm(normal)
        z_radius = diameter / 2 * np.hypot(axis_middle[2], tangent[2])
        if center_3d[2] <= z_radius:
            continue
        if any(
            np.linalg.norm(normal - c["normal"]) < 0.000001
            and np.linalg.norm(center_3d - c["center_3d"]) < 0.000001
            for c in candidates
        ):
            continue
        entry_3d = center_3d + factor * diameter * normal
        center_image = project_camera([center_3d], matrix, distortion)[0]
        entry = (
            project_camera([entry_3d], matrix, distortion)[0]
            if entry_3d[2] > 0.000001
            else None
        )
        projected_direction = (
            entry - center_image if entry is not None else normal[:2]
        )
        label = "A1" if np.dot(projected_direction, direction) >= 0 else "A2"
        candidates.append(
            dict(
                label=label,
                center=center_image,
                entry=entry,
                center_3d=center_3d,
                entry_3d=entry_3d,
                normal=normal,
                center_error_px=float(
                    np.linalg.norm(center_image - reference)
                ),
            )
        )
    if not candidates:
        return None

    # Расстояния до камеры у двух симметричных решений могут совпадать.
    # Дополнительный ориентир — отдельный прогноз C. Его преимущество
    # должно быть заметным, иначе выбранная стрелка помечается знаком ?.
    candidates.sort(key=lambda c: c["center_error_px"])
    selected = candidates[0]
    margin = (
        candidates[1]["center_error_px"] - selected["center_error_px"]
        if len(candidates) > 1
        else None
    )
    ambiguous = len(candidates) > 1 and (
        not usable[6]
        or margin < camera["center_choice_margin_px"] * width / camera_width
    )
    entry = selected["entry"]
    return dict(
        **selected,
        candidates=candidates,
        ambiguous=ambiguous,
        selection_margin_px=margin,
        center_source="spatial",
        tilt=math.degrees(
            math.acos(np.clip(abs(selected["normal"][2]), 0, 1))
        ),
        length=float(np.linalg.norm(entry - selected["center"]))
        if entry is not None
        else 0.0,
        distance_mm=float(np.linalg.norm(selected["center_3d"])),
        depth_mm=float(selected["center_3d"][2]),
        entry_distance_mm=float(np.linalg.norm(selected["entry_3d"])),
        entry_depth_mm=float(selected["entry_3d"][2]),
    )


def draw_predictions(frame, prediction, class_names, factor, camera):
    """Рисует один выбранный пространственный вектор и центр окна."""
    rows, points, confidence = prediction
    draw_boxes(
        frame,
        rows[:, :4],
        rows[:, 5],
        class_names,
        rows[:, 4],
        color=PREDICTION_COLOR,
    )
    objects = []
    height, width = frame.shape[:2]
    for index, row in enumerate(rows):
        item = dict(
            name=class_names[int(row[5])],
            score=float(row[4]),
            points=None,
            usable=None,
            geometry=None,
        )
        if points is not None:
            coordinates = points[index]
            usable = (confidence[index] >= POINT_THRESHOLD) & np.isfinite(
                coordinates
            ).all(axis=1)
            geometry = approach_vectors(
                coordinates, usable, factor, camera, (width, height)
            )
            item.update(points=coordinates, usable=usable, geometry=geometry)
            # Граница нужна для расчёта, но на видео показываем только центр.
            center_point = (
                geometry["center"]
                if geometry is not None
                else coordinates[6]
                if usable[6]
                else None
            )
            if center_point is not None:
                center = tuple(np.rint(center_point).astype(int))
                label = "C"
                cv2.circle(frame, center, 5, PREDICTION_COLOR, -1)
                cv2.putText(
                    frame,
                    label,
                    (center[0] + 7, center[1] - 7),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    PREDICTION_COLOR,
                    2,
                )
            if geometry is not None:
                if geometry["length"] >= 1:
                    entry = geometry["entry"]
                    color = VECTOR_COLORS[geometry["label"] == "A2"]
                    if entry is not None:
                        start = tuple(np.rint(entry).astype(int))
                        visible, start, end = cv2.clipLine(
                            (0, 0, width, height),
                            start,
                            center,
                        )
                        if visible:
                            cv2.arrowedLine(
                                frame, start, end, color, 2, tipLength=0.12
                            )
                            cv2.circle(frame, start, 5, color, -1)
                            position = (
                                min(width - 32, start[0] + 7),
                                max(15, start[1] - 7),
                            )
                            cv2.putText(
                                frame,
                                geometry["label"]
                                + ("?" if geometry["ambiguous"] else ""),
                                position,
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                color,
                                2,
                            )
        objects.append(item)
    return objects


def write_video(
    model, source, destination, factor, predictor, cancel, progress, camera
):
    """Сохраняет разметку всех кадров, сохраняя размер и частоту видео."""
    capture = cv2.VideoCapture(str(source))
    writer = None
    destination = Path(destination)
    # До успешного завершения старый файл результата остаётся на месте.
    with NamedTemporaryFile(
        dir=destination.parent, suffix=".mp4", delete=False
    ) as temporary:
        staged = Path(temporary.name)
    try:
        if not capture.isOpened():
            raise OSError("Не удалось открыть исходное видео.")
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        writer = cv2.VideoWriter(
            str(staged),
            cv2.CAP_MSMF,
            cv2.VideoWriter_fourcc(*"avc1"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise OSError("Не удалось создать видео H.264.")
        count = 0
        while not cancel.is_set():
            ok, frame = capture.read()
            if not ok:
                break
            prediction = predict_frame(
                model, frame, CONFIDENCE_THRESHOLD, predictor=predictor
            )
            draw_predictions(
                frame, prediction, model.class_names, factor, camera
            )
            writer.write(frame)
            count += 1
            if count % 15 == 0:
                progress(count, total)
        if not cancel.is_set():
            if count == 0 or (total > 0 and count < total):
                raise OSError("Исходное видео прочитано не полностью.")
            writer.release()
            writer = None
            staged.replace(destination)
        return count
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        staged.unlink(missing_ok=True)


class SimulatorApp:
    """Воспроизводит видео, показывает прогнозы и записывает разметку."""

    def __init__(self, root):
        self.root = root
        self.camera = load_camera()  # Калибровка объектива и диаметр окна.
        self.model = None  # Загруженная сеть на CPU или CUDA.
        self.predictor = None  # Захваченный граф CUDA для быстрого прогона.
        self.capture = None  # Декодер видео для просмотра.
        self.raw_frame = None  # Исходный кадр без наложений.
        self.frame = None  # Текущий кадр с разметкой.
        self.prediction = None  # Кэш прогноза для изменения длины на паузе.
        self.objects = []  # Объекты текущего кадра для таблицы.
        self.photo = None  # Буфер изображения Tkinter.
        self.video_job = None  # Следующее чтение кадра через Tk.after.
        self.frame_period = 1 / 30  # Интервал показа до открытия видео.
        self.frame_deadline = 0.0  # Плановое время следующего кадра.
        self.export_thread = None  # Запись видео выполняется отдельно от UI.
        self.export_events = queue.Queue()  # Сообщения записи для Tkinter.
        self.export_cancel = (
            threading.Event()
        )  # Остановка записи при закрытии.
        self.video_file = tk.StringVar(
            root, str(DEFAULT_VIDEO) if DEFAULT_VIDEO.is_file() else ""
        )
        self.model_file = tk.StringVar(root)
        self.approach_ratio = tk.StringVar(root, "1.0")
        self.status = tk.StringVar(root, "Выберите модель.")
        self.video_status = tk.StringVar(
            root, "Выберите видео и нажмите «Пуск»."
        )
        self.details = tk.StringVar(root, "Выберите кольцо в таблице.")
        self.file_buttons = []

        root.title("Симулятор подлёта к кольцу")
        root.geometry("1260x760")
        root.minsize(960, 560)
        root.protocol("WM_DELETE_WINDOW", self.close)
        layout = ttk.Frame(root, padding=12)
        layout.pack(fill="both", expand=True)
        layout.columnconfigure(1, weight=1)
        layout.rowconfigure(3, weight=1)
        self.add_file_row(
            layout, 0, "Видео", self.video_file, self.choose_video
        )
        self.add_file_row(
            layout, 1, "Модель", self.model_file, self.choose_model
        )
        settings = ttk.Frame(layout)
        settings.grid(row=2, column=0, columnspan=3, sticky="ew", pady=5)
        ttk.Label(settings, text="Удаление, диаметров окна:").pack(side="left")
        self.ratio_input = ttk.Spinbox(
            settings,
            from_=0.0,
            to=3.0,
            increment=0.1,
            width=6,
            textvariable=self.approach_ratio,
            command=self.refresh_annotation,
        )
        self.ratio_input.pack(side="left", padx=8)
        self.ratio_input.bind("<Return>", self.refresh_annotation)
        self.ratio_input.bind("<FocusOut>", self.refresh_annotation)
        ttk.Label(
            settings,
            text="Выбор A→C по центру; ? — неоднозначно. Дистанции расчётные.",
        ).pack(side="left")

        panels = ttk.Panedwindow(layout, orient=tk.HORIZONTAL)
        panels.grid(row=3, column=0, columnspan=3, sticky="nsew", pady=10)
        video_panel = ttk.Labelframe(panels, text="Видео", padding=6)
        self.canvas = tk.Canvas(
            video_panel, background="#20242a", highlightthickness=0
        )
        self.canvas.pack(fill="both", expand=True)
        self.video_image = self.canvas.create_image(0, 0)
        self.canvas.bind("<Configure>", self.render_video_frame)
        controls = ttk.Frame(video_panel)
        controls.pack(fill="x", pady=(8, 0))
        self.play_button = ttk.Button(
            controls, text="Пуск", command=self.play_video
        )
        self.pause_button = ttk.Button(
            controls, text="Пауза", command=self.pause_video
        )
        self.stop_button = ttk.Button(
            controls, text="Стоп", command=self.stop_video
        )
        self.save_button = ttk.Button(
            controls, text="Сохранить видео…", command=self.save_video
        )
        for button in (
            self.play_button,
            self.pause_button,
            self.stop_button,
            self.save_button,
        ):
            button.pack(side="left", padx=(0, 6))
        ttk.Label(video_panel, textvariable=self.video_status).pack(anchor="w")
        panels.add(video_panel, weight=3)
        table_panel = ttk.Labelframe(panels, text="Текущий кадр", padding=6)
        columns = ("class", "score", "center", "boundary", "tilt", "distance")
        self.table = ttk.Treeview(
            table_panel, columns=columns, show="headings"
        )
        for key, title, width in (
            ("class", "Кольцо", 65),
            ("score", "Уверенность", 85),
            ("center", "Центр (x, y)", 110),
            ("boundary", "Точки", 55),
            ("tilt", "Наклон ≈", 80),
            ("distance", "До C ≈, мм", 95),
        ):
            self.table.heading(key, text=title)
            self.table.column(key, width=width, anchor="center")
        self.table.pack(fill="both", expand=True)
        self.table.bind("<<TreeviewSelect>>", self.show_details)
        ttk.Label(
            table_panel,
            textvariable=self.details,
            justify="left",
            wraplength=440,
        ).pack(fill="x", pady=8)
        panels.add(table_panel, weight=2)
        ttk.Label(layout, textvariable=self.status).grid(
            row=4,
            column=0,
            columnspan=3,
            sticky="w",
        )
        self.update_controls()

    def add_file_row(self, parent, row, title, value, command):
        """Добавляет путь и кнопку выбора файла."""
        ttk.Label(parent, text=title).grid(
            row=row, column=0, sticky="w", padx=(0, 8), pady=3
        )
        ttk.Entry(parent, textvariable=value, state="readonly").grid(
            row=row,
            column=1,
            sticky="ew",
        )
        button = ttk.Button(parent, text="Выбрать…", command=command)
        button.grid(row=row, column=2, padx=(8, 0))
        self.file_buttons.append(button)

    def choose_video(self):
        """Выбирает ролик и возвращает позицию чтения в начало."""
        path = filedialog.askopenfilename(
            parent=self.root,
            initialdir=DATA_DIR,
            title="Выберите видео",
            filetypes=(("Видео", "*.mp4 *.avi *.mov *.mkv"),),
        )
        if path:
            self.video_file.set(path)
            self.stop_video()

    def choose_model(self):
        """Выбирает веса детектора или модели семи точек."""
        path = filedialog.askopenfilename(
            parent=self.root,
            initialdir=DATA_DIR,
            title="Выберите модель",
            filetypes=(("PyTorch", "*.pt"),),
        )
        if path:
            self.load_model(Path(path))

    def load_model(self, path):
        """Читает веса, объединяет Conv/BN и готовит быстрый прогон."""
        self.pause_video()
        self.status.set(f"Загрузка {path.name}…")
        self.root.update_idletasks()
        try:
            device = torch.device(
                "cuda:0" if torch.cuda.is_available() else "cpu"
            )
            state = torch.load(path, map_location="cpu", weights_only=True)
            names = tuple(state["class_names"])
            weights = state["weights"]
            model_class = (
                OpeningPoseYolo26n
                if "pose_heads.0.4.weight" in weights
                else Yolo26nRings
            )
            model = restore_inference_model(
                model_class(names), weights, device, fuse=True
            )
            predictor = make_frame_predictor(model)
        except (OSError, KeyError, RuntimeError, ValueError) as error:
            self.status.set("Не удалось загрузить модель.")
            messagebox.showerror("Модель", str(error), parent=self.root)
            return
        self.model, self.predictor = model, predictor
        self.model_file.set(str(path))
        mode = f"{device}, CUDA Graph" if predictor else str(device)
        self.status.set(
            f"{path.name} — {mode}. Калибровка: {CAMERA_FILE.name}."
        )
        if self.raw_frame is not None:
            self.prediction = predict_frame(
                model,
                self.raw_frame,
                CONFIDENCE_THRESHOLD,
                predictor=predictor,
            )
            self.refresh_annotation()
        self.update_controls()

    def read_ratio(self):
        """Читает неотрицательный множитель длины вектора."""
        factor = float(self.approach_ratio.get().replace(",", "."))
        if not math.isfinite(factor) or factor < 0:
            raise ValueError("Введите неотрицательное удаление.")
        return factor

    def refresh_annotation(self, _event=None):
        """Меняет только геометрию и рисунок, используя сохранённый прогноз."""
        try:
            factor = self.read_ratio()
        except ValueError:
            self.video_status.set(
                "Введите неотрицательное число в поле удаления."
            )
            return
        if self.raw_frame is None:
            return
        self.frame = self.raw_frame.copy()
        self.objects = (
            draw_predictions(
                self.frame,
                self.prediction,
                self.model.class_names,
                factor,
                self.camera,
            )
            if self.prediction is not None
            else []
        )
        self.update_table()
        self.render_video_frame()

    def play_video(self):
        """Открывает видео или продолжает воспроизведение после паузы."""
        if self.video_job is not None or self.export_thread is not None:
            return
        try:
            self.read_ratio()
        except ValueError:
            self.video_status.set("Исправьте удаление перед запуском видео.")
            return
        if self.capture is None:
            self.capture = cv2.VideoCapture(self.video_file.get())
            if not self.capture.isOpened():
                self.capture.release()
                self.capture = None
                self.video_status.set("Не удалось открыть видео.")
                return
            fps = self.capture.get(cv2.CAP_PROP_FPS) or 30.0
            self.frame_period = 1 / fps
        self.frame_deadline = perf_counter()
        self.read_video_frame()

    def read_video_frame(self):
        """Читает один кадр и планирует показ по частоте исходного видео."""
        self.video_job = None
        started = perf_counter()
        ok, frame = self.capture.read()
        if not ok:
            self.capture.release()
            self.capture = None
            self.video_status.set("Видео завершено.")
            self.update_controls()
            return
        self.raw_frame = frame
        try:
            self.prediction = (
                predict_frame(
                    self.model,
                    frame,
                    CONFIDENCE_THRESHOLD,
                    predictor=self.predictor,
                )
                if self.model is not None
                else None
            )
            self.refresh_annotation()
        except (RuntimeError, ValueError, cv2.error) as error:
            self.video_status.set("Ошибка обработки. Видео приостановлено.")
            self.update_controls()
            messagebox.showerror(
                "Обработка видео", str(error), parent=self.root
            )
            return
        position = int(self.capture.get(cv2.CAP_PROP_POS_FRAMES))
        self.video_status.set(f"Кадр {position}")
        self.frame_deadline = max(
            self.frame_deadline + self.frame_period, started
        )
        delay = max(1, round((self.frame_deadline - perf_counter()) * 1000))
        self.video_job = self.root.after(delay, self.read_video_frame)
        self.update_controls()

    def update_table(self):
        """Обновляет строки на месте, сохраняя выбранное кольцо."""
        rows = self.table.get_children()
        for index, item in enumerate(self.objects):
            geometry = item["geometry"]
            center = (
                geometry["center"]
                if geometry
                else (
                    item["points"][6]
                    if item["points"] is not None and item["usable"][6]
                    else None
                )
            )
            position = (
                f"{center[0]:.1f}, {center[1]:.1f}"
                if center is not None
                else "—"
            )
            boundary = (
                f"{item['usable'][:6].sum()}/6"
                if item["usable"] is not None
                else "—"
            )
            tilt = f"{geometry['tilt']:.1f}°" if geometry else "—"
            distance = f"{geometry['distance_mm']:.0f}" if geometry else "—"
            values = (
                item["name"],
                f"{item['score']:.1%}",
                position,
                boundary,
                tilt,
                distance,
            )
            if index < len(rows):
                self.table.item(rows[index], values=values)
            else:
                self.table.insert("", "end", values=values)
        if len(rows) > len(self.objects):
            self.table.delete(*rows[len(self.objects) :])
        self.show_details()

    def show_details(self, _event=None):
        """Показывает координаты, глубину и основание выбора вектора."""
        selected = self.table.selection()
        if not selected:
            self.details.set("Выберите кольцо в таблице.")
            return
        item = self.objects[self.table.index(selected[0])]
        if item["points"] is None:
            self.details.set("Детектор выдаёт рамки; для точек выберите Pose.")
            return
        lines = []
        for index, (point, valid) in enumerate(
            zip(item["points"], item["usable"])
        ):
            label = "C" if index == 6 else str(index + 1)
            lines.append(
                f"{label}: {point[0]:.1f}, {point[1]:.1f}"
                if valid
                else f"{label}: нет пригодного прогноза"
            )
        geometry = item["geometry"]
        if geometry is None:
            lines.append("Для расчёта нужен эллипс минимум по пяти точкам.")
        else:
            lines.append(
                f"Наклон ≈ {geometry['tilt']:.1f}°; "
                f"длина ≈ {geometry['length']:.1f} px"
            )
            lines += [
                f"До C ≈ {geometry['distance_mm']:.0f} мм; "
                f"Z центра ≈ {geometry['depth_mm']:.0f} мм",
                f"До A ≈ {geometry['entry_distance_mm']:.0f} мм; "
                f"Z точки A ≈ {geometry['entry_depth_mm']:.0f} мм",
                f"Выбран {geometry['label']} по согласованию с центром C.",
            ]
            normal = ", ".join(f"{value:.3f}" for value in geometry["normal"])
            lines.append(f"Нормаль к камере: ({normal})")
            if geometry["ambiguous"]:
                lines.append("? — выбор стороны неоднозначен.")
            if geometry["entry"] is None:
                lines.append("A позади камеры. Уменьшите удаление.")
            for candidate in geometry["candidates"]:
                lines.append(
                    f"{candidate['label']}: ошибка центра "
                    f"{candidate['center_error_px']:.1f} px"
                )
        self.details.set("\n".join(lines))

    def render_video_frame(self, _event=None):
        """Вписывает изображение в панель и обновляет буфер Tk на месте."""
        if self.frame is None:
            return
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        frame_height, frame_width = self.frame.shape[:2]
        scale = min(width / frame_width, height / frame_height)
        size = (
            max(1, round(frame_width * scale)),
            max(1, round(frame_height * scale)),
        )
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(self.frame, size, interpolation=interpolation)
        image = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        if (
            self.photo is None
            or (self.photo.width(), self.photo.height()) != size
        ):
            self.photo = ImageTk.PhotoImage(image, master=self.root)
            self.canvas.itemconfigure(self.video_image, image=self.photo)
        else:
            self.photo.paste(image)
        self.canvas.coords(self.video_image, width / 2, height / 2)

    def pause_video(self):
        """Сохраняет кадр и позицию декодера до продолжения просмотра."""
        if self.video_job is not None:
            self.root.after_cancel(self.video_job)
            self.video_job = None
        self.video_status.set("Пауза")
        self.update_controls()

    def stop_video(self):
        """Сбрасывает просмотр и освобождает декодер."""
        self.pause_video()
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self.frame = self.raw_frame = self.prediction = None
        self.objects = []
        self.photo = None
        self.canvas.itemconfigure(self.video_image, image="")
        self.update_table()
        self.video_status.set("Видео готово к воспроизведению.")
        self.update_controls()

    def update_controls(self):
        """Не допускает одновременный просмотр и запись одним CUDA Graph."""
        exporting = self.export_thread is not None
        playing = self.video_job is not None
        states = (
            (self.play_button, bool(self.video_file.get()) and not playing),
            (self.pause_button, playing),
            (self.stop_button, self.raw_frame is not None),
            (
                self.save_button,
                self.model is not None and bool(self.video_file.get()),
            ),
        )
        for widget, enabled in states:
            widget.state(
                ["!disabled"] if enabled and not exporting else ["disabled"]
            )
        for widget in (*self.file_buttons, self.ratio_input):
            widget.state(["disabled"] if exporting else ["!disabled"])

    def save_video(self):
        """Запрашивает файл результата и запускает запись в рабочем потоке."""
        try:
            factor = self.read_ratio()
        except ValueError:
            self.video_status.set("Исправьте удаление перед записью.")
            return
        source = Path(self.video_file.get())
        destination = filedialog.asksaveasfilename(
            parent=self.root,
            title="Сохраните размеченное видео",
            initialdir=source.parent,
            initialfile=f"{source.stem}_annotated.mp4",
            defaultextension=".mp4",
            filetypes=(("Видео MP4", "*.mp4"),),
        )
        if not destination:
            return
        if Path(destination).resolve() == source.resolve():
            messagebox.showerror(
                "Запись",
                "Выберите другой файл для результата.",
                parent=self.root,
            )
            return
        self.pause_video()
        self.export_cancel.clear()

        def worker():
            try:
                count = write_video(
                    self.model,
                    source,
                    destination,
                    factor,
                    self.predictor,
                    self.export_cancel,
                    lambda done, total: self.export_events.put(
                        ("progress", (done, total))
                    ),
                    self.camera,
                )
                self.export_events.put(("done", count))
            except Exception as error:
                self.export_events.put(("error", str(error)))

        self.export_thread = threading.Thread(target=worker, daemon=True)
        self.export_thread.start()
        self.video_status.set("Запись размеченного видео…")
        self.update_controls()
        self.root.after(100, self.poll_export)

    def poll_export(self):
        """Переносит прогресс и результат рабочего потока в интерфейс."""
        finished = False
        while not self.export_events.empty():
            kind, value = self.export_events.get_nowait()
            if kind == "progress":
                done, total = value
                self.video_status.set(f"Запись: {done}/{total} кадров")
            else:
                finished = True
                if kind == "done":
                    self.video_status.set(f"Видео сохранено: {value} кадров.")
                else:
                    self.video_status.set("Ошибка записи видео.")
                    messagebox.showerror("Запись", value, parent=self.root)
        if finished:
            self.export_thread.join()
            self.export_thread = None
            self.update_controls()
        else:
            self.root.after(100, self.poll_export)

    def close(self):
        """Останавливает обработку и освобождает файлы до закрытия окна."""
        self.export_cancel.set()
        if self.export_thread is not None and self.export_thread.is_alive():
            self.root.after(100, self.close)
            return
        self.stop_video()
        self.root.destroy()


def main():
    """Открывает симулятор и подставляет модель из каталога данных."""
    root = tk.Tk()
    app = SimulatorApp(root)
    default_model = DATA_DIR / MODEL_FILE
    if default_model.is_file():
        root.after_idle(app.load_model, default_model)
    root.mainloop()


if __name__ == "__main__":
    main()
