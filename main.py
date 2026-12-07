"""Воспроизводит видео, показывает точки окна и вычисляет геометрию подлёта."""

import math
import tkinter as tk
from pathlib import Path
from time import perf_counter
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk


PROJECT_DIR = Path(__file__).resolve().parent  # Каталог исходников.
DATA_DIR = PROJECT_DIR / "data"  # Исходное видео и веса.
DEFAULT_VIDEO = DATA_DIR / "Fly_by_01.mp4"  # Ролик по умолчанию.
DEFAULT_MODEL = DATA_DIR / "pose" / "yolo26n_opening7_best.pt"
CONFIDENCE_THRESHOLD = 0.25  # Минимальная уверенность детекции.


class SimulatorApp:
    """Показывает кадры и объекты, найденные моделью Pose."""

    def __init__(self, root):
        self.root = root
        self.model = None  # Сеть для обработки кадров видео.
        self.pose_predictor = None  # Быстрый прогон графа CUDA.
        self.opening_model = False  # Семь точек окна либо прежняя модель A.
        self.calibration = None
        self.calibration_file = tk.StringVar(root, "Не задана — доступны точки и 2D-окно")
        self.approach_ratio = tk.StringVar(root, "1.0")
        self.current_detections = []
        self.video_file = tk.StringVar(root)
        self.model_file = tk.StringVar(root)
        self.status = tk.StringVar(root, "Выберите файл модели Pose.")
        self.video_status = tk.StringVar(root, "Выберите видео.")
        self.capture = None  # Декодер открытого видео OpenCV.
        self.frame = None  # Последний кадр для показа при паузе.
        self.raw_frame = None  # Кадр без разметки для пересчёта на паузе.
        self.photo = None  # Tkinter хранит только имя изображения.
        self.video_job = None  # Запланированное чтение кадра.
        self.frame_period = 1 / 30  # Запасной интервал между кадрами.
        self.frame_deadline = 0.0  # Время показа следующего кадра.
        if DEFAULT_VIDEO.is_file():
            self.video_file.set(str(DEFAULT_VIDEO))
            self.video_status.set("Видео готово к воспроизведению.")

        root.title("Симулятор обнаружения и геометрии окна пролёта")
        root.geometry("1260x760")
        root.minsize(960, 560)
        root.protocol("WM_DELETE_WINDOW", self.close)

        layout = ttk.Frame(root, padding=12)
        layout.pack(fill="both", expand=True)
        layout.columnconfigure(1, weight=1)
        layout.rowconfigure(4, weight=1)
        self.add_file_row(layout, 0, "Видео", self.video_file,
                          self.choose_video)
        self.add_file_row(layout, 1, "Модель", self.model_file,
                          self.choose_model)
        self.add_file_row(layout, 2, "Калибровка", self.calibration_file,
                          self.choose_calibration)
        geometry_controls = ttk.Frame(layout)
        geometry_controls.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(5, 0))
        ttk.Label(geometry_controls, text="Удаление точки A, диаметров окна:").pack(side="left")
        approach_input = ttk.Spinbox(geometry_controls, from_=0.1, to=3.0,
            increment=0.1, width=6, textvariable=self.approach_ratio,
            command=self.refresh_annotation)
        approach_input.pack(side="left", padx=(6, 10))
        approach_input.bind("<Return>", self.refresh_annotation)
        approach_input.bind("<FocusOut>", self.refresh_annotation)
        ttk.Label(geometry_controls,
            text="A→G — подлёт по нормали; C — прогноз центра, G — центр круга из расчёта").pack(side="left")

        panels = ttk.Panedwindow(layout, orient=tk.HORIZONTAL)
        panels.grid(row=4, column=0, columnspan=3, sticky="nsew", pady=10)

        video_panel = ttk.Labelframe(panels, text="Видео", padding=6)
        self.video_canvas = tk.Canvas(
            video_panel, background="#20242a", highlightthickness=0,
        )
        self.video_canvas.pack(fill="both", expand=True)
        self.video_image = self.video_canvas.create_image(0, 0)
        self.video_canvas.bind("<Configure>", self.render_video_frame)

        controls = ttk.Frame(video_panel, padding=(0, 8, 0, 0))
        controls.pack(fill="x")
        self.play_button = ttk.Button(
            controls, text="Пуск", command=self.play_video,
        )
        self.pause_button = ttk.Button(
            controls, text="Пауза", command=self.pause_video,
        )
        self.stop_button = ttk.Button(
            controls, text="Стоп", command=self.stop_video,
        )
        for button in (self.play_button, self.pause_button, self.stop_button):
            button.pack(side="left", padx=(0, 6))
        ttk.Label(video_panel, textvariable=self.video_status).pack(
            anchor="w", pady=(4, 0),
        )
        self.update_video_buttons()
        panels.add(video_panel, weight=3)

        detections_panel = ttk.Labelframe(
            panels, text="Детекции", padding=6,
        )
        columns = ("class", "confidence", "point", "boundary", "geometry")
        table = ttk.Treeview(
            detections_panel, columns=columns, show="headings",
        )
        for key, title, width in (
            ("class", "Кольцо", 65),
            ("confidence", "Уверенность", 85),
            ("point", "Центр C (x, y)", 105),
            ("boundary", "Граница", 65),
            ("geometry", "Геометрия", 180),
        ):
            table.heading(key, text=title)
            table.column(key, width=width, anchor="center")
        table.pack(fill="both", expand=True)
        self.detection_table = table
        table.bind("<<TreeviewSelect>>", self.show_detection_details)
        self.detection_details = tk.StringVar(root, "Выберите кольцо для просмотра точек и расчёта.")
        ttk.Label(detections_panel, textvariable=self.detection_details,
                  justify="left", wraplength=485).pack(fill="x", pady=(8, 0))
        panels.add(detections_panel, weight=2)

        ttk.Label(layout, textvariable=self.status).grid(
            row=5, column=0, columnspan=3, sticky="w",
        )

    @staticmethod
    def add_file_row(parent, row, title, value, command):
        """Добавляет поле пути и кнопку выбора файла."""
        ttk.Label(parent, text=title).grid(
            row=row, column=0, sticky="w", padx=(0, 8), pady=3,
        )
        ttk.Entry(parent, textvariable=value, state="readonly").grid(
            row=row, column=1, sticky="ew",
        )
        ttk.Button(parent, text="Выбрать…", command=command).grid(
            row=row, column=2, padx=(8, 0),
        )

    def choose_video(self):
        """Выбирает ролик и сбрасывает позицию воспроизведения."""
        path = filedialog.askopenfilename(
            parent=self.root, title="Выберите видео",
            initialdir=DATA_DIR,
            filetypes=(("Видео", "*.mp4 *.avi *.mov *.mkv"),),
        )
        if path:
            self.video_file.set(path)
            self.stop_video()

    def play_video(self):
        """Открывает выбранный ролик или продолжает его после паузы."""
        if self.video_job is not None or not self.video_file.get():
            return
        if self.capture is None:
            capture = cv2.VideoCapture(self.video_file.get())
            if not capture.isOpened():
                capture.release()
                self.video_status.set("Не удалось открыть видео.")
                return
            self.capture = capture
            fps = capture.get(cv2.CAP_PROP_FPS)
            if math.isfinite(fps) and fps > 0:
                self.frame_period = 1 / fps
            else:
                self.frame_period = 1 / 30
        self.video_status.set("Воспроизведение")
        self.frame_deadline = perf_counter()
        self.read_video_frame()
        self.update_video_buttons()

    def read_video_frame(self):
        """Читает кадр и планирует следующий по частоте исходного видео."""
        self.video_job = None
        capture = self.capture
        if capture is None:
            return
        started = perf_counter()
        ok, frame = capture.read()
        if not ok:
            capture.release()
            self.capture = None
            message = "Видео завершено." if self.frame is not None else (
                "Не удалось прочитать кадр."
            )
            self.video_status.set(message)
            self.update_video_buttons()
            return
        self.raw_frame = frame.copy()
        self.frame = frame
        try:
            self.annotate_current_frame(frame)
        except (RuntimeError, ValueError, cv2.error) as error:
            self.update_detection_table([])
            self.render_video_frame()
            self.video_status.set("Ошибка детекции. Видео приостановлено.")
            self.update_video_buttons()
            messagebox.showerror("Детекция", str(error), parent=self.root)
            return
        self.render_video_frame()
        # Ведём показ по часам ролика, чтобы не накапливать задержку Tk.
        self.frame_deadline = max(
            self.frame_deadline + self.frame_period, started,
        )
        remaining = self.frame_deadline - perf_counter()
        delay_ms = max(1, round(remaining * 1000))
        self.video_job = self.root.after(delay_ms, self.read_video_frame)

    def annotate_current_frame(self, frame):
        """Наносит прогноз модели и обновляет список для этого кадра."""
        detections = []
        if self.model is not None:
            if self.opening_model:
                from Model.OpeningInference import annotate_opening_frame
                detections = annotate_opening_frame(
                    self.model, frame, threshold=CONFIDENCE_THRESHOLD,
                    predictor=self.pose_predictor, calibration=self.calibration,
                    approach_ratio=self.read_approach_ratio(),
                )
            else:
                from Model.Inference import annotate_pose_frame
                detections = annotate_pose_frame(
                    self.model, frame, threshold=CONFIDENCE_THRESHOLD,
                    predictor=self.pose_predictor,
                )
        self.update_detection_table(detections)

    def read_approach_ratio(self):
        """Проверяет пользовательское удаление A от плоскости окна."""
        try:
            value = float(self.approach_ratio.get().replace(",", "."))
        except ValueError:
            raise ValueError("Введите положительное удаление A в диаметрах окна.") from None
        if not math.isfinite(value) or not 0 < value <= 100:
            raise ValueError("Удаление A должно находиться в диапазоне от 0 до 100 диаметров, не включая 0.")
        return value

    def refresh_annotation(self, _event=None):
        """Пересчитывает показанный кадр без повторного наложения разметки."""
        try:
            self.read_approach_ratio()
            if self.raw_frame is not None:
                self.frame = self.raw_frame.copy()
                self.annotate_current_frame(self.frame)
                self.render_video_frame()
        except (RuntimeError, ValueError, cv2.error) as error:
            messagebox.showerror("Геометрия окна", str(error), parent=self.root)

    def choose_calibration(self):
        """Загружает измеренную K; без неё расчёт ограничен 2D-окном."""
        path = filedialog.askopenfilename(parent=self.root,
            title="Выберите калибровку камеры", initialdir=DATA_DIR,
            filetypes=(("Калибровка JSON", "*.json"),))
        if not path:
            return
        try:
            from Model.OpeningInference import CameraCalibration
            calibration = CameraCalibration.load(path)
        except (OSError, KeyError, TypeError, ValueError) as error:
            messagebox.showerror("Калибровка камеры", str(error), parent=self.root)
            return
        self.calibration = calibration
        self.calibration_file.set(path)
        self.refresh_annotation()

    def update_detection_table(self, detections):
        """Синхронизирует таблицу с точками и геометрией текущего кадра."""
        self.current_detections = detections
        table = self.detection_table
        rows = table.get_children()
        for index, detection in enumerate(detections):
            confidence = (
                f"{detection.score:.1%}" if detection.score is not None else ""
            )
            point = detection.center if self.opening_model else detection.point
            position = f"{point[0]:.1f}, {point[1]:.1f}" if point is not None else "—"
            boundary = f"{int(detection.usable[:6].sum())}/6" if self.opening_model else "—"
            geometry = detection.geometry_status if self.opening_model else "Прежняя модель A"
            values = (detection.class_name, confidence, position, boundary, geometry)
            # Обновляем существующие строки без пересоздания всей таблицы.
            if index < len(rows):
                table.item(rows[index], values=values)
            else:
                table.insert("", "end", values=values)
        if len(rows) > len(detections):
            table.delete(*rows[len(detections):])
        self.show_detection_details()

    def show_detection_details(self, _event=None):
        """Показывает координаты точек, нормаль и A выбранного кольца."""
        selected = self.detection_table.selection()
        if not selected:
            self.detection_details.set("Выберите кольцо для просмотра точек и расчёта.")
            return
        index = self.detection_table.index(selected[0])
        if index >= len(self.current_detections):
            return
        detection = self.current_detections[index]
        if not self.opening_model:
            self.detection_details.set("Прежняя модель предсказывает одну точку A.")
            return
        lines = []
        for k, (point, usable) in enumerate(zip(detection.points, detection.usable)):
            label = "C" if k == 6 else str(k + 1)
            lines.append(f"{label}: ({point[0]:.1f}, {point[1]:.1f})" if usable else f"{label}: нет пригодного прогноза")
        lines += [detection.geometry_status]
        for i, candidate in enumerate(detection.candidates, 1):
            normal = ", ".join(f"{v:.3f}" for v in candidate.normal)
            center = ", ".join(f"{v:.3f}" for v in candidate.center_3d)
            entry = ", ".join(f"{v:.3f}" for v in candidate.entry_3d)
            tilt = math.degrees(math.acos(min(1.0, abs(float(candidate.normal[2])))))
            lines += [f"Решение {i}: наклон к оси камеры {tilt:.1f}°",
                      f"Нормаль: ({normal})", f"G: ({center}) {candidate.units}",
                      f"A: ({entry}) {candidate.units}"]
        self.detection_details.set("\n".join(lines))

    def render_video_frame(self, _event=None):
        """Вписывает кадр OpenCV в панель и показывает его средствами Tk."""
        if self.frame is None:
            return
        width = self.video_canvas.winfo_width()
        height = self.video_canvas.winfo_height()
        frame_height, frame_width = self.frame.shape[:2]
        scale = min(width / frame_width, height / frame_height)
        size = (
            max(1, round(frame_width * scale)),
            max(1, round(frame_height * scale)),
        )
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(self.frame, size, interpolation=interpolation)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        # У каждого размера панели свой буфер Tk. Обновляем его на месте.
        photo = self.photo
        if photo is None or (photo.width(), photo.height()) != size:
            self.photo = ImageTk.PhotoImage(image, master=self.root)
            self.video_canvas.itemconfigure(self.video_image, image=self.photo)
        else:
            photo.paste(image)
        if _event is not None or self.photo is not photo:
            self.video_canvas.coords(self.video_image, width / 2, height / 2)

    def pause_video(self):
        """Оставляет текущий кадр и позицию чтения до нажатия «Пуск»."""
        if self.video_job is not None:
            self.root.after_cancel(self.video_job)
            self.video_job = None
            self.video_status.set("Пауза")
            self.update_video_buttons()

    def stop_video(self):
        """Останавливает чтение и возвращает воспроизведение к началу."""
        self.pause_video()
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self.frame = None
        self.raw_frame = None
        self.video_canvas.itemconfigure(self.video_image, image="")
        self.photo = None
        self.update_detection_table([])
        self.video_status.set(
            "Видео готово к воспроизведению."
            if self.video_file.get() else "Выберите видео."
        )
        self.update_video_buttons()

    def update_video_buttons(self):
        """Включает только доступные команды воспроизведения."""
        playing = self.video_job is not None
        self.play_button.state(
            ["!disabled"] if self.video_file.get() and not playing
            else ["disabled"],
        )
        self.pause_button.state(["!disabled"] if playing else ["disabled"])
        self.stop_button.state(
            ["!disabled"] if self.frame is not None else ["disabled"],
        )

    def close(self):
        """Освобождает файл и завершает работу окна."""
        self.stop_video()
        self.root.destroy()

    def choose_model(self):
        """Загружает выбранные веса Pose."""
        path = filedialog.askopenfilename(
            parent=self.root, title="Выберите веса YOLO26n Pose",
            initialdir=DEFAULT_MODEL.parent,
            filetypes=(("Веса PyTorch", "*.pt"),),
        )
        if path:
            self.load_model(Path(path))

    def load_model(self, path):
        """Восстанавливает сеть на CUDA или CPU через код проекта."""
        self.status.set(f"Загрузка модели {path.name}…")
        self.root.update_idletasks()
        try:
            import torch

            from Model.cvat_dataset import load_class_names
            from Model.Inference import make_pose_frame_predictor
            from Model.Train import load_pose_model

            class_names = load_class_names(PROJECT_DIR / "dataset")
            device = torch.device(
                "cuda:0" if torch.cuda.is_available() else "cpu",
            )
            state = torch.load(path, map_location="cpu", weights_only=True)
            weights = state.get("weights", state.get("model", state))
            opening_model = weights.get("pose_heads.0.4.weight", torch.empty(0)).shape[0] == 21
            if opening_model:
                from Model.OpeningPose import load_opening_model
                model = load_opening_model(path, device, class_names=class_names, fuse=True)
            else:
                model = load_pose_model(path, device, class_names=class_names, fuse=True)
            pose_predictor = make_pose_frame_predictor(model, opening=opening_model)
        except Exception as error:
            self.status.set(f"Не удалось загрузить {path.name}.")
            messagebox.showerror(
                "Загрузка модели", str(error), parent=self.root,
            )
            return

        self.model = model
        self.opening_model = opening_model
        self.pose_predictor = pose_predictor
        self.model_file.set(str(path))
        self.detection_table.heading("point", text="Центр C (x, y)" if opening_model else "Точка A (x, y)")
        mode = f"{device}, CUDA Graph" if pose_predictor else str(device)
        self.status.set(f"Модель загружена — {path.name} ({mode})")
        self.refresh_annotation()


def main():
    """Открывает окно и загружает веса из каталога проекта."""
    root = tk.Tk()
    app = SimulatorApp(root)
    if DEFAULT_MODEL.is_file():
        root.after_idle(app.load_model, DEFAULT_MODEL)
    root.mainloop()


if __name__ == "__main__":
    main()
