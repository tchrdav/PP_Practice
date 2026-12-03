"""Воспроизводит видео и показывает детекции YOLO26n Pose."""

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
DEFAULT_MODEL = DATA_DIR / "pose" / "yolo26n_pose_best.pt"
CONFIDENCE_THRESHOLD = 0.25  # Минимальная уверенность детекции.


class SimulatorApp:
    """Показывает кадры и объекты, найденные моделью Pose."""

    def __init__(self, root):
        self.root = root
        self.model = None  # Сеть для обработки кадров видео.
        self.pose_predictor = None  # Быстрый прогон графа CUDA.
        self.video_file = tk.StringVar(root)
        self.model_file = tk.StringVar(root)
        self.status = tk.StringVar(root, "Выберите файл модели Pose.")
        self.video_status = tk.StringVar(root, "Выберите видео.")
        self.capture = None  # Декодер открытого видео OpenCV.
        self.frame = None  # Последний кадр для показа при паузе.
        self.photo = None  # Tkinter хранит только имя изображения.
        self.video_job = None  # Запланированное чтение кадра.
        self.frame_period = 1 / 30  # Запасной интервал между кадрами.
        self.frame_deadline = 0.0  # Время показа следующего кадра.
        if DEFAULT_VIDEO.is_file():
            self.video_file.set(str(DEFAULT_VIDEO))
            self.video_status.set("Видео готово к воспроизведению.")

        root.title("Симулятор детекции колец")
        root.geometry("1000x600")
        root.minsize(740, 420)
        root.protocol("WM_DELETE_WINDOW", self.close)

        layout = ttk.Frame(root, padding=12)
        layout.pack(fill="both", expand=True)
        layout.columnconfigure(1, weight=1)
        layout.rowconfigure(2, weight=1)
        self.add_file_row(layout, 0, "Видео", self.video_file,
                          self.choose_video)
        self.add_file_row(layout, 1, "Модель", self.model_file,
                          self.choose_model)

        panels = ttk.Panedwindow(layout, orient=tk.HORIZONTAL)
        panels.grid(row=2, column=0, columnspan=3, sticky="nsew", pady=10)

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
        columns = ("class", "confidence", "point")
        table = ttk.Treeview(
            detections_panel, columns=columns, show="headings",
        )
        for key, title, width in (
            ("class", "Кольцо", 90),
            ("confidence", "Уверенность", 100),
            ("point", "Точка A (x, y)", 110),
        ):
            table.heading(key, text=title)
            table.column(key, width=width, anchor="center")
        table.pack(fill="both", expand=True)
        self.detection_table = table
        panels.add(detections_panel, weight=2)

        ttk.Label(layout, textvariable=self.status).grid(
            row=3, column=0, columnspan=3, sticky="w",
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
            from Model.Inference import annotate_pose_frame

            detections = annotate_pose_frame(
                self.model, frame, threshold=CONFIDENCE_THRESHOLD,
                predictor=self.pose_predictor,
            )
        self.update_detection_table(detections)

    def update_detection_table(self, detections):
        """Выводит класс, уверенность и координаты точки A в видео."""
        table = self.detection_table
        rows = table.get_children()
        for index, detection in enumerate(detections):
            confidence = (
                f"{detection.score:.1%}" if detection.score is not None else ""
            )
            position = (
                f"{detection.point[0]}, {detection.point[1]}"
                if detection.point is not None else ""
            )
            values = (detection.class_name, confidence, position)
            # Обновляем существующие строки без пересоздания всей таблицы.
            if index < len(rows):
                table.item(rows[index], values=values)
            else:
                table.insert("", "end", values=values)
        if len(rows) > len(detections):
            table.delete(*rows[len(detections):])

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
            model = load_pose_model(
                path, device, class_names=class_names, fuse=True,
            )
            pose_predictor = make_pose_frame_predictor(model)
        except Exception as error:
            self.status.set(f"Не удалось загрузить {path.name}.")
            messagebox.showerror(
                "Загрузка модели", str(error), parent=self.root,
            )
            return

        self.model = model
        self.pose_predictor = pose_predictor
        self.model_file.set(str(path))
        mode = f"{device}, CUDA Graph" if pose_predictor else str(device)
        self.status.set(f"Модель загружена — {path.name} ({mode})")


def main():
    """Открывает окно и загружает веса из каталога проекта."""
    root = tk.Tk()
    app = SimulatorApp(root)
    if DEFAULT_MODEL.is_file():
        root.after_idle(app.load_model, DEFAULT_MODEL)
    root.mainloop()


if __name__ == "__main__":
    main()
