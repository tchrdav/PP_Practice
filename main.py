"""Окно симулятора видеопотока с загрузкой весов YOLO26n Pose."""

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk


PROJECT_DIR = Path(__file__).resolve().parent  # Каталог исходников.
DATA_DIR = PROJECT_DIR / "data"  # Исходное видео и веса.
DEFAULT_VIDEO = DATA_DIR / "Fly_by_01.mp4"  # Ролик по умолчанию.
DEFAULT_MODEL = DATA_DIR / "pose" / "yolo26n_pose_best.pt"


class SimulatorApp:
    """Хранит выбранные файлы и подготовленную модель Pose."""

    def __init__(self, root):
        self.root = root
        self.model = None  # Загруженная сеть для будущего инференса.
        self.video_file = tk.StringVar(root)
        self.model_file = tk.StringVar(root)
        self.status = tk.StringVar(root, "Выберите файл модели Pose.")
        if DEFAULT_VIDEO.is_file():
            self.video_file.set(str(DEFAULT_VIDEO))

        root.title("Симулятор детекции колец")
        root.geometry("1000x600")
        root.minsize(740, 420)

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
        # Пустая область, в которой будут отображаться кадры.
        tk.Frame(video_panel, background="#20242a").pack(
            fill="both", expand=True,
        )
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
        """Запоминает путь к выбранному ролику."""
        path = filedialog.askopenfilename(
            parent=self.root, title="Выберите видео",
            initialdir=DATA_DIR,
            filetypes=(("Видео", "*.mp4 *.avi *.mov *.mkv"),),
        )
        if path:
            self.video_file.set(path)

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
            from Model.Train import load_pose_model

            class_names = load_class_names(PROJECT_DIR / "dataset")
            device = torch.device(
                "cuda:0" if torch.cuda.is_available() else "cpu",
            )
            model = load_pose_model(path, device, class_names=class_names)
        except Exception as error:
            self.status.set(f"Не удалось загрузить {path.name}.")
            messagebox.showerror(
                "Загрузка модели", str(error), parent=self.root,
            )
            return

        self.model = model
        self.model_file.set(str(path))
        self.status.set(f"Модель загружена — {path.name} ({device})")


def main():
    """Открывает окно и загружает веса из каталога проекта."""
    root = tk.Tk()
    app = SimulatorApp(root)
    if DEFAULT_MODEL.is_file():
        root.after_idle(app.load_model, DEFAULT_MODEL)
    root.mainloop()


if __name__ == "__main__":
    main()
