
from __future__ import annotations

import os
import time
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from tkinter import filedialog, messagebox, ttk
from pathlib import Path

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image, ImageTk

from openpatmatch.matcher import Match, PatternMatcher
from openpatmatch.pattern_model import PatternModel
from openpatmatch.trainer import PatternTrainer
from openpatmatch.visualization import draw_matches, draw_training_preview
from openpatmatch.camera import CameraSession, WebcamCaptureDialog
from openpatmatch.realtime import RealtimePatternTracker


APP_NAME = "OpenPatMatch"
SUPPORTED_IMAGES = [("Imagens", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("Todos os arquivos", "*.*")]


def read_image(path: str) -> np.ndarray:
    """Read image robustly, including paths containing non-ASCII characters."""
    pil = Image.open(path).convert("RGB")
    rgb = np.asarray(pil)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


class ImageCanvas(tk.Canvas):
    """Tk canvas with fit-to-window image display and drag-to-select ROI."""
    def __init__(self, master, on_roi=None, **kwargs):
        super().__init__(master, background="#17191f", highlightthickness=0, **kwargs)
        self.on_roi = on_roi
        self.image_bgr = None
        self.photo = None
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.display_size = (0, 0)
        self.roi = None
        self._drag_start = None
        self._roi_rect = None
        self.bind("<Configure>", lambda _e: self.redraw())
        self.bind("<ButtonPress-1>", self._on_down)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_up)

    def set_image(self, image_bgr, allow_roi=False):
        self.image_bgr = None if image_bgr is None else image_bgr.copy()
        self.allow_roi = allow_roi
        self.roi = None
        self.redraw()

    def set_roi(self, roi):
        self.roi = roi
        self.redraw()

    def redraw(self):
        self.delete("all")
        if self.image_bgr is None:
            self.create_text(max(1, self.winfo_width() // 2), max(1, self.winfo_height() // 2),
                             text="Abra uma imagem para começar", fill="#9298a5",
                             font=("Segoe UI", 15))
            return
        h, w = self.image_bgr.shape[:2]
        cw, ch = max(1, self.winfo_width()), max(1, self.winfo_height())
        self.scale = min(cw / w, ch / h)
        dw, dh = max(1, int(w * self.scale)), max(1, int(h * self.scale))
        self.display_size = (dw, dh)
        self.offset_x, self.offset_y = (cw - dw) // 2, (ch - dh) // 2
        rgb = cv2.cvtColor(self.image_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb).resize((dw, dh), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(pil)
        self.create_image(self.offset_x, self.offset_y, image=self.photo, anchor="nw")
        if self.roi:
            x0, y0, x1, y1 = self.roi
            self._roi_rect = self.create_rectangle(
                self.offset_x + x0 * self.scale, self.offset_y + y0 * self.scale,
                self.offset_x + x1 * self.scale, self.offset_y + y1 * self.scale,
                outline="#36d399", width=2, dash=(5, 3))
            self.create_text(self.offset_x + x0 * self.scale + 5,
                             self.offset_y + y0 * self.scale + 8,
                             text="ROI", fill="#36d399", anchor="nw",
                             font=("Segoe UI", 10, "bold"))

    def _canvas_to_image(self, x, y):
        if self.image_bgr is None:
            return None
        h, w = self.image_bgr.shape[:2]
        ix = int(round((x - self.offset_x) / max(self.scale, 1e-9)))
        iy = int(round((y - self.offset_y) / max(self.scale, 1e-9)))
        return max(0, min(w, ix)), max(0, min(h, iy))

    def _on_down(self, event):
        if not getattr(self, "allow_roi", False) or self.image_bgr is None:
            return
        self._drag_start = self._canvas_to_image(event.x, event.y)
        if self._drag_start:
            self.roi = None

    def _on_drag(self, event):
        if self._drag_start is None:
            return
        p = self._canvas_to_image(event.x, event.y)
        if p is None:
            return
        x0, y0 = self._drag_start
        x1, y1 = p
        self.delete("drag_roi")
        self.create_rectangle(self.offset_x + min(x0, x1) * self.scale,
                              self.offset_y + min(y0, y1) * self.scale,
                              self.offset_x + max(x0, x1) * self.scale,
                              self.offset_y + max(y0, y1) * self.scale,
                              outline="#36d399", width=2, tags="drag_roi")

    def _on_up(self, event):
        if self._drag_start is None:
            return
        p = self._canvas_to_image(event.x, event.y)
        start = self._drag_start
        self._drag_start = None
        self.delete("drag_roi")
        if p is None:
            return
        x0, y0 = start
        x1, y1 = p
        roi = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        if roi[2] - roi[0] < 8 or roi[3] - roi[1] < 8:
            return
        self.roi = roi
        self.redraw()
        if self.on_roi:
            self.on_roi(roi)


class OpenPatMatchApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title(f"{APP_NAME} | Geometric Pattern Matching")
        self.geometry("1440x900")
        self.minsize(1120, 720)
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.reference_image = None
        self.search_image = None
        self.model = None
        self.reference_path = ""
        self.search_path = ""
        self.model_path = ""
        self.matches = []
        self.result_image = None
        self.roi = None
        self.search_roi = None
        self._realtime_camera = None
        self._realtime_tracker = None
        self._realtime_executor = None
        self._realtime_future = None
        self._realtime_future_frame = None
        self._realtime_future_roi = None
        self._realtime_running = False

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._set_status("Pronto. Abra uma imagem de referência para treinar um padrão.")

    def _build_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        sidebar = ctk.CTkFrame(self, width=245, corner_radius=0)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)
        ctk.CTkLabel(sidebar, text="OpenPatMatch", font=ctk.CTkFont(size=25, weight="bold")).pack(
            anchor="w", padx=20, pady=(25, 2))
        ctk.CTkLabel(sidebar, text="INDUSTRIAL VISION TOOLKIT", text_color="#8b95a7",
                     font=ctk.CTkFont(size=10, weight="bold")).pack(anchor="w", padx=21, pady=(0, 24))

        ctk.CTkLabel(sidebar, text="WORKFLOW", text_color="#8b95a7",
                     font=ctk.CTkFont(size=11, weight="bold")).pack(anchor="w", padx=20, pady=(0, 8))
        self.nav_train = ctk.CTkButton(sidebar, text="  1. Treinar padrão", anchor="w",
                                       command=lambda: self.tabs.set("Treinamento"))
        self.nav_train.pack(fill="x", padx=14, pady=4)
        self.nav_search = ctk.CTkButton(sidebar, text="  2. Buscar padrão", anchor="w",
                                        command=lambda: self.tabs.set("Inspeção"))
        self.nav_search.pack(fill="x", padx=14, pady=4)

        ctk.CTkFrame(sidebar, height=2, fg_color="#303541").pack(fill="x", padx=18, pady=22)
        ctk.CTkLabel(sidebar, text="SESSÃO", text_color="#8b95a7",
                     font=ctk.CTkFont(size=11, weight="bold")).pack(anchor="w", padx=20, pady=(0, 8))
        self.session_label = ctk.CTkLabel(sidebar, text="Nenhum modelo carregado",
                                          justify="left", wraplength=200, text_color="#c4cad4")
        self.session_label.pack(anchor="w", padx=20)
        ctk.CTkLabel(sidebar, text="Python 3.11+  •  OpenCV  •  CustomTkinter",
                     text_color="#737d8e", font=ctk.CTkFont(size=10),
                     wraplength=205, justify="left").pack(side="bottom", anchor="w", padx=18, pady=20)

        main = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        main.grid(row=0, column=1, sticky="nsew", padx=20, pady=18)
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(main, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        ctk.CTkLabel(header, text="Pattern Matching Studio",
                     font=ctk.CTkFont(size=25, weight="bold")).pack(side="left")
        self.status_label = ctk.CTkLabel(header, text="", text_color="#9ca6b5")
        self.status_label.pack(side="right")

        self.tabs = ctk.CTkTabview(main, corner_radius=12)
        self.tabs.grid(row=1, column=0, sticky="nsew")
        self.tabs.add("Treinamento")
        self.tabs.add("Inspeção")
        self._build_training_tab(self.tabs.tab("Treinamento"))
        self._build_search_tab(self.tabs.tab("Inspeção"))

    def _build_training_tab(self, tab):
        tab.grid_columnconfigure(0, weight=3)
        tab.grid_columnconfigure(1, weight=1)
        tab.grid_rowconfigure(1, weight=1)

        toolbar = ctk.CTkFrame(tab, fg_color="transparent")
        toolbar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(4, 10))
        ctk.CTkButton(toolbar, text="Abrir imagem de referência", command=self.open_reference).pack(side="left")
        ctk.CTkButton(toolbar, text="Usar câmera", fg_color="#424957",
                      command=self.capture_reference).pack(side="left", padx=(8, 0))
        self.ref_name = ctk.CTkEntry(toolbar, placeholder_text="Nome do padrão", width=220)
        self.ref_name.pack(side="left", padx=10)
        ctk.CTkButton(toolbar, text="Limpar ROI", fg_color="#424957",
                      command=self.clear_roi).pack(side="left")

        self.ref_canvas = ImageCanvas(tab, on_roi=self._roi_selected)
        self.ref_canvas.grid(row=1, column=0, sticky="nsew", padx=(0, 12), pady=4)

        panel = ctk.CTkFrame(tab, width=285)
        panel.grid(row=1, column=1, sticky="nsew", padx=(0, 4), pady=4)
        panel.grid_propagate(False)
        ctk.CTkLabel(panel, text="TREINAMENTO", font=ctk.CTkFont(size=16, weight="bold")).pack(
            anchor="w", padx=16, pady=(18, 4))
        ctk.CTkLabel(panel, text="Selecione a região do componente arrastando o mouse sobre a imagem.",
                     wraplength=245, justify="left", text_color="#aeb7c5").pack(anchor="w", padx=16, pady=(0, 14))
        self.roi_info = ctk.CTkLabel(panel, text="ROI: não selecionada", text_color="#36d399")
        self.roi_info.pack(anchor="w", padx=16, pady=5)
        ctk.CTkLabel(panel, text="Pontos geométricos máximos").pack(anchor="w", padx=16, pady=(16, 2))
        self.max_points = ctk.CTkSlider(panel, from_=100, to=2500, number_of_steps=24)
        self.max_points.set(1200)
        self.max_points.pack(fill="x", padx=16)
        self.max_points_value = ctk.CTkLabel(panel, text="1200")
        self.max_points_value.pack(anchor="e", padx=16)
        self.max_points.configure(command=lambda v: self.max_points_value.configure(text=str(int(v))))

        ctk.CTkLabel(panel, text="Sensibilidade de bordas").pack(anchor="w", padx=16, pady=(12, 2))
        self.edge_threshold = ctk.CTkSlider(panel, from_=0.03, to=0.35, number_of_steps=32)
        self.edge_threshold.set(0.12)
        self.edge_threshold.pack(fill="x", padx=16)
        self.edge_value = ctk.CTkLabel(panel, text="0.12")
        self.edge_value.pack(anchor="e", padx=16)
        self.edge_threshold.configure(command=lambda v: self.edge_value.configure(text=f"{v:.2f}"))

        ctk.CTkButton(panel, text="Treinar padrão", height=42, command=self.train_pattern).pack(
            fill="x", padx=16, pady=(24, 8))
        ctk.CTkButton(panel, text="Salvar modelo", fg_color="#167a59", hover_color="#126447",
                      command=self.save_model).pack(fill="x", padx=16, pady=5)
        self.train_info = ctk.CTkLabel(panel, text="Aguardando treinamento", text_color="#aeb7c5",
                                       wraplength=245, justify="left")
        self.train_info.pack(anchor="w", padx=16, pady=14)
        self.training_metrics = ctk.CTkLabel(panel, text="", text_color="#8fd9bd",
                                              wraplength=245, justify="left")
        self.training_metrics.pack(anchor="w", padx=16, pady=(0, 14))

    def _build_search_tab(self, tab):
        tab.grid_columnconfigure(0, weight=3)
        tab.grid_columnconfigure(1, weight=1)
        tab.grid_rowconfigure(1, weight=1)

        toolbar = ctk.CTkFrame(tab, fg_color="transparent")
        toolbar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(4, 10))
        ctk.CTkButton(toolbar, text="Abrir imagem de inspeção", command=self.open_search).pack(side="left")
        ctk.CTkButton(toolbar, text="Usar câmera", fg_color="#424957",
                      command=self.capture_search).pack(side="left", padx=(8, 0))
        ctk.CTkButton(toolbar, text="Limpar ROI de busca", fg_color="#424957",
                      command=self.clear_search_roi).pack(side="left", padx=(8, 0))
        ctk.CTkButton(toolbar, text="Carregar modelo", fg_color="#424957",
                      command=self.load_model).pack(side="left", padx=10)
        ctk.CTkButton(toolbar, text="Exportar resultado", fg_color="#167a59",
                      command=self.export_result).pack(side="left")

        self.search_canvas = ImageCanvas(tab, on_roi=self._search_roi_selected)
        self.search_canvas.grid(row=1, column=0, sticky="nsew", padx=(0, 12), pady=4)

        panel = ctk.CTkScrollableFrame(tab, width=290)
        panel.grid(row=1, column=1, sticky="nsew", padx=(0, 4), pady=4)
        ctk.CTkLabel(panel, text="PARÂMETROS DE BUSCA",
                     font=ctk.CTkFont(size=16, weight="bold")).pack(anchor="w", padx=12, pady=(12, 12))
        self.search_roi_info = ctk.CTkLabel(panel, text="ROI de busca: obrigatória", text_color="#f6c453",
                                             wraplength=250, justify="left")
        self.search_roi_info.pack(anchor="w", padx=12, pady=(0, 8))

        self.angle_min = self._add_entry(panel, "Ângulo inicial (°)", "-180")
        self.angle_max = self._add_entry(panel, "Ângulo final (°)", "180")
        self.angle_step = self._add_entry(panel, "Passo angular (°)", "10")
        self.scale_min = self._add_entry(panel, "Escala mínima", "0.80")
        self.scale_max = self._add_entry(panel, "Escala máxima", "1.20")
        self.scale_step = self._add_entry(panel, "Passo de escala", "0.10")
        self.threshold = self._add_entry(panel, "Score mínimo (0–1)", "0.45")
        self.max_matches_entry = self._add_entry(panel, "Máximo de ocorrências", "10")
        self.use_pyramid = ctk.CTkCheckBox(panel, text="Busca piramidal acelerada")
        self.use_pyramid.select()
        self.use_pyramid.pack(anchor="w", padx=12, pady=(9, 2))
        ctk.CTkLabel(panel, text="Refina candidatos na resolução original.",
                     text_color="#8e98a8", font=ctk.CTkFont(size=10)).pack(anchor="w", padx=12)

        ctk.CTkButton(panel, text="Executar busca", height=42, command=self.run_search).pack(
            fill="x", padx=12, pady=(18, 10))
        live_controls = ctk.CTkFrame(panel, fg_color="transparent")
        live_controls.pack(fill="x", padx=12, pady=(0, 8))
        self.start_live_button = ctk.CTkButton(live_controls, text="Iniciar tempo real",
                                                fg_color="#167a59", command=self.start_realtime)
        self.start_live_button.pack(side="left", fill="x", expand=True)
        self.stop_live_button = ctk.CTkButton(live_controls, text="Parar", width=72,
                                               fg_color="#9b2c2c", hover_color="#7f1d1d",
                                               command=self.stop_realtime, state="disabled")
        self.stop_live_button.pack(side="left", padx=(8, 0))
        self.realtime_info = ctk.CTkLabel(panel, text="Tempo real: inativo", justify="left",
                                           wraplength=250, text_color="#8e98a8")
        self.realtime_info.pack(anchor="w", padx=12, pady=(0, 8))
        self.search_info = ctk.CTkLabel(panel, text="Carregue um modelo e uma imagem.",
                                        justify="left", wraplength=250, text_color="#aeb7c5")
        self.search_info.pack(anchor="w", padx=12, pady=(0, 12))

        self.results_frame = ctk.CTkFrame(panel, fg_color="transparent")
        self.results_frame.pack(fill="x", padx=8, pady=4)
        self._refresh_results_table([])

    def _add_entry(self, parent, label, default):
        ctk.CTkLabel(parent, text=label).pack(anchor="w", padx=12, pady=(5, 0))
        entry = ctk.CTkEntry(parent, height=30)
        entry.insert(0, default)
        entry.pack(fill="x", padx=12, pady=(2, 4))
        return entry

    def _set_status(self, text):
        self.status_label.configure(text=text)

    def _roi_selected(self, roi):
        self.roi = roi
        self.roi_info.configure(text=f"ROI: x={roi[0]}, y={roi[1]}, w={roi[2]-roi[0]}, h={roi[3]-roi[1]}")

    def clear_roi(self):
        self.roi = None
        self.ref_canvas.set_roi(None)
        self.roi_info.configure(text="ROI: não selecionada")

    def _search_roi_selected(self, roi):
        self.search_roi = roi
        self.search_roi_info.configure(
            text=f"ROI de busca: x={roi[0]}, y={roi[1]}, w={roi[2]-roi[0]}, h={roi[3]-roi[1]}",
            text_color="#36d399")
        if self._realtime_tracker is not None:
            self._realtime_tracker.reset()

    def clear_search_roi(self):
        self.search_roi = None
        self.search_canvas.set_roi(None)
        self.search_roi_info.configure(text="ROI de busca: obrigatória", text_color="#f6c453")
        if self._realtime_tracker is not None:
            self._realtime_tracker.reset()

    def _set_search_display(self, image):
        self.search_canvas.set_image(image, allow_roi=True)
        if self.search_roi is not None:
            self.search_canvas.set_roi(self.search_roi)

    def _search_crop(self, image):
        if self.search_roi is None:
            raise ValueError("Selecione com o mouse a ROI de busca antes de executar o modelo.")
        x0, y0, x1, y1 = self.search_roi
        h, w = image.shape[:2]
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h or x1 <= x0 or y1 <= y0:
            raise ValueError("A ROI de busca não é válida para a imagem atual. Selecione-a novamente.")
        return image[y0:y1, x0:x1], (x0, y0)

    @staticmethod
    def _offset_matches(matches, offset):
        x0, y0 = offset
        return [Match(match.x + x0, match.y + y0, match.angle, match.scale, match.score)
                for match in matches]

    def open_reference(self):
        path = filedialog.askopenfilename(title="Selecionar imagem de referência", filetypes=SUPPORTED_IMAGES)
        if not path:
            return
        try:
            self.reference_image = read_image(path)
            self.reference_path = path
            self.ref_canvas.set_image(self.reference_image, allow_roi=True)
            if not self.ref_name.get().strip():
                self.ref_name.insert(0, Path(path).stem)
            self.roi = None
            self.roi_info.configure(text="ROI: não selecionada")
            self.train_info.configure(text=f"Imagem carregada: {Path(path).name}\nArraste sobre o componente para definir a ROI.")
            self._set_status("Imagem de referência carregada.")
        except Exception as exc:
            messagebox.showerror("Erro ao abrir imagem", str(exc))

    def capture_reference(self):
        self._open_camera("Capturar imagem de referência", self._set_reference_camera_frame)

    def _set_reference_camera_frame(self, frame: np.ndarray):
        self.reference_image = frame
        self.reference_path = "Câmera"
        self.ref_canvas.set_image(frame, allow_roi=True)
        self.roi = None
        self.roi_info.configure(text="ROI: não selecionada")
        if not self.ref_name.get().strip():
            self.ref_name.insert(0, "camera_pattern")
        self.train_info.configure(text="Quadro capturado pela câmera.\nArraste sobre o componente para definir a ROI.")
        self._set_status("Imagem de referência capturada pela câmera.")

    def train_pattern(self):
        if self.reference_image is None:
            messagebox.showwarning("Imagem necessária", "Abra uma imagem de referência primeiro.")
            return
        if self.roi is None:
            messagebox.showwarning("ROI necessária", "Arraste o mouse sobre o componente para selecionar a ROI.")
            return
        try:
            trainer = PatternTrainer(max_points=int(self.max_points.get()),
                                     edge_threshold=float(self.edge_threshold.get()))
            name = self.ref_name.get().strip() or "pattern"
            self.model = trainer.train(self.reference_image, self.roi, name)
            preview = draw_training_preview(self.reference_image, self.roi, self.model)
            self.ref_canvas.set_image(preview, allow_roi=True)
            self.ref_canvas.set_roi(self.roi)
            diagnostics = trainer.last_diagnostics
            self.train_info.configure(
                text=f"Treinamento concluído.\nPontos extraídos: {len(self.model.x)}\n"
                     f"Dimensão: {self.model.width} × {self.model.height} px\n"
                     "Preview: cada ponto colorido representa uma orientação de borda.")
            self.training_metrics.configure(
                text=(f"DIAGNÓSTICO DA ROI\n"
                      f"Pixels de borda: {diagnostics.edge_pixels}\n"
                      f"Picos locais: {diagnostics.peak_count}\n"
                      f"Pontos usados: {diagnostics.selected_points}/{int(self.max_points.get())}\n"
                      f"Cobertura espacial: {diagnostics.occupied_cells}/{diagnostics.total_cells} células\n"
                      f"Gradiente normalizado: P50 {diagnostics.magnitude_p50:.2f} | P95 {diagnostics.magnitude_p95:.2f}"))
            self.session_label.configure(text=f"Modelo: {name}\n{len(self.model.x)} pontos")
            self._set_status("Padrão treinado com sucesso.")
        except Exception as exc:
            messagebox.showerror("Falha no treinamento", str(exc))

    def save_model(self):
        if self.model is None:
            messagebox.showwarning("Modelo inexistente", "Treine um padrão antes de salvar.")
            return
        path = filedialog.asksaveasfilename(title="Salvar modelo", defaultextension=".npz",
                                            initialfile=f"{self.model.name}.npz",
                                            filetypes=[("Modelo OpenPatMatch", "*.npz")])
        if not path:
            return
        try:
            self.model.save(path)
            self.model_path = path
            self.train_info.configure(text=f"Modelo salvo:\n{path}")
            self._set_status("Modelo salvo.")
        except Exception as exc:
            messagebox.showerror("Erro ao salvar modelo", str(exc))

    def load_model(self):
        path = filedialog.askopenfilename(title="Carregar modelo", filetypes=[("Modelo OpenPatMatch", "*.npz")])
        if not path:
            return
        try:
            self.model = PatternModel.load(path)
            self.model_path = path
            self.session_label.configure(text=f"Modelo: {self.model.name}\n{len(self.model.x)} pontos")
            self.search_info.configure(text=f"Modelo carregado: {self.model.name}\n{len(self.model.x)} pontos geométricos.")
            self._set_status(f"Modelo '{self.model.name}' carregado.")
        except Exception as exc:
            messagebox.showerror("Erro ao carregar modelo", str(exc))

    def open_search(self):
        path = filedialog.askopenfilename(title="Selecionar imagem de inspeção", filetypes=SUPPORTED_IMAGES)
        if not path:
            return
        try:
            self.search_image = read_image(path)
            self.search_path = path
            self.result_image = None
            self.search_roi = None
            self._set_search_display(self.search_image)
            self.search_roi_info.configure(text="ROI de busca: obrigatória", text_color="#f6c453")
            self.search_info.configure(text=f"Imagem carregada:\n{Path(path).name}\n{self.search_image.shape[1]} × {self.search_image.shape[0]} px")
            self._refresh_results_table([])
            self._set_status("Imagem de inspeção carregada.")
        except Exception as exc:
            messagebox.showerror("Erro ao abrir imagem", str(exc))

    def capture_search(self):
        self._open_camera("Capturar imagem de inspeção", self._set_search_camera_frame)

    def _set_search_camera_frame(self, frame: np.ndarray):
        self.search_image = frame
        self.search_path = "Câmera"
        self.result_image = None
        self.search_roi = None
        self._set_search_display(frame)
        self.search_roi_info.configure(text="ROI de busca: obrigatória", text_color="#f6c453")
        self.search_info.configure(
            text=f"Quadro capturado pela câmera.\n{frame.shape[1]} × {frame.shape[0]} px")
        self._refresh_results_table([])
        self._set_status("Imagem de inspeção capturada pela câmera.")

    def _open_camera(self, title, on_capture):
        try:
            dialog = WebcamCaptureDialog(self, title, on_capture)
            dialog.grab_set()
        except Exception as exc:
            messagebox.showerror("Erro ao abrir câmera", str(exc))

    def run_search(self):
        if self._realtime_running:
            messagebox.showinfo("Tempo real ativo", "Pare o stream antes de executar uma busca única.")
            return
        if self.model is None:
            messagebox.showwarning("Modelo necessário", "Treine ou carregue um modelo antes da busca.")
            return
        if self.search_image is None:
            messagebox.showwarning("Imagem necessária", "Abra uma imagem de inspeção.")
            return
        if self.search_roi is None:
            messagebox.showwarning("ROI de busca necessária", "Selecione com o mouse a área de busca do padrão.")
            return
        try:
            amin, amax = float(self.angle_min.get()), float(self.angle_max.get())
            astep = float(self.angle_step.get())
            smin, smax = float(self.scale_min.get()), float(self.scale_max.get())
            sstep = float(self.scale_step.get())
            threshold = float(self.threshold.get())
            max_matches = int(self.max_matches_entry.get())
            if amin > amax or smin <= 0 or smin > smax or not 0 < threshold <= 1 or max_matches < 1:
                raise ValueError("Verifique os intervalos de ângulo, escala, score e quantidade.")
            self.configure(cursor="watch")
            self.update_idletasks()
            matcher = PatternMatcher()
            search_crop, offset = self._search_crop(self.search_image)
            matches = matcher.find(
                search_crop, self.model,
                angle_range=(amin, amax), angle_step=astep,
                scale_range=(smin, smax), scale_step=sstep,
                score_threshold=threshold, max_matches=max_matches,
                use_pyramid=bool(self.use_pyramid.get()))
            matches = self._offset_matches(matches, offset)
            self.matches = matches
            self.result_image = draw_matches(self.search_image, self.model, matches)
            self._set_search_display(self.result_image)
            elapsed = getattr(matcher, "last_elapsed_ms", 0.0)
            self.search_info.configure(
                text=f"Busca concluída.\nDetecções: {len(matches)}\nTempo: {elapsed:.1f} ms\n"
                     f"Modelo: {self.model.name}")
            self._refresh_results_table(matches)
            self._set_status(f"Busca finalizada: {len(matches)} ocorrência(s).")
        except Exception as exc:
            messagebox.showerror("Erro na busca", str(exc))
        finally:
            self.configure(cursor="")

    def start_realtime(self):
        if self._realtime_running:
            return
        if self.model is None:
            messagebox.showwarning("Modelo necessário", "Treine ou carregue um modelo antes de iniciar o tempo real.")
            return
        if self.search_roi is None:
            messagebox.showwarning("ROI de busca necessária", "Selecione com o mouse a área de busca do padrão.")
            return
        try:
            amin, amax = float(self.angle_min.get()), float(self.angle_max.get())
            astep = float(self.angle_step.get())
            smin, smax = float(self.scale_min.get()), float(self.scale_max.get())
            sstep = float(self.scale_step.get())
            threshold = float(self.threshold.get())
            if amin > amax or smin <= 0 or smin > smax or not 0 < threshold <= 1:
                raise ValueError("Verifique os intervalos de ângulo, escala e score.")
            self._realtime_camera = CameraSession()
            self._realtime_camera.open()
            self._realtime_tracker = RealtimePatternTracker(
                PatternMatcher(), self.model,
                angle_range=(amin, amax), angle_step=astep,
                scale_range=(smin, smax), scale_step=sstep,
                score_threshold=threshold, max_matches=1)
            self._realtime_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="openpatmatch")
            self._realtime_running = True
            self.start_live_button.configure(state="disabled")
            self.stop_live_button.configure(state="normal")
            self.realtime_info.configure(text="Tempo real: iniciando aquisição…", text_color="#8fd9bd")
            self._set_status("Tempo real iniciado. A primeira detecção usa busca ampla.")
            self._realtime_tick()
        except Exception as exc:
            if self._realtime_camera is not None:
                self._realtime_camera.close()
                self._realtime_camera = None
            messagebox.showerror("Erro ao iniciar tempo real", str(exc))

    def _realtime_tick(self):
        if not self._realtime_running:
            return
        try:
            frame = self._realtime_camera.read()
            if self._realtime_future is not None and self._realtime_future.done():
                result = self._realtime_future.result()
                processed_frame = self._realtime_future_frame
                processed_roi = self._realtime_future_roi
                self._realtime_future = None
                self.matches = self._offset_matches(result.matches, processed_roi)
                self.result_image = draw_matches(processed_frame, self.model, self.matches)
                self._set_search_display(self.result_image)
                self._refresh_results_table(self.matches)
                self.realtime_info.configure(
                    text=f"Tempo real: {result.mode}\n{result.elapsed_ms:.1f} ms | "
                         f"{len(result.matches)} detecção(ões)", text_color="#8fd9bd")
            if self._realtime_future is None:
                search_crop, offset = self._search_crop(frame)
                self._realtime_future_frame = frame.copy()
                self._realtime_future_roi = offset
                self._realtime_future = self._realtime_executor.submit(
                    self._realtime_tracker.process, search_crop.copy())
            else:
                self._set_search_display(frame)
        except Exception as exc:
            self.stop_realtime()
            messagebox.showerror("Erro no tempo real", str(exc))
            return
        self.after(15, self._realtime_tick)

    def stop_realtime(self):
        if not self._realtime_running:
            return
        self._realtime_running = False
        if self._realtime_camera is not None:
            self._realtime_camera.close()
            self._realtime_camera = None
        if self._realtime_executor is not None:
            self._realtime_executor.shutdown(wait=False, cancel_futures=True)
            self._realtime_executor = None
        self._realtime_future = None
        self._realtime_future_frame = None
        self._realtime_future_roi = None
        self.start_live_button.configure(state="normal")
        self.stop_live_button.configure(state="disabled")
        self.realtime_info.configure(text="Tempo real: parado", text_color="#8e98a8")
        self._set_status("Tempo real parado.")

    def _on_close(self):
        self.stop_realtime()
        self.destroy()

    def _refresh_results_table(self, matches):
        for child in self.results_frame.winfo_children():
            child.destroy()
        ctk.CTkLabel(self.results_frame, text="RESULTADOS",
                     font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", pady=(4, 6))
        if not matches:
            ctk.CTkLabel(self.results_frame, text="Nenhuma detecção para exibir.",
                         text_color="#8e98a8").pack(anchor="w")
            return
        for i, m in enumerate(matches, 1):
            line = f"#{i}  Score {m.score:.3f}   X {m.x:.1f}   Y {m.y:.1f}"
            sub = f"Ângulo {m.angle:.1f}°   Escala {m.scale:.2f}x"
            card = ctk.CTkFrame(self.results_frame, fg_color="#252b36")
            card.pack(fill="x", pady=3)
            ctk.CTkLabel(card, text=line, font=ctk.CTkFont(size=11, weight="bold")).pack(
                anchor="w", padx=8, pady=(6, 0))
            ctk.CTkLabel(card, text=sub, text_color="#aeb7c5",
                         font=ctk.CTkFont(size=10)).pack(anchor="w", padx=8, pady=(0, 6))

    def export_result(self):
        if self.result_image is None:
            messagebox.showinfo("Sem resultado", "Execute uma busca antes de exportar.")
            return
        path = filedialog.asksaveasfilename(title="Exportar imagem com detecções",
                                            defaultextension=".png",
                                            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if not path:
            return
        try:
            if not cv2.imwrite(path, self.result_image):
                raise OSError("Não foi possível gravar a imagem.")
            self._set_status(f"Resultado exportado: {Path(path).name}")
        except Exception as exc:
            messagebox.showerror("Erro ao exportar", str(exc))


if __name__ == "__main__":
    app = OpenPatMatchApp()
    app.mainloop()
