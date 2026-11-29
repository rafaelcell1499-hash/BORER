"""Restaurador de Fotos Antiguas - interfaz gráfica (Windows 11)."""
import os
import queue
import threading
import webbrowser
from pathlib import Path

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk
from tkinter import filedialog, messagebox

from restorer import ai, config, local, pipeline

APP_NAME = "Restaurador de Fotos Antiguas"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
GEMINI_MODELS = ["gemini-2.5-flash-image", "gemini-3-pro-image-preview"]
OPENAI_MODELS = ["gpt-image-1", "gpt-image-1-mini"]


def load_pil(path: str) -> Image.Image:
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def pil_to_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.cfg = config.load()
        ctk.set_appearance_mode(self.cfg["appearance"])
        ctk.set_default_color_theme("blue")
        self.title(APP_NAME)
        self.geometry("1280x800")
        self.minsize(1000, 650)

        self.orig = None          # PIL
        self.result = None        # PIL
        self.path = None
        self.split = 0.5
        self._cache = None
        self.q = queue.Queue()
        self.busy = False

        self.tabs = ctk.CTkTabview(self)
        self.tabs.pack(fill="both", expand=True, padx=10, pady=10)
        self.tab_main = self.tabs.add("Restaurar")
        self.tab_cfg = self.tabs.add("Configuración")
        self._build_main()
        self._build_settings()
        self.after(100, self._poll)

    # =================================================== pestaña Restaurar
    def _build_main(self):
        t = self.tab_main
        t.grid_columnconfigure(1, weight=1)
        t.grid_rowconfigure(0, weight=1)

        side = ctk.CTkScrollableFrame(t, width=300)
        side.grid(row=0, column=0, sticky="ns", padx=(0, 10))

        ctk.CTkButton(side, text="📂  Abrir foto…", height=40, command=self.open_file).pack(fill="x", pady=(0, 6))
        ctk.CTkButton(side, text="🗂  Procesar carpeta…", height=34, fg_color="gray40",
                      command=self.batch).pack(fill="x", pady=(0, 14))

        ctk.CTkLabel(side, text="Restauración local", font=ctk.CTkFont(weight="bold")).pack(anchor="w")
        self.v_scr = ctk.BooleanVar(value=self.cfg["scratches"])
        ctk.CTkCheckBox(side, text="Quitar rayones y polvo", variable=self.v_scr).pack(anchor="w", pady=4)
        self.v_scr_s = self._slider(side, "Sensibilidad rayones", self.cfg["scratch_sens"])
        self.v_den = self._slider(side, "Reducir ruido / grano", self.cfg["denoise"])
        self.v_con = ctk.BooleanVar(value=self.cfg["contrast"])
        ctk.CTkCheckBox(side, text="Recuperar contraste", variable=self.v_con).pack(anchor="w", pady=4)
        self.v_col = ctk.BooleanVar(value=self.cfg["color"])
        ctk.CTkCheckBox(side, text="Recuperar color desvanecido", variable=self.v_col).pack(anchor="w", pady=4)
        self.v_shp = self._slider(side, "Nitidez / definición", self.cfg["sharpen"])
        self.v_up = ctk.BooleanVar(value=self.cfg["upscale"])
        ctk.CTkCheckBox(side, text="Ampliar x2", variable=self.v_up).pack(anchor="w", pady=4)

        ctk.CTkLabel(side, text="Mejora con IA (opcional)", font=ctk.CTkFont(weight="bold")).pack(anchor="w", pady=(14, 0))
        self.v_ai = ctk.BooleanVar(value=self.cfg["use_ai"])
        ctk.CTkCheckBox(side, text="Usar IA (Gemini / OpenAI)", variable=self.v_ai).pack(anchor="w", pady=4)
        self.v_ai_s = self._slider(side, "Intensidad IA", self.cfg["ai_strength"])
        ctk.CTkLabel(side, text="Menos intensidad = más fiel al original.\nConfigura la API key en «Configuración».",
                     justify="left", text_color="gray60", font=ctk.CTkFont(size=11)).pack(anchor="w")

        self.btn_go = ctk.CTkButton(side, text="✨  RESTAURAR", height=46, font=ctk.CTkFont(size=15, weight="bold"),
                                    command=self.restore)
        self.btn_go.pack(fill="x", pady=(18, 6))
        self.btn_save = ctk.CTkButton(side, text="💾  Guardar resultado…", height=36, state="disabled",
                                      command=self.save)
        self.btn_save.pack(fill="x")

        right = ctk.CTkFrame(t)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_rowconfigure(0, weight=1)
        right.grid_columnconfigure(0, weight=1)
        self.canvas = ctk.CTkCanvas(right, highlightthickness=0, bg="#1e1e1e")
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        self.canvas.bind("<Configure>", lambda e: self._render())
        self.canvas.bind("<Button-1>", self._drag)
        self.canvas.bind("<B1-Motion>", self._drag)

        bar = ctk.CTkFrame(right, fg_color="transparent")
        bar.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 8))
        bar.grid_columnconfigure(0, weight=1)
        self.progress = ctk.CTkProgressBar(bar)
        self.progress.set(0)
        self.progress.grid(row=0, column=0, sticky="ew")
        self.status = ctk.CTkLabel(bar, text="Abre una foto para empezar.", anchor="w")
        self.status.grid(row=1, column=0, sticky="ew", pady=(4, 0))

    def _slider(self, parent, text, value):
        var = ctk.IntVar(value=value)
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", pady=2)
        lab = ctk.CTkLabel(row, text=f"{text}: {value}", anchor="w")
        lab.pack(anchor="w")

        def upd(v):
            lab.configure(text=f"{text}: {int(float(v))}")
        ctk.CTkSlider(row, from_=0, to=100, number_of_steps=100, variable=var, command=upd).pack(fill="x")
        return var

    # =================================================== pestaña Configuración
    def _build_settings(self):
        t = self.tab_cfg
        box = ctk.CTkScrollableFrame(t)
        box.pack(fill="both", expand=True)
        bold = ctk.CTkFont(size=15, weight="bold")

        ctk.CTkLabel(box, text="Proveedor de IA", font=bold).pack(anchor="w", pady=(4, 4))
        self.v_prov = ctk.StringVar(value=self.cfg["provider"])
        ctk.CTkSegmentedButton(box, values=["gemini", "openai"], variable=self.v_prov).pack(anchor="w")

        ctk.CTkLabel(box, text="Google Gemini", font=bold).pack(anchor="w", pady=(20, 2))
        ctk.CTkLabel(box, text="API key (se guarda en el Administrador de credenciales de Windows)",
                     text_color="gray60").pack(anchor="w")
        self.e_gem = ctk.CTkEntry(box, width=460, show="•")
        self.e_gem.insert(0, config.get_key("gemini"))
        self.e_gem.pack(anchor="w", pady=2)
        ctk.CTkLabel(box, text="Modelo (editable)").pack(anchor="w", pady=(6, 0))
        self.c_gem = ctk.CTkComboBox(box, values=GEMINI_MODELS, width=300)
        self.c_gem.set(self.cfg["gemini_model"])
        self.c_gem.pack(anchor="w")
        row = ctk.CTkFrame(box, fg_color="transparent")
        row.pack(anchor="w", pady=4)
        ctk.CTkButton(row, text="Probar conexión", width=140,
                      command=lambda: self.test("gemini")).pack(side="left", padx=(0, 8))
        ctk.CTkButton(row, text="Obtener API key", width=140, fg_color="gray40",
                      command=lambda: webbrowser.open("https://aistudio.google.com/apikey")).pack(side="left")

        ctk.CTkLabel(box, text="OpenAI (ChatGPT)", font=bold).pack(anchor="w", pady=(24, 2))
        ctk.CTkLabel(box, text="API key", text_color="gray60").pack(anchor="w")
        self.e_oai = ctk.CTkEntry(box, width=460, show="•")
        self.e_oai.insert(0, config.get_key("openai"))
        self.e_oai.pack(anchor="w", pady=2)
        ctk.CTkLabel(box, text="Modelo (editable)").pack(anchor="w", pady=(6, 0))
        self.c_oai = ctk.CTkComboBox(box, values=OPENAI_MODELS, width=300)
        self.c_oai.set(self.cfg["openai_model"])
        self.c_oai.pack(anchor="w")
        row = ctk.CTkFrame(box, fg_color="transparent")
        row.pack(anchor="w", pady=4)
        ctk.CTkButton(row, text="Probar conexión", width=140,
                      command=lambda: self.test("openai")).pack(side="left", padx=(0, 8))
        ctk.CTkButton(row, text="Obtener API key", width=140, fg_color="gray40",
                      command=lambda: webbrowser.open("https://platform.openai.com/api-keys")).pack(side="left")

        self.v_show = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(box, text="Mostrar las claves", variable=self.v_show,
                        command=self._toggle_show).pack(anchor="w", pady=(14, 0))

        ctk.CTkLabel(box, text="Apariencia", font=bold).pack(anchor="w", pady=(24, 4))
        self.v_app = ctk.StringVar(value=self.cfg["appearance"])
        ctk.CTkSegmentedButton(box, values=["System", "Light", "Dark"], variable=self.v_app,
                               command=lambda v: ctk.set_appearance_mode(v)).pack(anchor="w")

        ctk.CTkButton(box, text="💾  Guardar configuración", height=40,
                      command=self.save_settings).pack(anchor="w", pady=(24, 6))
        ctk.CTkLabel(
            box, justify="left", text_color="gray60",
            text=("Nota: las suscripciones de ChatGPT Plus o Gemini Advanced NO incluyen acceso por API;\n"
                  "hace falta una API key. Al usar la IA, la foto se envía al proveedor elegido.\n"
                  "Sin IA, todo se procesa localmente en tu PC."),
        ).pack(anchor="w")

    def _toggle_show(self):
        ch = "" if self.v_show.get() else "•"
        self.e_gem.configure(show=ch)
        self.e_oai.configure(show=ch)

    def save_settings(self, quiet=False):
        config.set_key("gemini", self.e_gem.get())
        config.set_key("openai", self.e_oai.get())
        self.cfg.update({
            "provider": self.v_prov.get(),
            "gemini_model": self.c_gem.get().strip(),
            "openai_model": self.c_oai.get().strip(),
            "appearance": self.v_app.get(),
            "use_ai": self.v_ai.get(),
            "ai_strength": self.v_ai_s.get(),
            "scratches": self.v_scr.get(), "scratch_sens": self.v_scr_s.get(),
            "denoise": self.v_den.get(), "contrast": self.v_con.get(), "color": self.v_col.get(),
            "sharpen": self.v_shp.get(), "upscale": self.v_up.get(),
        })
        config.save(self.cfg)
        if not quiet:
            messagebox.showinfo(APP_NAME, "Configuración guardada.")

    def test(self, provider):
        key = (self.e_gem if provider == "gemini" else self.e_oai).get().strip()
        self.status.configure(text="Probando conexión…")

        def work():
            try:
                self.q.put(("info", ai.test_connection(provider, key)))
            except Exception as e:
                self.q.put(("error", str(e)))
        threading.Thread(target=work, daemon=True).start()

    # =================================================== archivos
    def open_file(self):
        p = filedialog.askopenfilename(title="Selecciona una foto",
                                       filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp")])
        if not p:
            return
        try:
            self.orig = load_pil(p)
        except Exception as e:
            messagebox.showerror(APP_NAME, f"No se pudo abrir la imagen:\n{e}")
            return
        self.path, self.result, self._cache = p, None, None
        self.btn_save.configure(state="disabled")
        self.progress.set(0)
        self.status.configure(text=f"{Path(p).name}  ({self.orig.width}×{self.orig.height})")
        self._render()

    def save(self):
        if self.result is None:
            return
        stem = Path(self.path).stem + "_restaurada"
        p = filedialog.asksaveasfilename(defaultextension=".png", initialfile=stem,
                                         filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if p:
            self._write(self.result, p)
            self.status.configure(text=f"Guardado: {p}")

    @staticmethod
    def _write(img: Image.Image, path: str):
        if path.lower().endswith((".jpg", ".jpeg")):
            img.save(path, "JPEG", quality=95, subsampling=0)
        else:
            img.save(path)

    # =================================================== procesamiento
    def _options(self) -> pipeline.Options:
        prov = self.v_prov.get()
        return pipeline.Options(
            local=local.LocalOptions(
                scratches=self.v_scr.get(), scratch_sens=self.v_scr_s.get(), denoise=self.v_den.get(),
                contrast=self.v_con.get(), color=self.v_col.get(), sharpen=self.v_shp.get(),
                upscale=self.v_up.get()),
            use_ai=self.v_ai.get(), provider=prov,
            model=(self.c_gem if prov == "gemini" else self.c_oai).get().strip(),
            api_key=(self.e_gem if prov == "gemini" else self.e_oai).get().strip(),
            ai_strength=self.v_ai_s.get())

    def _check_ai(self, o) -> bool:
        if o.use_ai and not o.api_key:
            messagebox.showwarning(APP_NAME, "Activaste la IA pero falta la API key.\n"
                                             "Agrégala en la pestaña «Configuración».")
            self.tabs.set("Configuración")
            return False
        return True

    def restore(self):
        if self.busy:
            return
        if self.orig is None:
            messagebox.showinfo(APP_NAME, "Primero abre una foto.")
            return
        o = self._options()
        if not self._check_ai(o):
            return
        self.save_settings(quiet=True)
        self._set_busy(True)
        bgr = pil_to_bgr(self.orig)

        def work():
            try:
                out = pipeline.run(bgr, o, lambda f, t: self.q.put(("progress", (f, t))))
                self.q.put(("done", bgr_to_pil(out)))
            except Exception as e:
                self.q.put(("error", str(e)))
        threading.Thread(target=work, daemon=True).start()

    def batch(self):
        if self.busy:
            return
        folder = filedialog.askdirectory(title="Carpeta con fotos")
        if not folder:
            return
        files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXTS)
        if not files:
            messagebox.showinfo(APP_NAME, "No hay imágenes en esa carpeta.")
            return
        o = self._options()
        if not self._check_ai(o):
            return
        self.save_settings(quiet=True)
        out_dir = Path(folder) / "restauradas"
        out_dir.mkdir(exist_ok=True)
        self._set_busy(True)

        def work():
            errors = 0
            for i, p in enumerate(files):
                try:
                    img = load_pil(str(p))
                    res = bgr_to_pil(pipeline.run(pil_to_bgr(img), o))
                    ext = p.suffix.lower() if p.suffix.lower() in (".jpg", ".jpeg", ".png") else ".png"
                    self._write(res, str(out_dir / (p.stem + "_restaurada" + ext)))
                except Exception as e:
                    errors += 1
                    self.q.put(("progress", ((i + 1) / len(files), f"Error en {p.name}: {e}")))
                    continue
                self.q.put(("progress", ((i + 1) / len(files), f"{i + 1}/{len(files)}  {p.name}")))
            self.q.put(("batch_done", (str(out_dir), len(files), errors)))
        threading.Thread(target=work, daemon=True).start()

    def _set_busy(self, b):
        self.busy = b
        self.btn_go.configure(state="disabled" if b else "normal")

    def _poll(self):
        try:
            while True:
                kind, data = self.q.get_nowait()
                if kind == "progress":
                    self.progress.set(data[0])
                    self.status.configure(text=data[1])
                elif kind == "done":
                    self.result, self._cache = data, None
                    self._set_busy(False)
                    self.btn_save.configure(state="normal")
                    self.progress.set(1)
                    self.status.configure(text="Listo. Arrastra la línea del visor para comparar.")
                    self._render()
                elif kind == "batch_done":
                    self._set_busy(False)
                    out, n, err = data
                    self.status.configure(text=f"Lote terminado: {n - err}/{n} fotos en {out}")
                    messagebox.showinfo(APP_NAME, f"Procesadas {n - err} de {n} fotos.\nGuardadas en:\n{out}")
                elif kind == "error":
                    self._set_busy(False)
                    self.status.configure(text="Error.")
                    messagebox.showerror(APP_NAME, data)
                elif kind == "info":
                    self.status.configure(text="Conexión verificada.")
                    messagebox.showinfo(APP_NAME, data)
        except queue.Empty:
            pass
        self.after(100, self._poll)

    # =================================================== visor comparativo
    def _drag(self, e):
        if self.orig is None or self._cache is None:
            return
        ox, dw = self._cache["ox"], self._cache["dw"]
        self.split = min(1.0, max(0.0, (e.x - ox) / max(dw, 1)))
        self._render()

    def _render(self):
        c = self.canvas
        W, H = c.winfo_width(), c.winfo_height()
        c.delete("all")
        if self.orig is None:
            c.create_text(W // 2, H // 2, text="Abre una foto para comenzar",
                          fill="gray60", font=("Segoe UI", 16))
            return
        sc = min(W / self.orig.width, H / self.orig.height)
        dw, dh = max(1, int(self.orig.width * sc)), max(1, int(self.orig.height * sc))
        key = (dw, dh, id(self.result))
        if not self._cache or self._cache["key"] != key:
            a = self.orig.resize((dw, dh), Image.BILINEAR)
            b = self.result.resize((dw, dh), Image.LANCZOS) if self.result else None
            self._cache = {"key": key, "a": a, "b": b, "dw": dw, "ox": (W - dw) // 2}
        self._cache["ox"] = ox = (W - dw) // 2
        oy = (H - dh) // 2
        a, b = self._cache["a"], self._cache["b"]
        if b is None:
            comp = a
        else:
            x = int(dw * self.split)
            comp = a.copy()
            comp.paste(b.crop((x, 0, dw, dh)), (x, 0))
        self._tk = ImageTk.PhotoImage(comp)
        c.create_image(ox, oy, image=self._tk, anchor="nw")
        if b is not None:
            x = ox + int(dw * self.split)
            c.create_line(x, oy, x, oy + dh, fill="white", width=2)
            c.create_oval(x - 9, oy + dh // 2 - 9, x + 9, oy + dh // 2 + 9, fill="white", outline="#444")
            c.create_text(ox + 8, oy + 8, text="Original", anchor="nw", fill="white", font=("Segoe UI", 11, "bold"))
            c.create_text(ox + dw - 8, oy + 8, text="Restaurada", anchor="ne", fill="white", font=("Segoe UI", 11, "bold"))


if __name__ == "__main__":
    App().mainloop()
