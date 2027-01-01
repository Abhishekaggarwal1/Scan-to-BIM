"""Scan-to-BIM Studio: Interactive graphical desktop application with real-time log streaming, performance monitoring, and Revit deployment."""

import os
import sys
import time
import math
import queue
import logging
import threading
from pathlib import Path
from typing import Optional, List, Dict, Any

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import psutil

from scan_to_bim.pipeline.orchestrator import process_point_cloud
from scan_to_bim.bim.json_export import export_model_to_json
from scan_to_bim.quality.reports import save_quality_report_json
from scan_to_bim.datasets.synthetic.generator import generate_synthetic_building
from scan_to_bim.ui.deploy_addin import deploy_revit_addin


class QueueLogHandler(logging.Handler):
    """Redirects Python logging messages to a thread-safe queue for UI consumption."""
    def __init__(self, log_queue: queue.Queue):
        super().__init__()
        self.log_queue = log_queue

    def emit(self, record):
        msg = self.format(record)
        self.log_queue.put(msg)


class ScanToBimStudioApp:
    """Main desktop application window for Scan-to-BIM Studio."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Scan-to-BIM Studio — Automated E57 Point Cloud to Native Revit")
        self.root.geometry("1100x800")
        self.root.minsize(950, 700)

        # Configure styles
        self.style = ttk.Style()
        self.style.theme_use("clam")

        # Application state
        self.log_queue = queue.Queue()
        self.is_processing = False
        self.current_model = None
        self.current_report = None
        self.start_time = 0.0

        # Build UI layout
        self._build_menu()
        self._build_top_controls()
        self._build_center_notebook()
        self._build_status_bar()

        # Start periodic pollers
        self.root.after(100, self._process_log_queue)
        self.root.after(1000, self._update_system_metrics)

    def _build_menu(self):
        menubar = tk.Menu(self.root)
        
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Open E57 File...", command=self._browse_input_file)
        file_menu.add_command(label="Open Output Directory", command=self._open_output_dir)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)
        menubar.add_cascade(label="File", menu=file_menu)

        revit_menu = tk.Menu(menubar, tearoff=0)
        revit_menu.add_command(label="1-Click Deploy Revit Add-in", command=self._deploy_addin_action)
        menubar.add_cascade(label="Revit", menu=revit_menu)

        help_menu = tk.Menu(menubar, tearoff=0)
        help_menu.add_command(label="About Scan-to-BIM", command=self._show_about)
        menubar.add_cascade(label="Help", menu=help_menu)

        self.root.config(menu=menubar)

    def _build_top_controls(self):
        frame = ttk.LabelFrame(self.root, text=" Scan-to-BIM Ingestion & Pipeline Configuration ", padding=10)
        frame.pack(fill=tk.X, padx=12, pady=6)

        # Row 0: Interior Input file selector
        ttk.Label(frame, text="Interior E57(s):").grid(row=0, column=0, sticky=tk.W, pady=3)
        self.entry_input = ttk.Entry(frame, width=55)
        self.entry_input.grid(row=0, column=1, sticky=tk.W + tk.E, padx=5, pady=3)
        self.btn_browse = ttk.Button(frame, text="Browse Interior...", command=self._browse_input_file)
        self.btn_browse.grid(row=0, column=2, padx=4, pady=3)

        self.var_synthetic = tk.BooleanVar(value=True)
        self.chk_synthetic = ttk.Checkbutton(
            frame, text="Use Synthetic Building Benchmark Scan", variable=self.var_synthetic, command=self._toggle_synthetic
        )
        self.chk_synthetic.grid(row=0, column=3, sticky=tk.W, padx=10, pady=3)

        # Row 1: Optional Exterior E57 (Validation Only)
        ttk.Label(frame, text="Exterior E57 (Validation Only):").grid(row=1, column=0, sticky=tk.W, pady=3)
        self.entry_exterior = ttk.Entry(frame, width=55)
        self.entry_exterior.grid(row=1, column=1, sticky=tk.W + tk.E, padx=5, pady=3)
        self.btn_browse_ext = ttk.Button(frame, text="Browse Exterior...", command=self._browse_exterior_file)
        self.btn_browse_ext.grid(row=1, column=2, padx=4, pady=3)

        # Row 2: Pipeline Parameters
        params_frame = ttk.Frame(frame)
        params_frame.grid(row=2, column=0, columnspan=4, sticky=tk.W + tk.E, pady=4)

        ttk.Label(params_frame, text="Voxel Resolution (m):").pack(side=tk.LEFT, padx=(0, 4))
        self.spin_voxel = ttk.Spinbox(params_frame, from_=0.02, to=0.20, increment=0.01, width=6)
        self.spin_voxel.set("0.05")
        self.spin_voxel.pack(side=tk.LEFT, padx=(0, 15))

        ttk.Label(params_frame, text="Max overlap offset (mm):").pack(side=tk.LEFT, padx=(0, 4))
        self.spin_alignment_offset = ttk.Spinbox(
            params_frame, from_=1.0, to=100.0, increment=1.0, width=6
        )
        self.spin_alignment_offset.set("10")
        self.spin_alignment_offset.pack(side=tk.LEFT, padx=(0, 15))

        self.var_curved = tk.BooleanVar(value=False)
        self.chk_curved = ttk.Checkbutton(params_frame, text="Detect Curved (Circular Arc) Walls", variable=self.var_curved)
        self.chk_curved.config(state=tk.DISABLED, text="Curved Walls (not available in Phase 1)")
        self.chk_curved.pack(side=tk.LEFT, padx=(0, 15))

        self.var_export_ifc = tk.BooleanVar(value=False)
        ttk.Checkbutton(params_frame, text="Export IFC4", variable=self.var_export_ifc).pack(
            side=tk.LEFT, padx=(0, 15)
        )

        ttk.Label(params_frame, text="Output Directory:").pack(side=tk.LEFT, padx=(0, 4))
        self.entry_output_dir = ttk.Entry(params_frame, width=25)
        self.entry_output_dir.insert(0, str(Path("output").resolve()))
        self.entry_output_dir.pack(side=tk.LEFT, padx=(0, 4))

        # Row 3: Action Buttons
        btn_frame = ttk.Frame(frame)
        btn_frame.grid(row=3, column=0, columnspan=4, sticky=tk.W + tk.E, pady=8)

        self.btn_run = tk.Button(
            btn_frame,
            text="►  Start Automated BIM Reconstruction",
            bg="#0066cc",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            padx=16,
            pady=6,
            relief=tk.RAISED,
            command=self._start_reconstruction,
        )
        self.btn_run.pack(side=tk.LEFT, padx=(0, 10))

        self.btn_deploy = tk.Button(
            btn_frame,
            text="Install Revit Add-in (1-Click)",
            bg="#28a745",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=6,
            command=self._deploy_addin_action,
        )
        self.btn_deploy.pack(side=tk.LEFT, padx=(0, 10))

        self.btn_open_out = ttk.Button(btn_frame, text="Open Output Folder", command=self._open_output_dir)
        self.btn_open_out.pack(side=tk.LEFT, padx=(0, 10))

        frame.columnconfigure(1, weight=1)

    def _build_center_notebook(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=12, pady=4)

        # Tab 1: Live Logs & Process Monitor
        self.tab_logs = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(self.tab_logs, text="  Live Execution & Performance Logs  ")
        self._build_logs_tab()

        # Tab 2: Quality Assurance & LOA Report
        self.tab_qa = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(self.tab_qa, text="  Quality & LOA Accuracy Report  ")
        self._build_qa_tab()

        # Tab 3: 2D Floorplan Topology Visualizer
        self.tab_preview = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(self.tab_preview, text="  Reconstructed Floorplan Preview  ")
        self._build_preview_tab()

        # Tab 4: Interactive 3D Model Preview
        self.tab_3d = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(self.tab_3d, text="  3D Model Preview  ")
        self._build_3d_tab()

    def _build_logs_tab(self):
        # Progress bar
        prog_frame = ttk.Frame(self.tab_logs)
        prog_frame.pack(fill=tk.X, pady=(0, 6))

        self.lbl_progress = ttk.Label(prog_frame, text="Ready to process point cloud.", font=("Segoe UI", 9))
        self.lbl_progress.pack(side=tk.LEFT, padx=(0, 8))

        self.progress_bar = ttk.Progressbar(prog_frame, orient=tk.HORIZONTAL, mode="determinate")
        self.progress_bar.pack(side=tk.RIGHT, fill=tk.X, expand=True)

        # Log console
        self.txt_logs = tk.Text(
            self.tab_logs,
            bg="#1e1e1e",
            fg="#d4d4d4",
            insertbackground="white",
            font=("Consolas", 10),
            wrap=tk.WORD,
        )
        self.txt_logs.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scroll = ttk.Scrollbar(self.tab_logs, orient=tk.VERTICAL, command=self.txt_logs.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt_logs.config(yscrollcommand=scroll.set)

        # Color tags
        self.txt_logs.tag_config("INFO", foreground="#4ec9b0")
        self.txt_logs.tag_config("STAGE", foreground="#ce9178", font=("Consolas", 10, "bold"))
        self.txt_logs.tag_config("SUCCESS", foreground="#6a9955", font=("Consolas", 10, "bold"))
        self.txt_logs.tag_config("QUALITY", foreground="#dcdcaa", font=("Consolas", 10, "bold"))
        self.txt_logs.tag_config("ERROR", foreground="#f44747", font=("Consolas", 10, "bold"))

        self._log_message("[INFO] Scan-to-BIM Studio initialized. Ready for ingestion.", "INFO")

    def _build_qa_tab(self):
        top_cards = ttk.Frame(self.tab_qa)
        top_cards.pack(fill=tk.X, pady=6)

        # Grade Card
        card_grade = ttk.LabelFrame(top_cards, text=" Overall Accuracy Grade ", padding=10)
        card_grade.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4)
        self.lbl_grade = ttk.Label(card_grade, text="N/A", font=("Segoe UI", 16, "bold"), foreground="#0066cc")
        self.lbl_grade.pack()

        # Mean RMSE Card
        card_rmse = ttk.LabelFrame(top_cards, text=" Mean Wall RMSE ", padding=10)
        card_rmse.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4)
        self.lbl_rmse = ttk.Label(card_rmse, text="N/A", font=("Segoe UI", 16, "bold"))
        self.lbl_rmse.pack()

        # P95 Deviation Card
        card_p95 = ttk.LabelFrame(top_cards, text=" 95th Percentile Deviation ", padding=10)
        card_p95.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4)
        self.lbl_p95 = ttk.Label(card_p95, text="N/A", font=("Segoe UI", 16, "bold"))
        self.lbl_p95.pack()

        # Element Counts Card
        card_elems = ttk.LabelFrame(top_cards, text=" Reconstructed Elements ", padding=10)
        card_elems.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4)
        self.lbl_elems = ttk.Label(card_elems, text="0 Elements", font=("Segoe UI", 12))
        self.lbl_elems.pack()

        # Detailed Wall Table
        table_frame = ttk.LabelFrame(self.tab_qa, text=" Reconstructed Wall Accuracy & Provenance Details ", padding=6)
        table_frame.pack(fill=tk.BOTH, expand=True, pady=6)

        columns = ("id", "type", "length", "thickness", "measured", "rmse", "samples", "confidence")
        self.tree_walls = ttk.Treeview(table_frame, columns=columns, show="headings", height=10)

        self.tree_walls.heading("id", text="Element ID")
        self.tree_walls.heading("type", text="Type")
        self.tree_walls.heading("length", text="Length (m)")
        self.tree_walls.heading("thickness", text="Thickness (m)")
        self.tree_walls.heading("measured", text="Measurement status")
        self.tree_walls.heading("rmse", text="Surface RMSE (mm)")
        self.tree_walls.heading("samples", text="Point Samples")
        self.tree_walls.heading("confidence", text="Confidence")

        self.tree_walls.column("id", width=90, anchor=tk.CENTER)
        self.tree_walls.column("type", width=80, anchor=tk.CENTER)
        self.tree_walls.column("length", width=90, anchor=tk.E)
        self.tree_walls.column("thickness", width=100, anchor=tk.E)
        self.tree_walls.column("measured", width=130, anchor=tk.CENTER)
        self.tree_walls.column("rmse", width=120, anchor=tk.E)
        self.tree_walls.column("samples", width=100, anchor=tk.E)
        self.tree_walls.column("confidence", width=90, anchor=tk.CENTER)

        tree_scroll = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.tree_walls.yview)
        self.tree_walls.configure(yscroll=tree_scroll.set)
        self.tree_walls.tag_configure("validated", foreground="#2e7d32")
        self.tree_walls.tag_configure("unverified", foreground="#b26a00")
        self.tree_walls.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)

    def _build_preview_tab(self):
        info_bar = ttk.Frame(self.tab_preview)
        info_bar.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(info_bar, text="Interactive 2D Floorplan & Enclosed Room Layout Visualizer", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)

        self.canvas_preview = tk.Canvas(self.tab_preview, bg="#252526", highlightthickness=0)
        self.canvas_preview.pack(fill=tk.BOTH, expand=True)

    def _build_status_bar(self):
        status_frame = ttk.Frame(self.root, relief=tk.SUNKEN, padding=2)
        status_frame.pack(side=tk.BOTTOM, fill=tk.X)

        self.lbl_status = ttk.Label(status_frame, text="Ready", font=("Segoe UI", 8))
        self.lbl_status.pack(side=tk.LEFT, padx=6)

        self.lbl_metrics = ttk.Label(status_frame, text="CPU: 0% | RAM: 0 MB", font=("Segoe UI", 8))
        self.lbl_metrics.pack(side=tk.RIGHT, padx=6)

    # ----------------------------------------------------
    # Event Handlers & Business Logic
    # ----------------------------------------------------

    def _toggle_synthetic(self):
        if self.var_synthetic.get():
            self.entry_input.config(state=tk.DISABLED)
            self.btn_browse.config(state=tk.DISABLED)
        else:
            self.entry_input.config(state=tk.NORMAL)
            self.btn_browse.config(state=tk.NORMAL)

    def _browse_input_file(self):
        paths = filedialog.askopenfilenames(
            title="Select Point Cloud File(s); first E57 is the interior reference",
            filetypes=[("E57 Point Cloud", "*.e57"), ("NumPy Point Cloud", "*.npy"), ("All Files", "*.*")]
        )
        if paths:
            self.var_synthetic.set(False)
            self._toggle_synthetic()
            self.entry_input.delete(0, tk.END)
            self.entry_input.insert(0, ";".join(paths))

    def _browse_exterior_file(self):
        path = filedialog.askopenfilename(
            title="Select Exterior E57 (Validation Only)",
            filetypes=[("E57 Point Cloud", "*.e57"), ("NumPy Point Cloud", "*.npy"), ("All Files", "*.*")],
        )
        if path:
            self.entry_exterior.delete(0, tk.END)
            self.entry_exterior.insert(0, path)

    def _open_output_dir(self):
        out_dir = Path(self.entry_output_dir.get())
        out_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(out_dir)

    def _deploy_addin_action(self):
        results = deploy_revit_addin()
        msg_lines = []
        any_success = False
        for name, success, text in results:
            if success:
                any_success = True
                msg_lines.append(f"✓ {name}: Deployed successfully!")
            else:
                msg_lines.append(f"✗ {name}: {text}")

        full_msg = "\n".join(msg_lines)
        if any_success:
            messagebox.showinfo("Revit Add-in Deployment", f"Deployment finished:\n\n{full_msg}")
            self._log_message(f"[SUCCESS] Revit Add-in deployed: {full_msg}", "SUCCESS")
        else:
            messagebox.showwarning("Revit Add-in Deployment", f"Deployment result:\n\n{full_msg}")
            self._log_message(f"[ERROR] Add-in deployment warning: {full_msg}", "ERROR")

    def _show_about(self):
        messagebox.showinfo(
            "About Scan-to-BIM Studio",
            "Automated Scan-to-BIM Studio v1.0.0\n\n"
            "An independent software application that converts raw ASTM E57 3D laser-scan "
            "point clouds into native Autodesk Revit BIM models with automated USIBD LOA accuracy verification.\n\n"
            "Developed strictly standalone."
        )

    def _log_message(self, message: str, tag: str = "INFO"):
        self.txt_logs.insert(tk.END, f"{time.strftime('%H:%M:%S')}  {message}\n", tag)
        self.txt_logs.see(tk.END)

    def _process_log_queue(self):
        while not self.log_queue.empty():
            msg, tag = self.log_queue.get_nowait()
            self._log_message(msg, tag)
        self.root.after(100, self._process_log_queue)

    def _update_system_metrics(self):
        try:
            cpu = psutil.cpu_percent()
            process = psutil.Process(os.getpid())
            mem_mb = process.memory_info().rss / (1024 * 1024)
            self.lbl_metrics.config(text=f"Process CPU: {cpu:.1f}% | RAM: {mem_mb:.1f} MB")
        except Exception:
            pass
        self.root.after(1000, self._update_system_metrics)

    # ----------------------------------------------------
    # Asynchronous Pipeline Execution
    # ----------------------------------------------------

    def _start_reconstruction(self):
        if self.is_processing:
            return

        out_dir = Path(self.entry_output_dir.get())
        out_dir.mkdir(parents=True, exist_ok=True)

        is_synth = self.var_synthetic.get()
        input_paths = [path.strip() for path in self.entry_input.get().split(";") if path.strip()]

        if not is_synth and (
            not input_paths or any(not Path(path).exists() for path in input_paths)
        ):
            messagebox.showerror("Error", "Please select a valid input point cloud file or enable synthetic benchmark.")
            return

        try:
            voxel_size = float(self.spin_voxel.get())
        except ValueError:
            voxel_size = 0.05
        try:
            max_alignment_offset_mm = float(self.spin_alignment_offset.get())
        except ValueError:
            max_alignment_offset_mm = 10.0

        detect_curved = self.var_curved.get()
        export_ifc = self.var_export_ifc.get()

        self.is_processing = True
        self.btn_run.config(state=tk.DISABLED)
        self.progress_bar.config(value=0)
        self.lbl_progress.config(text="Starting Scan-to-BIM pipeline...")
        self.start_time = time.perf_counter()

        # Run pipeline in a background thread
        thread = threading.Thread(
            target=self._worker_pipeline,
            args=(
                is_synth,
                input_paths,
                out_dir,
                voxel_size,
                max_alignment_offset_mm,
                detect_curved,
                export_ifc,
            ),
            daemon=True,
        )
        thread.start()

    def _set_progress(self, pct: float, stage_text: str):
        pct_clamped = max(0.0, min(100.0, pct))
        eta_str = ""
        if 0.0 < pct_clamped < 100.0 and hasattr(self, "start_time"):
            elapsed = max(0.0, time.perf_counter() - self.start_time)
            eta_sec = int(round(elapsed * (100.0 - pct_clamped) / pct_clamped))
            mins, secs = divmod(eta_sec, 60)
            eta_str = f" | ETA ~{mins}m {secs:02d}s" if mins > 0 else f" | ETA ~{secs}s"
        elif pct_clamped >= 100.0:
            eta_str = " | Done"

        label = f"{int(round(pct_clamped))}%{eta_str} — {stage_text}"
        self.root.after(0, lambda v=pct_clamped: self.progress_bar.config(value=v))
        self.root.after(0, lambda t=label: self.lbl_progress.config(text=t))

    def _worker_pipeline(
        self,
        is_synthetic: bool,
        input_files: List[str],
        output_dir: Path,
        voxel_size: float,
        max_alignment_offset_mm: float,
        detect_curved: bool,
        export_ifc: bool,
    ):
        try:
            # Stage 1: Ingestion
            self.log_queue.put(("[STAGE] Stage 1/6: Point cloud ingestion...", "STAGE"))
            self._set_progress(15, "Ingesting 3D point cloud...")

            if is_synthetic:
                self.log_queue.put(("[INFO] Generating calibrated synthetic building point cloud...", "INFO"))
                points, _ = generate_synthetic_building()
                source_name = "synthetic_building_scan.e57"
                point_source_metadata = {}
                interior_point_cloud = None
                alignment_checks = []
            else:
                paths = [Path(filename) for filename in input_files]
                source_name = "; ".join(path.name for path in paths)
                point_source_metadata = {}
                interior_point_cloud = None
                alignment_checks = []
                if all(path.suffix.lower() == ".e57" for path in paths):
                    from scan_to_bim.e57.alignment import check_file_alignment
                    from scan_to_bim.e57.reader import read_e57_files

                    point_cloud = read_e57_files(paths)
                    alignment_checks = check_file_alignment(
                        point_cloud,
                        max_offset_mm=max_alignment_offset_mm,
                    )
                    points = point_cloud.points
                    interior_point_cloud = point_cloud
                    point_source_metadata = {
                        "source_file_ids": point_cloud.source_file_ids,
                        "scan_ids": point_cloud.scan_ids,
                        "scanner_positions": point_cloud.scanner_positions,
                        "source_files": point_cloud.source_files,
                    }
                    for result in alignment_checks:
                        if result["offsetMm"] is None:
                            self.log_queue.put((
                                f"[QUALITY] Overlap unverified: {Path(result['referenceFile']).name} "
                                f"and {Path(result['candidateFile']).name} have no same-facing overlap.",
                                "QUALITY",
                            ))
                        else:
                            self.log_queue.put((
                                f"[QUALITY] Overlap offset: {Path(result['referenceFile']).name} "
                                f"and {Path(result['candidateFile']).name}: "
                                f"{result['offsetMm']:.3f} mm",
                                "QUALITY",
                            ))
                elif len(paths) > 1:
                    raise ValueError("Multiple inputs are supported only when every input is an E57 file.")
                elif paths[0].suffix.lower() == ".npy":
                    points = np.load(paths[0])
                else:
                    raise ValueError(f"Unsupported point cloud format: {paths[0].suffix}")

            n_pts = len(points)
            self.log_queue.put((f"[INFO] Successfully ingested {n_pts:,} points from {source_name}", "INFO"))

            # Stage 2: Geometric Preprocessing & Downsampling
            self._set_progress(35, "Voxel downsampling & noise cleaning...")
            self.log_queue.put((f"[STAGE] Stage 2/6: Voxel downsampling (res: {voxel_size*100:.1f} cm) & SOR cleaning...", "STAGE"))

            # Execute pipeline
            t_process_start = time.perf_counter()
            self._set_progress(60, "Extracting architectural & structural BIM elements...")
            self.log_queue.put(("[STAGE] Stage 3/6: Architectural element reconstruction (Levels, Walls, Slabs, Rooms)...", "STAGE"))

            model, quality = process_point_cloud(
                points,
                source_name=source_name,
                voxel_size=voxel_size,
                detect_curved_walls=detect_curved,
                interior_point_cloud=interior_point_cloud,
                alignment_checks=alignment_checks,
                **point_source_metadata,
            )

            t_elapsed = time.perf_counter() - self.start_time
            throughput = n_pts / t_elapsed if t_elapsed > 0 else 0

            # Stage 4: Quality Reporting & Export
            self._set_progress(85, "Exporting ScanToBimModel.json & QualityReport.json...")

            out_json = output_dir / "ScanToBimModel.json"
            rep_json = output_dir / "QualityReport.json"

            export_model_to_json(model, out_json)
            save_quality_report_json(quality, rep_json)
            ifc_path = None
            if export_ifc:
                try:
                    from scan_to_bim.bim.ifc_export import export_model_to_ifc
                except ImportError as ex:
                    raise RuntimeError(
                        "IFC export requires the optional 'ifc' dependencies."
                    ) from ex
                ifc_path = export_model_to_ifc(model, output_dir / "ScanToBimModel.ifc")

            self.log_queue.put((f"[SUCCESS] Exported native BIM exchange JSON -> {out_json}", "SUCCESS"))
            self.log_queue.put((f"[SUCCESS] Exported verification report -> {rep_json}", "SUCCESS"))
            if ifc_path is not None:
                self.log_queue.put((f"[SUCCESS] Exported IFC4 model -> {ifc_path}", "SUCCESS"))
            from scan_to_bim.bim.deliverables import export_quantity_schedule_csv, export_floorplan_dxf
            csv_path = export_quantity_schedule_csv(model, output_dir / "Quantities.csv")
            dxf_path = export_floorplan_dxf(model, output_dir / "Floorplan.dxf")
            self.log_queue.put((f"[SUCCESS] Exported quantity schedule -> {csv_path}", "SUCCESS"))
            self.log_queue.put((f"[SUCCESS] Exported 2D DXF floorplan -> {dxf_path}", "SUCCESS"))
            self.log_queue.put((f"[QUALITY] Overall Grade: {quality.overall_quality_grade}", "QUALITY"))
            self.log_queue.put((f"[QUALITY] Mean Wall RMSE: {quality.mean_wall_rmse_mm:.2f} mm | P95: {quality.p95_wall_rmse_mm:.2f} mm", "QUALITY"))

            ext_raw = self.entry_exterior.get().strip()
            if not is_synthetic and ext_raw:
                ext_p = Path(ext_raw)
                if ext_p.exists():
                    self.log_queue.put((f"[INFO] Validating against Exterior E57: {ext_p.name}...", "INFO"))
                    from scan_to_bim.e57.reader import E57Reader
                    ext_pts = E57Reader(ext_p).read_all_scans() if ext_p.suffix.lower() == ".e57" else np.load(ext_p)
                    ext_rep = generate_quality_report(model, ext_pts)
                    save_quality_report_json(ext_rep, output_dir / "ExteriorQualityReport.json")
                    self.log_queue.put((f"[EXTERIOR VALIDATION] Grade: {ext_rep.overall_quality_grade} | Mean Wall RMSE: {ext_rep.mean_wall_rmse_mm:.2f} mm", "QUALITY"))
            for scope, counts in quality.wall_validation_counts.items():
                scope_label = "interior only" if scope == "interior_only" else "merged"
                self.log_queue.put((
                    f"[QUALITY] {scope_label} walls: {counts['validated']} validated, "
                    f"{counts['unverified']} unverified",
                    "QUALITY",
                ))
            self.log_queue.put((f"[PERF] Throughput: {throughput:,.0f} points/second | Total Time: {t_elapsed:.2f}s", "INFO"))

            # Update UI on main thread
            self.current_model = model
            self.current_report = quality
            self.root.after(0, self._on_reconstruction_complete)

        except Exception as ex:
            self.log_queue.put((f"[ERROR] Reconstruction failed: {str(ex)}", "ERROR"))
            self.root.after(0, lambda: messagebox.showerror("Pipeline Error", str(ex)))
            self.root.after(0, self._on_reconstruction_error)

    def _on_reconstruction_complete(self):
        self.is_processing = False
        self.btn_run.config(state=tk.NORMAL)
        self.progress_bar.config(value=100)
        self.lbl_progress.config(text="Reconstruction completed successfully.")
        self.lbl_status.config(text=f"Completed in {time.perf_counter() - self.start_time:.2f}s")

        # Update QA tab
        if self.current_report:
            rep = self.current_report
            self.lbl_grade.config(text=rep.overall_quality_grade)
            self.lbl_rmse.config(text=f"{rep.mean_wall_rmse_mm:.2f} mm")
            self.lbl_p95.config(text=f"{rep.p95_wall_rmse_mm:.2f} mm")

            # Color grade text
            if "A" in rep.overall_quality_grade:
                self.lbl_grade.config(foreground="#28a745")
            elif "B" in rep.overall_quality_grade:
                self.lbl_grade.config(foreground="#17a2b8")
            else:
                self.lbl_grade.config(foreground="#dc3545")

        if self.current_model:
            self._draw_3d_preview()
            m = self.current_model
            total = len(m.walls) + len(m.floors) + len(m.ceilings) + len(m.rooms) + len(m.columns) + len(m.beams)
            self.lbl_elems.config(
                text=f"{len(m.walls)} Walls | {len(m.rooms)} Rooms | {len(m.floors)} Slabs | {len(m.columns)} Columns"
            )

            # Populate Wall table
            for item in self.tree_walls.get_children():
                self.tree_walls.delete(item)

            for w in m.walls:
                prov = w.provenance
                p1 = np.array(w.centerline.start_point)
                p2 = np.array(w.centerline.end_point)
                length = float(np.linalg.norm(p2[:2] - p1[:2]))
                geom_type = getattr(w.centerline, "geometry_type", "Line")

                self.tree_walls.insert(
                    "",
                    tk.END,
                    values=(
                        w.id,
                        geom_type,
                        f"{length:.2f}",
                        f"{w.thickness:.3f}",
                        prov.measurement_status,
                        f"{prov.point_to_surface_deviation_rmse * 1000.0:.1f}",
                        prov.sample_points_count,
                        f"{prov.confidence:.0%}",
                    ),
                    tags=(prov.measurement_status,),
                )

            # Draw 2D floorplan preview
            self._render_floorplan_preview(m)

        messagebox.showinfo(
            "Scan-to-BIM Completed",
            f"Successfully reconstructed native BIM model!\n\n"
            f"• Walls: {len(self.current_model.walls)}\n"
            f"• Rooms: {len(self.current_model.rooms)}\n"
            f"• Slabs: {len(self.current_model.floors)}\n"
            f"• Quality Grade: {self.current_report.overall_quality_grade}\n"
            f"• Mean Wall RMSE: {self.current_report.mean_wall_rmse_mm:.2f} mm\n\n"
            f"Output saved to: {Path(self.entry_output_dir.get()).resolve()}"
        )

    def _on_reconstruction_error(self):
        self.is_processing = False
        self.btn_run.config(state=tk.NORMAL)
        self.progress_bar.config(value=0)
        self.lbl_progress.config(text="Reconstruction aborted due to error.")

    def _render_floorplan_preview(self, model):
        self.canvas_preview.delete("all")
        w_width = self.canvas_preview.winfo_width()
        w_height = self.canvas_preview.winfo_height()
        if w_width < 100:
            w_width = 800
        if w_height < 100:
            w_height = 500

        # Collect 2D bounding box across walls
        all_x, all_y = [], []
        for w in model.walls:
            all_x.extend([w.centerline.start_point[0], w.centerline.end_point[0]])
            all_y.extend([w.centerline.start_point[1], w.centerline.end_point[1]])

        if not all_x or not all_y:
            return

        min_x, max_x = min(all_x), max(all_x)
        min_y, max_y = min(all_y), max(all_y)
        span_x = max(max_x - min_x, 1.0)
        span_y = max(max_y - min_y, 1.0)

        padding = 60
        scale = min((w_width - 2 * padding) / span_x, (w_height - 2 * padding) / span_y)

        def to_canvas(x, y):
            cx = padding + (x - min_x) * scale
            cy = w_height - (padding + (y - min_y) * scale)
            return cx, cy

        # Draw grid
        self.canvas_preview.create_rectangle(padding, padding, w_width - padding, w_height - padding, outline="#333333", width=1)

        # Draw walls
        for w in model.walls:
            x1, y1 = to_canvas(w.centerline.start_point[0], w.centerline.start_point[1])
            x2, y2 = to_canvas(w.centerline.end_point[0], w.centerline.end_point[1])
            color = "#3fb950" if w.provenance.thickness_measured else "#d29922"

            geom = getattr(w.centerline, "geometry_type", "Line")
            if geom == "Arc" and w.centerline.mid_point:
                xm, ym = to_canvas(w.centerline.mid_point[0], w.centerline.mid_point[1])
                self.canvas_preview.create_line(x1, y1, xm, ym, x2, y2, fill=color, width=4, smooth=True)
            else:
                self.canvas_preview.create_line(x1, y1, x2, y2, fill=color, width=4)

            # End points
            self.canvas_preview.create_oval(x1 - 3, y1 - 3, x1 + 3, y1 + 3, fill="#fbc531", outline="")
            self.canvas_preview.create_oval(x2 - 3, y2 - 3, x2 + 3, y2 + 3, fill="#fbc531", outline="")

        self.canvas_preview.create_text(
            padding,
            20,
            anchor=tk.W,
            text="Validated",
            fill="#3fb950",
            font=("Segoe UI", 9, "bold"),
        )
        self.canvas_preview.create_text(
            padding + 90,
            20,
            anchor=tk.W,
            text="Unverified",
            fill="#d29922",
            font=("Segoe UI", 9, "bold"),
        )

        # Draw Rooms
        for rm in model.rooms:
            if len(rm.center) >= 2:
                rx, ry = to_canvas(rm.center[0], rm.center[1])
                self.canvas_preview.create_oval(rx - 5, ry - 5, rx + 5, ry + 5, fill="#4cd137", outline="white")
                self.canvas_preview.create_text(
                    rx, ry - 14, text=f"{rm.name}\n({rm.area_sqm:.1f} m²)", fill="#ffffff", font=("Segoe UI", 8, "bold"), justify=tk.CENTER
                )


def main():
    root = tk.Tk()
    app = ScanToBimStudioApp(root)
    root.mainloop()


# --- 3D View Tab Helpers ---
def _build_3d_tab(self):
    bar = ttk.Frame(self.tab_3d)
    bar.pack(fill=tk.X, pady=(0, 4))
    ttk.Label(
        bar,
        text="Drag to rotate | Scroll to zoom | Green = Validated | Orange = Unverified",
        font=("Segoe UI", 9),
    ).pack(side=tk.LEFT)
    self._3d_az = 35.0
    self._3d_el = 25.0
    self._3d_zoom = 1.0
    self._3d_drag = None
    self.canvas_3d = tk.Canvas(self.tab_3d, bg="#14161a", highlightthickness=0)
    self.canvas_3d.pack(fill=tk.BOTH, expand=True)
    self.canvas_3d.bind("<ButtonPress-1>", lambda e: setattr(self, "_3d_drag", (e.x, e.y)))
    self.canvas_3d.bind("<B1-Motion>", self._on_3d_drag)
    self.canvas_3d.bind("<MouseWheel>", self._on_3d_zoom)
    self.canvas_3d.bind("<Configure>", lambda _e: self._draw_3d_preview())


def _on_3d_drag(self, event):
    if self._3d_drag is None:
        return
    dx = event.x - self._3d_drag[0]
    dy = event.y - self._3d_drag[1]
    self._3d_drag = (event.x, event.y)
    self._3d_az = (self._3d_az + dx * 0.5) % 360.0
    self._3d_el = max(-85.0, min(85.0, self._3d_el + dy * 0.5))
    self._draw_3d_preview()


def _on_3d_zoom(self, event):
    factor = 1.1 if event.delta > 0 else 0.9
    self._3d_zoom = max(0.2, min(10.0, self._3d_zoom * factor))
    self._draw_3d_preview()


def _draw_3d_preview(self):
    import math
    if not hasattr(self, "canvas_3d"):
        return
    c = self.canvas_3d
    c.delete("all")
    if not self.current_model or not self.current_model.walls:
        return
    w_px = max(200, c.winfo_width())
    h_px = max(200, c.winfo_height())

    pts3 = []
    for w in self.current_model.walls:
        s, e = w.centerline.start_point, w.centerline.end_point
        pts3.extend([s, e, [s[0], s[1], s[2] + w.unconnected_height], [e[0], e[1], e[2] + w.unconnected_height]])
    arr = np.array(pts3, dtype=float)
    center = np.mean(arr, axis=0)
    span = max(float(np.max(np.ptp(arr, axis=0))), 1.0)
    scale = (min(w_px, h_px) * 0.65 / span) * self._3d_zoom

    az = math.radians(self._3d_az)
    el = math.radians(self._3d_el)
    ca, sa = math.cos(az), math.sin(az)
    ce, se = math.cos(el), math.sin(el)

    def proj(pt):
        x, y, z = pt[0] - center[0], pt[1] - center[1], pt[2] - center[2]
        xr = x * ca - y * sa
        yr = x * sa + y * ca
        yp = yr * se + z * ce
        return w_px * 0.5 + xr * scale, h_px * 0.5 - yp * scale

    for w in self.current_model.walls:
        s, e = w.centerline.start_point, w.centerline.end_point
        s_top = [s[0], s[1], s[2] + w.unconnected_height]
        e_top = [e[0], e[1], e[2] + w.unconnected_height]
        p0, p1 = proj(s), proj(e)
        p2, p3 = proj(e_top), proj(s_top)
        col = "#3cd278" if w.provenance.thickness_measured else "#ffa032"
        c.create_line(p0[0], p0[1], p1[0], p1[1], fill=col, width=2)
        c.create_line(p3[0], p3[1], p2[0], p2[1], fill=col, width=2)
        c.create_line(p0[0], p0[1], p3[0], p3[1], fill=col, width=1)
        c.create_line(p1[0], p1[1], p2[0], p2[1], fill=col, width=1)


ScanToBimStudioApp._build_3d_tab = _build_3d_tab
ScanToBimStudioApp._on_3d_drag = _on_3d_drag
ScanToBimStudioApp._on_3d_zoom = _on_3d_zoom
ScanToBimStudioApp._draw_3d_preview = _draw_3d_preview


if __name__ == "__main__":
    main()
