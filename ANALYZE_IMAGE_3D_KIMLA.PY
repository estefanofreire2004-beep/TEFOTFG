#!/usr/bin/env python3
"""
ANALYZE_IMAGE_3D_KIMLA.PY - Análisis de imágenes 2D/3D para CNC Kimla
===================================================================
Este script es una versión independiente de analyze_image_3d.py adaptada
para generar G-code compatible con controladores Kimla / estilo Fanuc.

- Análisis de contornos 2D
- Detección básica de piezas torneadas
- Generación de G-code para torno Kimla
- Carga opcional de STL si trimesh está disponible
"""

import cv2
import numpy as np
import json
import os
import sys
import math
import argparse
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

try:
    import trimesh
    TRIMESH_AVAILABLE = True
except ImportError:
    TRIMESH_AVAILABLE = False

DEFAULT_DPI = 300
DEFAULT_MM_PER_INCH = 25.4
DEFAULT_SMALL_LIMIT = 10
DEFAULT_MEDIUM_LIMIT = 20
DEFAULT_TOOL_DIAMETER = 6.0
DEFAULT_CONTOUR_DEPTH = -5.0
DEFAULT_PASS_DEPTH = 1.0
DEFAULT_SAFE_Z = 80.0
DEFAULT_SAFE_X = 100.0
DEFAULT_TOOL_NUMBER = 1
DEFAULT_TOOL_OFFSET = 1
DEFAULT_SPINDLE_SPEED = 1200
DEFAULT_COOLANT_ON = True


def get_mm_per_pixel(dpi):
    return DEFAULT_MM_PER_INCH / dpi


def px2mm(px, mm_per_pixel):
    return px * mm_per_pixel


def compute_safe_x(contour_points_mm, margin=20.0, default=DEFAULT_SAFE_X):
    if not contour_points_mm:
        return default
    max_x = max(x for x, _ in contour_points_mm)
    return max(max_x + margin, default)


class Piece3DDetector:
    """Detecta el tipo de pieza 3D a partir de análisis 2D."""

    def __init__(self, contour, image, mm_per_pixel):
        self.contour = contour
        self.image = image
        self.mm_per_pixel = mm_per_pixel
        self.piece_type = None
        self.properties = {}

    def detect(self):
        area = cv2.contourArea(self.contour)
        perimeter = cv2.arcLength(self.contour, True)
        circularity = 4 * math.pi * area / (perimeter ** 2 + 1e-6)
        epsilon = 0.02 * perimeter
        approx = cv2.approxPolyDP(self.contour, epsilon, True)
        moments = cv2.moments(self.contour)
        if moments['m00'] != 0:
            cx = moments['m10'] / moments['m00']
            cy = moments['m01'] / moments['m00']
        else:
            cx, cy = perimeter / 2, perimeter / 2

        has_step = self._detect_step()
        is_tapered = self._detect_taper()
        is_hollow = self._detect_hollow()

        if is_hollow:
            self.piece_type = "hollow_cylinder"
            self.properties['outer_diameter_mm'] = px2mm(self._get_width(), self.mm_per_pixel)
            self.properties['inner_diameter_mm'] = self.properties['outer_diameter_mm'] * 0.6
            self.properties['length_mm'] = px2mm(self._get_height(), self.mm_per_pixel)

        elif has_step:
            self.piece_type = "stepped_cylinder"
            self.properties['d1_mm'] = px2mm(self._get_width(), self.mm_per_pixel)
            self.properties['d2_mm'] = self.properties['d1_mm'] * 0.7
            self.properties['l1_mm'] = px2mm(self._get_height() / 2, self.mm_per_pixel)
            self.properties['l2_mm'] = px2mm(self._get_height() / 2, self.mm_per_pixel)

        elif is_tapered:
            self.piece_type = "tapered_cylinder"
            self.properties['d1_mm'] = px2mm(self._get_width(), self.mm_per_pixel)
            self.properties['d2_mm'] = self.properties['d1_mm'] * 0.5
            self.properties['length_mm'] = px2mm(self._get_height(), self.mm_per_pixel)

        else:
            self.piece_type = "simple_cylinder"
            self.properties['diameter_mm'] = px2mm(self._get_width(), self.mm_per_pixel)
            self.properties['length_mm'] = px2mm(self._get_height(), self.mm_per_pixel)

        return self.piece_type, self.properties

    def _get_width(self):
        x = self.contour[:, 0, 0]
        return x.max() - x.min()

    def _get_height(self):
        y = self.contour[:, 0, 1]
        return y.max() - y.min()

    def _detect_step(self):
        height = self._get_height()
        mid_y = self.contour[:, 0, 1].min() + height / 2
        top_contour = self.contour[self.contour[:, 0, 1] < mid_y]
        bottom_contour = self.contour[self.contour[:, 0, 1] >= mid_y]
        if len(top_contour) > 5 and len(bottom_contour) > 5:
            top_width = top_contour[:, 0, 0].max() - top_contour[:, 0, 0].min()
            bottom_width = bottom_contour[:, 0, 0].max() - bottom_contour[:, 0, 0].min()
            width_ratio = max(top_width, bottom_width) / min(top_width, bottom_width + 1)
            return width_ratio > 1.3
        return False

    def _detect_taper(self):
        perimeter = cv2.arcLength(self.contour, True)
        epsilon = 0.02 * perimeter
        approx = cv2.approxPolyDP(self.contour, epsilon, True)
        if len(approx) == 4:
            pts = approx.reshape(-1, 2)
            y_sorted = sorted(pts, key=lambda p: p[1])
            top_width = abs(y_sorted[1][0] - y_sorted[0][0])
            bottom_width = abs(y_sorted[3][0] - y_sorted[2][0])
            width_ratio = max(top_width, bottom_width) / min(top_width, bottom_width + 1)
            return width_ratio > 1.2
        return False

    def _detect_hollow(self):
        edges = cv2.Canny(self.image, 30, 100)
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        inner_contours = [c for c in contours if cv2.contourArea(c) > 100]
        return len(inner_contours) > 1


class STL3DLoader:
    """Carga y analiza modelos STL para información 3D."""

    def __init__(self, stl_path):
        self.stl_path = stl_path
        self.mesh = None
        self.loaded = False

    def load(self):
        if not TRIMESH_AVAILABLE:
            print("⚠️  trimesh no disponible - saltando análisis 3D")
            return False
        try:
            self.mesh = trimesh.load(self.stl_path)
            self.loaded = True
            return True
        except Exception as e:
            print(f"❌ Error cargando STL: {e}")
            return False

    def get_volume(self):
        if not self.loaded:
            return None
        return self.mesh.volume

    def get_dimensions(self):
        if not self.loaded:
            return None
        bounds = self.mesh.bounds
        return {
            'x_min': bounds[0][0], 'x_max': bounds[1][0],
            'y_min': bounds[0][1], 'y_max': bounds[1][1],
            'z_min': bounds[0][2], 'z_max': bounds[1][2],
        }

    def estimate_diameter(self):
        if not self.loaded:
            return None
        dims = self.get_dimensions()
        return max(dims['x_max'] - dims['x_min'], dims['y_max'] - dims['y_min'])

    def estimate_length(self):
        if not self.loaded:
            return None
        dims = self.get_dimensions()
        return dims['z_max'] - dims['z_min']


def normalize(v):
    n = math.hypot(v[0], v[1])
    if n == 0:
        return (0, 0)
    return (v[0] / n, v[1] / n)


def line_intersection(p1, p2, p3, p4):
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if denom == 0:
        return None
    px = ((x1*y2 - y1*x2)*(x3 - x4) - (x1 - x2)*(x3*y4 - y3*x4)) / denom
    py = ((x1*y2 - y1*x2)*(y3 - y4) - (y1 - y2)*(x3*y4 - y3*x4)) / denom
    return (px, py)


def offset_polygon(points, offset):
    new_points = []
    n = len(points)
    for i in range(n):
        p_prev = points[i - 1]
        p_curr = points[i]
        p_next = points[(i + 1) % n]
        v1 = (p_curr[0] - p_prev[0], p_curr[1] - p_prev[1])
        v2 = (p_next[0] - p_curr[0], p_next[1] - p_curr[1])
        n1 = normalize((-v1[1], v1[0]))
        n2 = normalize((-v2[1], v2[0]))
        p1a = (p_prev[0] + n1[0] * offset, p_prev[1] + n1[1] * offset)
        p1b = (p_curr[0] + n1[0] * offset, p_curr[1] + n1[1] * offset)
        p2a = (p_curr[0] + n2[0] * offset, p_curr[1] + n2[1] * offset)
        p2b = (p_next[0] + n2[0] * offset, p_next[1] + n2[1] * offset)
        inter = line_intersection(p1a, p1b, p2a, p2b)
        if inter is None:
            inter = p_curr
        new_points.append(inter)
    return new_points


def write_kimla_header(g, program_number, program_name, safe_z=DEFAULT_SAFE_Z, safe_x=DEFAULT_SAFE_X,
                       tool_number=DEFAULT_TOOL_NUMBER, tool_offset=DEFAULT_TOOL_OFFSET,
                       spindle_speed=DEFAULT_SPINDLE_SPEED, coolant=DEFAULT_COOLANT_ON):
    g.write("%\n")
    g.write(f"O{program_number:04d} ({program_name})\n")
    g.write("G21 G90 G17 G54\n")
    g.write(f"T{tool_number:02d}{tool_offset:02d}\n")
    g.write(f"G0 X{safe_x:.3f} Z{safe_z:.3f}\n")
    if coolant:
        g.write("M8\n")
    g.write(f"M3 S{spindle_speed}\n")
    g.write("G4 P0.5\n")


def write_kimla_footer(g, safe_z=DEFAULT_SAFE_Z, safe_x=DEFAULT_SAFE_X, coolant=DEFAULT_COOLANT_ON):
    g.write(f"G0 X{safe_x:.3f} Z{safe_z:.3f}\n")
    if coolant:
        g.write("M9\n")
    g.write("M5\n")
    g.write("M30\n")
    g.write("%\n")


def generate_3d_adaptive_gcode(g, piece_type, properties, tool_radius, contour_depth, pass_depth, machine="kimla", safe_z=DEFAULT_SAFE_Z, safe_x=DEFAULT_SAFE_X):
    g.write("\n(=== MECANIZADO ADAPTATIVO KIMLA ===)\n")
    g.write(f"(Tipo de pieza: {piece_type})\n")
    if piece_type == "simple_cylinder":
        _generate_cylinder_gcode(g, properties, tool_radius, contour_depth, pass_depth, machine, safe_z, safe_x)
    elif piece_type == "stepped_cylinder":
        _generate_stepped_gcode(g, properties, tool_radius, contour_depth, pass_depth, machine, safe_z, safe_x)
    elif piece_type == "tapered_cylinder":
        _generate_tapered_gcode(g, properties, tool_radius, contour_depth, pass_depth, machine, safe_z, safe_x)
    elif piece_type == "hollow_cylinder":
        _generate_hollow_gcode(g, properties, tool_radius, contour_depth, pass_depth, machine, safe_z, safe_x)
    elif piece_type in ("threaded_shaft", "threaded_cylinder"):
        _generate_threaded_gcode(g, properties, tool_radius, contour_depth, pass_depth, machine, safe_z, safe_x)
    elif piece_type in ("shaft_with_hole", "drilled_cylinder"):
        _generate_shaft_with_hole_gcode(g, properties, tool_radius, contour_depth, pass_depth, machine, safe_z, safe_x)
    elif piece_type == "complex_shaft":
        _generate_complex_shaft_gcode(g, properties, tool_radius, contour_depth, pass_depth, machine, safe_z, safe_x)
    else:
        g.write("(Tipo de pieza desconocido - mecanizado generico)\n")


def _generate_turning_profile(g, start_x, end_x, length, radial_step, feed, safe_z, safe_x):
    if radial_step <= 0:
        radial_step = 1.0
    offset = radial_step
    while offset > 0.001 and offset > 0:
        g.write(f"(Rough pass offset {offset:.3f})\n")
        g.write(f"G0 X{start_x + offset:.3f} Z0.000\n")
        g.write(f"G1 X{end_x + offset:.3f} Z{length:.3f} F{feed}\n")
        g.write(f"G0 X{safe_x:.3f} Z{safe_z:.3f}\n")
        offset -= radial_step
    g.write("(Finish pass)\n")
    g.write(f"G0 X{start_x + radial_step:.3f} Z0.000\n")
    g.write(f"G1 X{end_x:.3f} Z{length:.3f} F{feed}\n")
    g.write(f"G0 X{safe_x:.3f} Z{safe_z:.3f}\n")


def _generate_cylinder_gcode(g, props, tool_r, depth, pass_depth, machine, safe_z, safe_x):
    g.write("(Cilindro simple)\n")
    d = props.get('diameter_mm', 60)
    length = props.get('length_mm', 100)
    target_x = d / 2.0
    rough_step = max(pass_depth, tool_r * 0.5, 0.5)
    g.write(f"(Diámetro: {d:.2f}mm, largo: {length:.2f}mm)\n")
    g.write(f"G0 X{safe_x:.3f} Z{safe_z:.3f}\n")
    _generate_turning_profile(g, target_x, target_x, length, rough_step, 120, safe_z, safe_x)


def _generate_stepped_gcode(g, props, tool_r, depth, pass_depth, machine, safe_z, safe_x):
    g.write("(Cilindro escalonado)\n")
    d1 = props.get('d1_mm', 80)
    d2 = props.get('d2_mm', 50)
    l1 = props.get('l1_mm', 60)
    l2 = props.get('l2_mm', l1)
    x1 = d1 / 2.0
    x2 = d2 / 2.0
    rough_step = max(pass_depth, tool_r * 0.5, 0.5)
    g.write(f"(Sección 1: Ø{d1:.2f}mm x {l1:.2f}mm)\n")
    g.write(f"G0 X{safe_x:.3f} Z{safe_z:.3f}\n")
    _generate_turning_profile(g, x1, x1, l1, rough_step, 120, safe_z, safe_x)
    g.write(f"(Sección 2: Ø{d2:.2f}mm x {l2:.2f}mm)\n")
    g.write(f"G0 X{safe_x:.3f} Z{safe_z:.3f}\n")
    g.write(f"G0 X{safe_x:.3f} Z{l1:.3f}\n")
    _generate_turning_profile(g, x2, x2, l2, rough_step, 120, safe_z, safe_x)


def _generate_tapered_gcode(g, props, tool_r, depth, pass_depth, machine, safe_z, safe_x):
    g.write("(Cilindro cónico)\n")
    d1 = props.get('d1_mm', 80)
    d2 = props.get('d2_mm', 30)
    length = props.get('length_mm', 100)
    start_x = d1 / 2.0
    end_x = d2 / 2.0
    rough_step = max(pass_depth, tool_r * 0.5, 0.5)
    g.write(f"(Cono: Ø{d1:.2f}mm → Ø{d2:.2f}mm, L={length:.2f}mm)\n")
    g.write(f"G0 X{safe_x:.3f} Z{safe_z:.3f}\n")
    _generate_turning_profile(g, start_x, end_x, length, rough_step, 120, safe_z, safe_x)


def _generate_hollow_gcode(g, props, tool_r, depth, pass_depth, machine, safe_z, safe_x):
    g.write("(Cilindro hueco)\n")
    outer = props.get('outer_diameter_mm', 70)
    inner = props.get('inner_diameter_mm', 30)
    length = props.get('length_mm', 100)
    target_x = outer / 2.0
    bore_x = inner / 2.0
    rough_step = max(pass_depth, tool_r * 0.5, 0.5)
    g.write(f"(Cilindro hueco: Ø{outer:.2f}mm ext, Ø{inner:.2f}mm int, L={length:.2f}mm)\n")
    g.write(f"G0 X{safe_x:.3f} Z{safe_z:.3f}\n")
    _generate_turning_profile(g, target_x, target_x, length, rough_step, 120, safe_z, safe_x)
    g.write("(Taladrado interior aproximado)\n")
    g.write(f"G0 X{safe_x:.3f} Z{safe_z:.3f}\n")
    g.write(f"G0 X{bore_x + rough_step:.3f} Z0.000\n")
    g.write(f"G1 X{bore_x:.3f} Z{length:.3f} F80\n")
    g.write(f"G0 X{safe_x:.3f} Z{safe_z:.3f}\n")


def _generate_threaded_gcode(g, props, tool_r, depth, pass_depth, machine, safe_z, safe_x):
    d = props.get('diameter_mm', 50.0)
    length = props.get('length_mm', 100.0)
    g.write(f"(Eje roscado: D{d:.2f}mm L{length:.2f}mm)\n")
    g.write(f"G0 X{safe_x:.3f} Z{safe_z:.3f}\n")
    g.write(f"G0 X{d + 2:.3f} Z2.000\n")
    g.write(f"G1 X{d:.3f} F100\n")
    g.write(f"G1 Z{-length:.3f} F150\n")
    g.write(f"G0 X{safe_x:.3f} Z{safe_z:.3f}\n")


def _generate_shaft_with_hole_gcode(g, props, tool_r, depth, pass_depth, machine, safe_z, safe_x):
    d = props.get('diameter_mm', props.get('outer_diameter_mm', 60.0))
    length = props.get('length_mm', 80.0)
    hole_d = props.get('hole_diameter_mm', props.get('inner_diameter_mm', d * 0.3))
    hole_depth = props.get('hole_depth_mm', length * 0.7)
    g.write(f"(Eje con taladro axial: D{d:.2f}mm L{length:.2f}mm, taladro D{hole_d:.2f}mm)\n")
    g.write(f"G0 X{safe_x:.3f} Z{safe_z:.3f}\n")
    g.write(f"G0 X{d + 2:.3f} Z2.000\n")
    g.write(f"G1 X{d:.3f} F100\n")
    g.write(f"G1 Z{-length:.3f} F150\n")
    g.write(f"G0 X{safe_x:.3f} Z{safe_z:.3f}\n")
    g.write(f"G0 X0.000 Z2.000\n")
    g.write(f"G1 X0.000 Z{-hole_depth:.3f} F80\n")
    g.write(f"G0 Z{safe_z:.3f}\n")


def _generate_complex_shaft_gcode(g, props, tool_r, depth, pass_depth, machine, safe_z, safe_x):
    d = props.get('diameter_mm', props.get('d1_mm', 80.0))
    length = props.get('length_mm', 120.0)
    g.write(f"(Eje complejo aproximado: D{d:.2f}mm L{length:.2f}mm en 3 secciones)\n")
    g.write(f"G0 X{safe_x:.3f} Z{safe_z:.3f}\n")
    seg = length / 3.0
    diams = [d, d * 0.85, d * 0.7]
    z_cursor = 0.0
    for i, dseg in enumerate(diams):
        z_next = z_cursor - seg
        g.write(f"(Seccion {i+1}: D{dseg:.2f}mm de Z{z_cursor:.2f} a Z{z_next:.2f})\n")
        g.write(f"G0 X{dseg + 2:.3f} Z{z_cursor + 1:.3f}\n")
        g.write(f"G1 X{dseg:.3f} F100\n")
        g.write(f"G1 Z{z_next:.3f} F150\n")
        g.write(f"G0 X{safe_x:.3f} Z{safe_z:.3f}\n")
        z_cursor = z_next


def load_annotation(image_path):
    base = os.path.splitext(os.path.basename(image_path))[0]
    img_dir = os.path.dirname(os.path.abspath(image_path))
    parent = os.path.dirname(img_dir)
    candidates = [
        os.path.join(parent, "annotations", base + ".json"),
        os.path.join(img_dir, base + ".json"),
        os.path.join(os.path.dirname(parent), "annotations", base + ".json"),
    ]
    for c in candidates:
        if os.path.exists(c):
            try:
                with open(c, encoding="utf-8") as f:
                    return json.load(f), c
            except Exception:
                continue
    return None, None


def apply_annotation_override(annotation, piece_type, properties):
    if not annotation:
        return piece_type, properties, False
    ann_type = annotation.get("part_type")
    if not ann_type:
        return piece_type, properties, False
    entities = annotation.get("entities") or []
    merged = dict(properties)
    for ent in entities:
        for k, v in ent.items():
            if k in ("type", "shape"):
                continue
            merged[k] = v
    return ann_type, merged, True


def analyze_2d_contour(image_path, dpi=DEFAULT_DPI, small_limit=DEFAULT_SMALL_LIMIT,
                       medium_limit=DEFAULT_MEDIUM_LIMIT, tool_diameter=DEFAULT_TOOL_DIAMETER,
                       contour_depth=DEFAULT_CONTOUR_DEPTH, pass_depth=DEFAULT_PASS_DEPTH,
                       verbose=False, machine=None, safe_z=DEFAULT_SAFE_Z, safe_x=DEFAULT_SAFE_X):
    mm_per_pixel = get_mm_per_pixel(dpi)
    if verbose:
        print(f"[2D] Procesando: {image_path}")
        print(f"[2D] DPI: {dpi}, mm/pixel: {mm_per_pixel:.4f}")
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"❌ No se pudo cargar: {image_path}")
        return None
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    edges = cv2.Canny(thresh, 30, 100)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("❌ No se encontraron contornos")
        return None
    return {
        'contours': len(contours),
        'image_2d': img,
        'threshold': thresh,
        'main_contour': max(contours, key=cv2.contourArea) if contours else None,
        'mm_per_pixel': mm_per_pixel,
    }


def analyze_image_complete(image_path, dpi=DEFAULT_DPI, small_limit=DEFAULT_SMALL_LIMIT,
                          medium_limit=DEFAULT_MEDIUM_LIMIT, tool_diameter=DEFAULT_TOOL_DIAMETER,
                          contour_depth=DEFAULT_CONTOUR_DEPTH, pass_depth=DEFAULT_PASS_DEPTH,
                          verbose=False, machine="kimla", safe_z=DEFAULT_SAFE_Z,
                          safe_x=DEFAULT_SAFE_X):
    print(f"\n{'='*70}")
    print(f"ANÁLISIS COMPLETO 2D/3D KIMLA: {os.path.basename(image_path)}")
    print(f"{'='*70}\n")
    analysis_2d = analyze_2d_contour(image_path, dpi, small_limit, medium_limit,
                                     tool_diameter, contour_depth, pass_depth,
                                     verbose, machine, safe_z, safe_x)
    if not analysis_2d:
        return
    print("[FASE 2] Detectando tipo de pieza 3D...")
    detector = Piece3DDetector(analysis_2d['main_contour'], analysis_2d['image_2d'], analysis_2d['mm_per_pixel'])
    piece_type, properties = detector.detect()
    print(f"  ✓ Tipo detectado (geometria): {piece_type}")
    annotation, ann_path = load_annotation(image_path)
    if annotation:
        new_type, new_props, used = apply_annotation_override(annotation, piece_type, properties)
        if used:
            print(f"  ✓ Anotacion encontrada: {os.path.basename(ann_path)}")
            print(f"  ✓ Tipo desde anotacion: {new_type}")
            piece_type, properties = new_type, new_props
    print(f"  ✓ Propiedades: {properties}")
    print("[FASE 3] Buscando modelo 3D (STL)...")
    stl_loader = None
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    stl_search_paths = [f"dataset_lathe_3d/models/{base_name}.stl"]
    for stl_path in stl_search_paths:
        if os.path.exists(stl_path):
            print(f"  ✓ STL encontrado: {stl_path}")
            candidate_loader = STL3DLoader(stl_path)
            if candidate_loader.load():
                stl_loader = candidate_loader
                volume = stl_loader.get_volume()
                dims = stl_loader.get_dimensions()
                print(f"  ✓ Volumen: {volume:.2f} mm³")
                print(f"  ✓ Dimensiones: X[{dims['x_min']:.1f}..{dims['x_max']:.1f}], Z[{dims['z_min']:.1f}..{dims['z_max']:.1f}]")
                break
            else:
                print("  ⚠️  STL encontrado pero no se pudo cargar")
    stl_loaded = stl_loader is not None and stl_loader.loaded
    if not stl_loaded:
        print("  ⚠️  No se encontró o no se cargó modelo STL - usando estimación 2D")
    print("[FASE 4] Generando G-code...")
    gcode_path = image_path.replace(".png", "_kimla.gcode")
    with open(gcode_path, "w", encoding="utf-8") as g:
        write_kimla_header(g, 1000, base_name, safe_z, safe_x,
                           DEFAULT_TOOL_NUMBER, DEFAULT_TOOL_OFFSET,
                           DEFAULT_SPINDLE_SPEED, DEFAULT_COOLANT_ON)
        generate_3d_adaptive_gcode(g, piece_type, properties, tool_diameter / 2,
                                   contour_depth, pass_depth, machine, safe_z, safe_x)
        write_kimla_footer(g, safe_z, safe_x, DEFAULT_COOLANT_ON)
    print(f"  ✓ G-code generado: {gcode_path}")
    report_path = image_path.replace(".png", "_kimla_report.json")
    report = {
        'image': os.path.basename(image_path),
        'dpi': dpi,
        'mm_per_pixel': analysis_2d['mm_per_pixel'],
        'analysis_2d': {'contours_detected': analysis_2d['contours']},
        'analysis_3d': {'piece_type': piece_type, 'properties': properties, 'stl_loaded': stl_loaded},
        'gcode': {'output_file': os.path.basename(gcode_path), 'machine': machine, 'safe_z_mm': safe_z, 'safe_x_mm': safe_x, 'tool_diameter_mm': tool_diameter, 'contour_depth_mm': contour_depth, 'pass_depth_mm': pass_depth},
    }
    if stl_loaded:
        report['analysis_3d']['stl_volume_mm3'] = stl_loader.get_volume()
        dims = stl_loader.get_dimensions()
        report['analysis_3d']['stl_dimensions_mm'] = {'x': [dims['x_min'], dims['x_max']], 'y': [dims['y_min'], dims['y_max']], 'z': [dims['z_min'], dims['z_max']]}
    with open(report_path, "w", encoding="utf-8") as rf:
        json.dump(report, rf, indent=2, ensure_ascii=False)
    print(f"  ✓ Reporte: {report_path}")
    print(f"\n{'='*70}")
    print("✅ ANÁLISIS KIMLA COMPLETADO")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Análisis avanzado 2D/3D para CNC Kimla", formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="""
Ejemplos:
  python analyze_image_3d_kimla.py imagen.png --machine kimla
  python analyze_image_3d_kimla.py dataset_lathe_2d/images/000_simple_cylinder.png --safe-z 80 --safe-x 120 --verbose
""")
    parser.add_argument("image", help="Ruta a imagen PNG")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI, help=f"DPI (default: {DEFAULT_DPI})")
    parser.add_argument("--machine", default="kimla", help="Máquina (default: kimla)")
    parser.add_argument("--safe-z", type=float, default=DEFAULT_SAFE_Z, help=f"Altura segura Z mm (default: {DEFAULT_SAFE_Z})")
    parser.add_argument("--safe-x", type=float, default=DEFAULT_SAFE_X, help=f"Posición segura X mm (default: {DEFAULT_SAFE_X})")
    parser.add_argument("--tool-diameter", type=float, default=DEFAULT_TOOL_DIAMETER, help=f"Diámetro herramienta mm (default: {DEFAULT_TOOL_DIAMETER})")
    parser.add_argument("--contour-depth", type=float, default=DEFAULT_CONTOUR_DEPTH, help=f"Profundidad mm (default: {DEFAULT_CONTOUR_DEPTH})")
    parser.add_argument("--pass-depth", type=float, default=DEFAULT_PASS_DEPTH, help=f"Profundidad pasada mm (default: {DEFAULT_PASS_DEPTH})")
    parser.add_argument("--verbose", action="store_true", help="Modo verbose")
    args = parser.parse_args()
    try:
        analyze_image_complete(
            args.image,
            dpi=args.dpi,
            tool_diameter=args.tool_diameter,
            contour_depth=args.contour_depth,
            pass_depth=args.pass_depth,
            verbose=args.verbose,
            machine=args.machine,
            safe_z=args.safe_z,
            safe_x=args.safe_x
        )
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
