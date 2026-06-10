import os
import json
import math
import random
import svgwrite
import numpy as np
import cv2

# ============================
# CONFIGURACIÓN GENERAL - TORNO
# ============================

DPI = 300
MM_PER_INCH = 25.4
MM_PER_PIXEL = MM_PER_INCH / DPI

A4_INCH_W, A4_INCH_H = 8.27, 11.69
W_PX = int(round(A4_INCH_W * DPI))   # 2481 px
H_PX = int(round(A4_INCH_H * DPI))   # 3508 px

OUT_DIR = "dataset_lathe_2d"
SVG_DIR = os.path.join(OUT_DIR, "svgs")
IMG_DIR = os.path.join(OUT_DIR, "images")
ANN_DIR = os.path.join(OUT_DIR, "annotations")

os.makedirs(SVG_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(ANN_DIR, exist_ok=True)

# ============================
# FUNCIONES DE CONVERSIÓN
# ============================

def mm2px(mm):
    return mm / MM_PER_PIXEL

def px2mm(px):
    return px * MM_PER_PIXEL

# ============================
# UTILIDADES GEOMÉTRICAS
# ============================

def draw_thread(dwg, img, cx, cy, diameter_mm, length_mm, pitch_mm=2.0, color=0):
    """
    Dibuja una rosca métrica en el perfil (vista frontal de torno).
    Simula una rosca con líneas alternas.
    """
    diameter_px = mm2px(diameter_mm)
    length_px = mm2px(length_mm)
    pitch_px = mm2px(pitch_mm)
    
    x_center = cx
    y_top = cy - length_px / 2
    y_bottom = cy + length_px / 2
    
    num_threads = int(length_px / pitch_px)
    
    for i in range(num_threads):
        y = y_top + i * pitch_px
        # Triángulo de rosca
        x1 = x_center - diameter_px / 2
        x2 = x_center + diameter_px / 2
        x3 = x_center
        
        pts = np.array([
            [x1, y],
            [x3, y + pitch_px / 4],
            [x2, y + pitch_px / 2]
        ], dtype=np.int32)
        
        cv2.polylines(img, [pts], False, color, 2)


def draw_chamfer(dwg, img, x, y, angle_deg=45, size_mm=2.0, color=0):
    """
    Dibuja un chaflán en una arista (ángulo típico 45°).
    """
    size_px = mm2px(size_mm)
    angle_rad = math.radians(angle_deg)
    
    dx = size_px * math.cos(angle_rad)
    dy = size_px * math.sin(angle_rad)
    
    pt1 = (int(x), int(y))
    pt2 = (int(x + dx), int(y + dy))
    
    cv2.line(img, pt1, pt2, color, 2)


def draw_step(dwg, img, x1, y1, x2, y2, step_height_mm=5.0, color=0):
    """
    Dibuja un escalonamiento (diferencia de diámetro).
    """
    step_px = mm2px(step_height_mm)
    
    # Línea vertical (cambio de diámetro)
    cv2.line(img, (int(x1), int(y1)), (int(x1), int(y2)), color, 2)
    # Línea horizontal (cara de escalonamiento)
    cv2.line(img, (int(x1), int(y2)), (int(x2), int(y2)), color, 2)
    # Línea inclinada (transición suave)
    cv2.line(img, (int(x2), int(y2)), (int(x2), int(y1)), color, 2)


# ============================
# PLANTILLAS DE PIEZAS DE TORNO
# ============================

def template_simple_cylinder(dwg, img, cx, cy):
    """
    Cilindro simple: pieza básica de torno.
    """
    entities = []
    
    diameter_mm = 60
    length_mm = 100
    
    diameter_px = mm2px(diameter_mm)
    length_px = mm2px(length_mm)
    
    x_left = cx - length_px / 2
    x_right = cx + length_px / 2
    y_top = cy - diameter_px / 2
    y_bottom = cy + diameter_px / 2
    
    # Dibuja el rectángulo (perfil del cilindro)
    pts = np.array([
        [x_left, y_top],
        [x_right, y_top],
        [x_right, y_bottom],
        [x_left, y_bottom]
    ], dtype=np.int32)
    
    cv2.polylines(img, [pts], True, 0, 2)
    
    entities.append({
        'type': 'contour',
        'shape': 'cylinder',
        'diameter_mm': diameter_mm,
        'length_mm': length_mm,
        'center_mm': (px2mm(cx), px2mm(cy))
    })
    
    return entities


def template_stepped_cylinder(dwg, img, cx, cy):
    """
    Cilindro escalonado: dos diámetros diferentes.
    """
    entities = []
    
    d1_mm = 80      # Diámetro mayor
    d2_mm = 50      # Diámetro menor
    l1_mm = 60      # Largo sección mayor
    l2_mm = 60      # Largo sección menor
    
    d1_px = mm2px(d1_mm)
    d2_px = mm2px(d2_mm)
    l1_px = mm2px(l1_mm)
    l2_px = mm2px(l2_mm)
    
    # Sección 1 (diámetro mayor)
    x1_left = cx - (l1_px + l2_px) / 2
    x1_right = x1_left + l1_px
    y1_top = cy - d1_px / 2
    y1_bottom = cy + d1_px / 2
    
    # Sección 2 (diámetro menor)
    x2_left = x1_right
    x2_right = x2_left + l2_px
    y2_top = cy - d2_px / 2
    y2_bottom = cy + d2_px / 2
    
    # Perfil escalonado
    pts = np.array([
        [x1_left, y1_top],
        [x1_right, y1_top],
        [x1_right, y2_top],      # Escalón (arista)
        [x2_right, y2_top],
        [x2_right, y2_bottom],
        [x1_right, y2_bottom],   # Escalón inferior
        [x1_right, y1_bottom],
        [x1_left, y1_bottom]
    ], dtype=np.int32)
    
    cv2.polylines(img, [pts], True, 0, 2)
    
    # Chaflanes en los escalones
    draw_chamfer(dwg, img, x1_right, y1_top, 45, 2.0)
    draw_chamfer(dwg, img, x1_right, y1_bottom, 45, 2.0)
    
    entities.append({
        'type': 'contour',
        'shape': 'stepped_cylinder',
        'd1_mm': d1_mm,
        'd2_mm': d2_mm,
        'l1_mm': l1_mm,
        'l2_mm': l2_mm
    })
    
    return entities


def template_threaded_shaft(dwg, img, cx, cy):
    """
    Eje roscado: cilindro con rosca en una sección.
    """
    entities = []
    
    diameter_mm = 50
    length_mm = 120
    thread_length_mm = 40
    pitch_mm = 2.0
    
    diameter_px = mm2px(diameter_mm)
    length_px = mm2px(length_mm)
    thread_length_px = mm2px(thread_length_mm)
    
    x_left = cx - length_px / 2
    x_right = cx + length_px / 2
    y_top = cy - diameter_px / 2
    y_bottom = cy + diameter_px / 2
    x_thread_start = x_right - thread_length_px
    
    # Sección sin rosca
    pts_smooth = np.array([
        [x_left, y_top],
        [x_thread_start, y_top],
        [x_thread_start, y_bottom],
        [x_left, y_bottom]
    ], dtype=np.int32)
    cv2.polylines(img, [pts_smooth], True, 0, 2)
    
    # Sección con rosca (líneas helicoidales en 2D)
    for i in range(int(thread_length_px / mm2px(pitch_mm))):
        y_thread = y_top + (i % 2) * mm2px(pitch_mm)
        x1 = x_thread_start + i * mm2px(pitch_mm) / 2
        x2 = x1 + mm2px(pitch_mm) / 2
        cv2.line(img, (int(x1), int(y_thread)), (int(x2), int(y_bottom if y_thread == y_top else y_top)), 0, 2)
    
    # Contorno exterior de rosca
    cv2.line(img, (int(x_thread_start), int(y_top)), (int(x_right), int(y_top)), 0, 2)
    cv2.line(img, (int(x_thread_start), int(y_bottom)), (int(x_right), int(y_bottom)), 0, 2)
    
    entities.append({
        'type': 'contour',
        'shape': 'threaded_shaft',
        'diameter_mm': diameter_mm,
        'length_mm': length_mm,
        'thread_length_mm': thread_length_mm,
        'pitch_mm': pitch_mm
    })
    
    return entities


def template_tapered_shaft(dwg, img, cx, cy):
    """
    Eje cónico: cilindro que se reduce de diámetro (cono).
    """
    entities = []
    
    d1_mm = 80      # Diámetro mayor
    d2_mm = 30      # Diámetro menor
    length_mm = 100
    
    d1_px = mm2px(d1_mm)
    d2_px = mm2px(d2_mm)
    length_px = mm2px(length_mm)
    
    x_left = cx - length_px / 2
    x_right = cx + length_px / 2
    
    # Perfil cónico (trapecio)
    pts = np.array([
        [x_left, cy - d1_px / 2],
        [x_right, cy - d2_px / 2],
        [x_right, cy + d2_px / 2],
        [x_left, cy + d1_px / 2]
    ], dtype=np.int32)
    
    cv2.polylines(img, [pts], True, 0, 2)
    
    entities.append({
        'type': 'contour',
        'shape': 'tapered_shaft',
        'd1_mm': d1_mm,
        'd2_mm': d2_mm,
        'length_mm': length_mm
    })
    
    return entities


def template_shaft_with_hole(dwg, img, cx, cy):
    """
    Eje con agujero central pasante (eje hueco).
    """
    entities = []
    
    outer_diameter_mm = 70
    inner_diameter_mm = 30
    length_mm = 110
    
    outer_d_px = mm2px(outer_diameter_mm)
    inner_d_px = mm2px(inner_diameter_mm)
    length_px = mm2px(length_mm)
    
    x_left = cx - length_px / 2
    x_right = cx + length_px / 2
    
    # Contorno exterior
    pts_outer = np.array([
        [x_left, cy - outer_d_px / 2],
        [x_right, cy - outer_d_px / 2],
        [x_right, cy + outer_d_px / 2],
        [x_left, cy + outer_d_px / 2]
    ], dtype=np.int32)
    cv2.polylines(img, [pts_outer], True, 0, 2)
    
    # Contorno interior (agujero)
    pts_inner = np.array([
        [x_left, cy - inner_d_px / 2],
        [x_right, cy - inner_d_px / 2],
        [x_right, cy + inner_d_px / 2],
        [x_left, cy + inner_d_px / 2]
    ], dtype=np.int32)
    cv2.polylines(img, [pts_inner], True, 0, 2)
    
    entities.append({
        'type': 'contour',
        'shape': 'hollow_shaft',
        'outer_diameter_mm': outer_diameter_mm,
        'inner_diameter_mm': inner_diameter_mm,
        'length_mm': length_mm
    })
    
    return entities


def template_complex_shaft(dwg, img, cx, cy):
    """
    Eje complejo: combinación de cilindro, cono, rosca y agujero.
    """
    entities = []
    
    # Definir secciones
    sections = [
        {'type': 'cylinder', 'd': 60, 'l': 30},
        {'type': 'taper', 'd1': 60, 'd2': 40, 'l': 30},
        {'type': 'cylinder', 'd': 40, 'l': 40},
    ]
    
    total_length_mm = sum(s['l'] for s in sections)
    total_length_px = mm2px(total_length_mm)
    
    x_start = cx - total_length_px / 2
    y_center = cy
    
    pts = []
    x_current = x_start
    hole_diameter_mm = 15
    hole_d_px = mm2px(hole_diameter_mm)
    
    # Construcción del perfil
    for section in sections:
        length_px = mm2px(section['l'])
        
        if section['type'] == 'cylinder':
            d_px = mm2px(section['d'])
            pts.append([x_current, y_center - d_px / 2])
            pts.append([x_current + length_px, y_center - d_px / 2])
            x_current += length_px
        
        elif section['type'] == 'taper':
            d1_px = mm2px(section['d1'])
            d2_px = mm2px(section['d2'])
            pts.append([x_current, y_center - d1_px / 2])
            pts.append([x_current + length_px, y_center - d2_px / 2])
            x_current += length_px
    
    # Cerrar perfil
    x_current = x_start
    for section in reversed(sections):
        length_px = mm2px(section['l'])
        
        if section['type'] == 'cylinder':
            d_px = mm2px(section['d'])
            pts.append([x_current + length_px, y_center + d_px / 2])
        elif section['type'] == 'taper':
            d1_px = mm2px(section['d1'])
            d2_px = mm2px(section['d2'])
            pts.append([x_current + length_px, y_center + d2_px / 2])
        
        x_current += length_px
    
    pts_array = np.array(pts, dtype=np.int32)
    cv2.polylines(img, [pts_array], True, 0, 2)
    
    # Agujero central
    cv2.line(img, (int(x_start), int(y_center)), (int(x_start + total_length_px), int(y_center)), 0, 2)
    cv2.circle(img, (int(x_start), int(y_center)), int(hole_d_px / 2), 0, 2)
    cv2.circle(img, (int(x_start + total_length_px), int(y_center)), int(hole_d_px / 2), 0, 2)
    
    entities.append({
        'type': 'contour',
        'shape': 'complex_shaft',
        'sections': sections,
        'hole_diameter_mm': hole_diameter_mm
    })
    
    return entities


TEMPLATES_LATHE = [
    ("simple_cylinder", template_simple_cylinder),
    ("stepped_cylinder", template_stepped_cylinder),
    ("threaded_shaft", template_threaded_shaft),
    ("tapered_shaft", template_tapered_shaft),
    ("shaft_with_hole", template_shaft_with_hole),
    ("complex_shaft", template_complex_shaft),
]

# ============================
# GENERAR SVG Y PNG
# ============================

def create_lathe_part(name, template_fn, svg_path, img_path, ann_path):
    """
    Crea una pieza de torno completa: SVG, PNG y anotaciones.
    """
    # Crear imagen blanca
    img = np.full((H_PX, W_PX), 255, dtype=np.uint8)
    
    cx, cy = W_PX / 2, H_PX / 2
    
    # Llamar a template para dibujar
    entities = template_fn(None, img, cx, cy)
    
    # Aplicar transformaciones (rotación, ruido)
    angle = random.uniform(-1, 1)
    M = cv2.getRotationMatrix2D((W_PX / 2, H_PX / 2), angle, 1.0)
    img = cv2.warpAffine(img, M, (W_PX, H_PX), borderValue=255)
    
    noise = np.random.normal(0, 3, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # Guardar imagen
    cv2.imwrite(img_path, img)
    
    # Crear anotaciones
    ann = {
        'image_id': os.path.basename(img_path),
        'part_type': name,
        'dpi': DPI,
        'mm_per_pixel': MM_PER_PIXEL,
        'entities': entities
    }
    
    with open(ann_path, 'w') as f:
        json.dump(ann, f, indent=2, ensure_ascii=False)
    
    return img_path


# ============================
# GENERAR DATASET
# ============================

def generate_lathe_dataset(n=30):
    """
    Genera un dataset de piezas de torno realistas.
    """
    for i in range(n):
        name, fn = random.choice(TEMPLATES_LATHE)
        
        img_path = os.path.join(IMG_DIR, f"{i:03d}_{name}.png")
        ann_path = os.path.join(ANN_DIR, f"{i:03d}_{name}.json")
        svg_path = os.path.join(SVG_DIR, f"{i:03d}_{name}.svg")
        
        create_lathe_part(name, fn, svg_path, img_path, ann_path)
        print(f"✓ Generated: {img_path}")


# ============================
# MAIN
# ============================

if __name__ == "__main__":
    print("Generando dataset de piezas de torno realistas...")
    generate_lathe_dataset(30)
    print(f"✓ Dataset completado en {OUT_DIR}/")
