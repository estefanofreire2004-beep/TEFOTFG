#!/usr/bin/env python3
"""
ANALYZE_IMAGE_MILLING_KIMLA.PY - Análisis de imagen 2D para CNC Milling Kimla
=============================================================================
Este script procesa una imagen 2D y genera G-code para fresado (milling) en un
control Kimla/Fanuc-style.

- Analiza contornos 2D
- Genera trayectorias de perfil de fresado sobre XY
- Soporta múltiples pasadas de profundidad
- Genera un archivo *_milling.gcode y reporte *_milling_report.json
"""

import cv2
import numpy as np
import json
import os
import sys
import math
import argparse

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_DPI = 300
DEFAULT_MM_PER_INCH = 25.4
DEFAULT_TOOL_DIAMETER = 6.0
DEFAULT_CUT_DEPTH = 3.0
DEFAULT_PASS_DEPTH = 1.0
DEFAULT_SAFE_Z = 10.0
DEFAULT_SPINDLE_SPEED = 3000
DEFAULT_FEED_RATE = 1200
DEFAULT_FEED_PLUNGE = 300
DEFAULT_COOLANT_ON = True
DEFAULT_MARGIN_MM = 10.0
DEFAULT_TOOL_NUMBER = 1
DEFAULT_TOOL_OFFSET = 1


def get_mm_per_pixel(dpi):
    return DEFAULT_MM_PER_INCH / dpi


def px2mm(px, mm_per_pixel):
    return px * mm_per_pixel


def simplify_contour(contour, epsilon_ratio=0.01):
    perimeter = cv2.arcLength(contour, True)
    epsilon = epsilon_ratio * perimeter
    approx = cv2.approxPolyDP(contour, epsilon, True)
    return approx.reshape(-1, 2)


def contour_to_mm(points, mm_per_pixel):
    return [(px2mm(float(x), mm_per_pixel), px2mm(float(y), mm_per_pixel)) for x, y in points]


def compute_bounds(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), max(xs), min(ys), max(ys)


def write_kimla_header(g, program_number, program_name, safe_z=DEFAULT_SAFE_Z,
                       tool_number=DEFAULT_TOOL_NUMBER, tool_offset=DEFAULT_TOOL_OFFSET,
                       spindle_speed=DEFAULT_SPINDLE_SPEED, coolant=DEFAULT_COOLANT_ON,
                       tool_diameter=DEFAULT_TOOL_DIAMETER):
    g.write("%\n")
    g.write(f":{program_number:04d} ({program_name})\n")
    g.write(f"({program_name})\n")
    g.write("G90 G10 L2 P1 X0 Y0 Z0\n")
    g.write("G90 G17\n")
    g.write("G54\n")
    g.write(f"N10 T{tool_number} M6\n")
    g.write(f"T{tool_number}\n")
    g.write("M01\n")
    g.write(f"(*TOOL {tool_number} - DIA {tool_diameter:.1f}*)\n")
    g.write(f"G90 G0 M3 S{spindle_speed}\n")
    g.write(f"G0 Z{safe_z:.3f}\n")
    if coolant:
        g.write("M8\n")
    g.write(f"G43 H{tool_offset} Z{safe_z:.3f}\n")


def write_kimla_footer(g, safe_z=DEFAULT_SAFE_Z, coolant=DEFAULT_COOLANT_ON):
    g.write(f"G0 Z{safe_z:.3f}\n")
    if coolant:
        g.write("M9\n")
    g.write("M5\n")
    g.write("M30\n")
    g.write("%\n")


def generate_milling_profile(g, contour_mm, cut_depth, pass_depth, feed, safe_z,
                             program_name, margin=DEFAULT_MARGIN_MM):
    if not contour_mm:
        return
    x0, x1, y0, y1 = compute_bounds(contour_mm)
    start_x = x0
    start_y = y0
    g.write("(=== FRESADO DE PERFIL EN XY ===)\n")
    g.write(f"(Contorno con {len(contour_mm)} puntos, profundidad total {cut_depth:.3f}mm)\n")
    g.write(f"G90 G0 X{start_x:.3f} Y{start_y:.3f} Z{safe_z:.3f}\n")
    g.write(f"M98 P3 ({program_name}-PROFILE)\n")
    g.write("M9\n")
    g.write(f"G0 Z{safe_z:.3f}\n")
    g.write("G90\n")
    g.write(":3\n")
    g.write("(-----------------------------)\n")
    g.write(f"({program_name} - PROFILE)\n")
    g.write("(-----------------------------)\n")
    g.write(f"G90 G0 X{start_x:.3f} Y{start_y:.3f} Z{safe_z:.3f}\n")
    total_depth = cut_depth
    current_depth = 0.0
    pass_number = 1
    while current_depth < total_depth:
        current_depth = min(current_depth + pass_depth, total_depth)
        z_target = -current_depth
        g.write(f"(Pass {pass_number}: Z{z_target:.3f})\n")
        g.write(f"G1 Z{z_target:.3f} F{DEFAULT_FEED_PLUNGE}\n")
        for i, (x, y) in enumerate(contour_mm):
            if i == 0:
                g.write(f"G1 X{x:.3f} Y{y:.3f} F{feed}\n")
            else:
                g.write(f"G1 X{x:.3f} Y{y:.3f}\n")
        g.write(f"G1 X{contour_mm[0][0]:.3f} Y{contour_mm[0][1]:.3f}\n")
        g.write(f"G0 Z{safe_z:.3f}\n")
        pass_number += 1
    g.write(f"G0 Z{safe_z:.3f}\n")
    g.write("M99\n")


def analyze_2d_contour(image_path, dpi=DEFAULT_DPI, verbose=False):
    mm_per_pixel = get_mm_per_pixel(dpi)
    if verbose:
        print(f"[2D] Procesando: {image_path}")
        print(f"[2D] DPI: {dpi}, mm/pixel: {mm_per_pixel:.4f}")
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"❌ No se pudo cargar: {image_path}")
        return None
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("❌ No se encontraron contornos")
        return None
    main_contour = max(contours, key=cv2.contourArea)
    simplified = simplify_contour(main_contour, epsilon_ratio=0.01)
    contour_mm = contour_to_mm(simplified, mm_per_pixel)
    bounds = compute_bounds(contour_mm)
    return {
        'contours': len(contours),
        'main_contour': contour_mm,
        'bounds_mm': bounds,
        'mm_per_pixel': mm_per_pixel,
    }


def analyze_image_complete(image_path, dpi=DEFAULT_DPI, tool_diameter=DEFAULT_TOOL_DIAMETER,
                          cut_depth=DEFAULT_CUT_DEPTH, pass_depth=DEFAULT_PASS_DEPTH,
                          feed_rate=DEFAULT_FEED_RATE, safe_z=DEFAULT_SAFE_Z,
                          verbose=False):
    print(f"\n{'='*70}")
    print(f"ANÁLISIS COMPLETO DE FRESADO KIMLA: {os.path.basename(image_path)}")
    print(f"{'='*70}\n")
    analysis_2d = analyze_2d_contour(image_path, dpi, verbose)
    if not analysis_2d:
        return
    print(f"  ✓ Contornos detectados: {analysis_2d['contours']}")
    print(f"  ✓ Puntos de contorno mm: {len(analysis_2d['main_contour'])}")
    print("[FASE 3] Generando G-code de fresado...")
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    gcode_path = image_path.replace(".png", "_milling.gcode")
    with open(gcode_path, "w", encoding="utf-8") as g:
        write_kimla_header(g, 1000, base_name, safe_z,
                           DEFAULT_TOOL_NUMBER, DEFAULT_TOOL_OFFSET,
                           DEFAULT_SPINDLE_SPEED, DEFAULT_COOLANT_ON,
                           tool_diameter)
        generate_milling_profile(g, analysis_2d['main_contour'], cut_depth,
                                 pass_depth, feed_rate, safe_z,
                                 base_name)
        write_kimla_footer(g, safe_z, DEFAULT_COOLANT_ON)
    report_path = image_path.replace(".png", "_milling_report.json")
    report = {
        'image': os.path.basename(image_path),
        'dpi': dpi,
        'mm_per_pixel': analysis_2d['mm_per_pixel'],
        'analysis_2d': {
            'contours_detected': analysis_2d['contours'],
            'contour_points': len(analysis_2d['main_contour']),
        },
        'gcode': {
            'output_file': os.path.basename(gcode_path),
            'safe_z_mm': safe_z,
            'tool_diameter_mm': tool_diameter,
            'cut_depth_mm': cut_depth,
            'pass_depth_mm': pass_depth,
            'feed_rate_mm_per_min': feed_rate,
        }
    }
    with open(report_path, "w", encoding="utf-8") as rf:
        json.dump(report, rf, indent=2, ensure_ascii=False)
    print(f"  ✓ G-code generado: {gcode_path}")
    print(f"  ✓ Reporte generado: {report_path}")
    print(f"\n{'='*70}")
    print("✅ FRESADO KIMLA COMPLETADO")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Análisis 2D para fresado Kimla", formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python analyze_image_milling_kimla.py imagen.png --cut-depth 3 --pass-depth 1 --feed-rate 600
  python analyze_image_milling_kimla.py dataset_lathe_2d/images/010_stepped_cylinder.png --verbose
""")
    parser.add_argument("image", help="Ruta a imagen PNG")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI, help=f"DPI (default: {DEFAULT_DPI})")
    parser.add_argument("--tool-diameter", type=float, default=DEFAULT_TOOL_DIAMETER, help=f"Diámetro herramienta mm (default: {DEFAULT_TOOL_DIAMETER})")
    parser.add_argument("--cut-depth", type=float, default=DEFAULT_CUT_DEPTH, help=f"Profundidad de corte total mm (default: {DEFAULT_CUT_DEPTH})")
    parser.add_argument("--pass-depth", type=float, default=DEFAULT_PASS_DEPTH, help=f"Profundidad por pasada mm (default: {DEFAULT_PASS_DEPTH})")
    parser.add_argument("--feed-rate", type=float, default=DEFAULT_FEED_RATE, help=f"Avance mm/min (default: {DEFAULT_FEED_RATE})")
    parser.add_argument("--safe-z", type=float, default=DEFAULT_SAFE_Z, help=f"Altura segura Z mm (default: {DEFAULT_SAFE_Z})")
    parser.add_argument("--verbose", action="store_true", help="Modo verbose")
    args = parser.parse_args()
    try:
        analyze_image_complete(
            args.image,
            dpi=args.dpi,
            tool_diameter=args.tool_diameter,
            cut_depth=args.cut_depth,
            pass_depth=args.pass_depth,
            feed_rate=args.feed_rate,
            safe_z=args.safe_z,
            verbose=args.verbose,
        )
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
