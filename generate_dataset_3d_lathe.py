import os
import json
import math
import random
import numpy as np
import cv2

try:
    import trimesh
    TRIMESH_AVAILABLE = True
except ImportError:
    TRIMESH_AVAILABLE = False
    print("⚠️  Advertencia: trimesh no instalado. Instala con: pip install trimesh numpy-stl")

# ============================
# CONFIGURACIÓN GENERAL - 3D
# ============================

DPI = 300
MM_PER_INCH = 25.4
MM_PER_PIXEL = MM_PER_INCH / DPI

OUTPUT_WIDTH = 1024
OUTPUT_HEIGHT = 1024

OUT_DIR = "dataset_lathe_3d"
IMG_DIR = os.path.join(OUT_DIR, "images")
ANN_DIR = os.path.join(OUT_DIR, "annotations")
STL_DIR = os.path.join(OUT_DIR, "models")

os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(ANN_DIR, exist_ok=True)
os.makedirs(STL_DIR, exist_ok=True)

# ============================
# FUNCIONES 3D
# ============================

def create_cylinder_mesh(diameter_mm, length_mm, resolution=32):
    """
    Crea un cilindro sólido en 3D.
    """
    radius = diameter_mm / 2
    cylinder = trimesh.creation.cylinder(radius=radius, height=length_mm, sections=resolution)
    return cylinder


def create_stepped_cylinder_mesh(d1_mm, d2_mm, l1_mm, l2_mm):
    """
    Crea un cilindro escalonado.
    """
    r1 = d1_mm / 2
    r2 = d2_mm / 2
    
    # Cilindro 1
    cyl1 = trimesh.creation.cylinder(radius=r1, height=l1_mm, sections=32)
    cyl1.apply_translation([0, 0, l1_mm / 2])
    
    # Cilindro 2
    cyl2 = trimesh.creation.cylinder(radius=r2, height=l2_mm, sections=32)
    cyl2.apply_translation([0, 0, l1_mm + l2_mm / 2])
    
    # Unir
    combined = trimesh.util.concatenate([cyl1, cyl2])
    return combined


def create_tapered_cylinder_mesh(d1_mm, d2_mm, length_mm, resolution=32):
    """
    Crea un cilindro cónico (taper).
    """
    # Crear vértices para un cono truncado
    r1 = d1_mm / 2
    r2 = d2_mm / 2
    height = length_mm
    
    # Generar círculos base y superior
    angles = np.linspace(0, 2 * np.pi, resolution, endpoint=False)
    
    # Base
    base_x = r1 * np.cos(angles)
    base_y = r1 * np.sin(angles)
    base_z = np.zeros(resolution)
    
    # Superior
    top_x = r2 * np.cos(angles)
    top_y = r2 * np.sin(angles)
    top_z = np.full(resolution, height)
    
    # Combinar vértices
    vertices = np.vstack([
        np.column_stack([base_x, base_y, base_z]),
        np.column_stack([top_x, top_y, top_z]),
        [[0, 0, 0]],  # Centro base
        [[0, 0, height]]  # Centro superior
    ])
    
    # Crear caras (triángulos)
    faces = []
    for i in range(resolution):
        i_next = (i + 1) % resolution
        # Lado lateral
        faces.append([i, i_next, i + resolution])
        faces.append([i_next, i_next + resolution, i + resolution])
        # Base
        faces.append([i, resolution * 2, i_next])
        # Superior
        faces.append([i + resolution, i_next + resolution, resolution * 2 + 1])
    
    mesh = trimesh.Trimesh(vertices=vertices, faces=np.array(faces))
    return mesh


def create_hollow_cylinder_mesh(outer_d_mm, inner_d_mm, length_mm):
    """
    Crea un cilindro hueco.
    """
    outer = trimesh.creation.cylinder(radius=outer_d_mm / 2, height=length_mm, sections=32)
    inner = trimesh.creation.cylinder(radius=inner_d_mm / 2, height=length_mm + 10, sections=32)
    
    # Usar diferencia booleana si está disponible
    try:
        hollow = trimesh.boolean.difference(outer, inner)
        return hollow
    except:
        # Fallback: solo el cilindro exterior
        return outer


def create_complex_shaft_mesh(sections):
    """
    Crea un eje complejo con múltiples secciones.
    Formato: [{'type': 'cylinder', 'd': 60, 'l': 30}, ...]
    """
    meshes = []
    z_current = 0
    
    for section in sections:
        if section['type'] == 'cylinder':
            mesh = trimesh.creation.cylinder(
                radius=section['d'] / 2,
                height=section['l'],
                sections=32
            )
            mesh.apply_translation([0, 0, z_current + section['l'] / 2])
            meshes.append(mesh)
            z_current += section['l']
        
        elif section['type'] == 'taper':
            mesh = create_tapered_cylinder_mesh(
                section['d1'],
                section['d2'],
                section['l']
            )
            mesh.apply_translation([0, 0, z_current])
            meshes.append(mesh)
            z_current += section['l']
    
    combined = trimesh.util.concatenate(meshes)
    return combined


# ============================
# RENDERIZADO 2D
# ============================

def render_mesh_to_image(mesh, output_path, view_angle=(45, 30, 0), image_size=(OUTPUT_WIDTH, OUTPUT_HEIGHT)):
    """
    Renderiza un mesh 3D a una imagen 2D con proyección ortogonal.
    """
    try:
        # Posicionar mesh
        mesh.apply_translation(-mesh.centroid)
        
        # Proyección ortogonal (perfil de torno)
        # Para un torno, vemos el perfil XZ (lateral)
        vertices = mesh.vertices
        
        # Rotar según ángulos de vista
        ry = math.radians(view_angle[0])
        rx = math.radians(view_angle[1])
        rz = math.radians(view_angle[2])
        
        # Matriz de rotación X
        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(rx), -np.sin(rx)],
            [0, np.sin(rx), np.cos(rx)]
        ])
        
        # Matriz de rotación Y
        Ry = np.array([
            [np.cos(ry), 0, np.sin(ry)],
            [0, 1, 0],
            [-np.sin(ry), 0, np.cos(ry)]
        ])
        
        # Matriz de rotación Z
        Rz = np.array([
            [np.cos(rz), -np.sin(rz), 0],
            [np.sin(rz), np.cos(rz), 0],
            [0, 0, 1]
        ])
        
        R = Rz @ Ry @ Rx
        vertices_rotated = vertices @ R.T
        
        # Proyección a 2D
        x_2d = vertices_rotated[:, 0]
        y_2d = vertices_rotated[:, 1]
        
        # Normalizar a rango de imagen
        x_min, x_max = x_2d.min(), x_2d.max()
        y_min, y_max = y_2d.min(), y_2d.max()
        
        range_x = x_max - x_min if x_max > x_min else 1
        range_y = y_max - y_min if y_max > y_min else 1
        
        # Escalar
        scale = min(image_size[0] / range_x, image_size[1] / range_y) * 0.9
        
        x_px = (x_2d - x_min) * scale + image_size[0] * 0.05
        y_px = (y_2d - y_min) * scale + image_size[1] * 0.05
        
        # Crear imagen
        img = np.full((image_size[1], image_size[0]), 255, dtype=np.uint8)
        
        # Dibujar caras (relleno)
        for face in mesh.faces:
            pts = np.array([
                [x_px[face[0]], y_px[face[0]]],
                [x_px[face[1]], y_px[face[1]]],
                [x_px[face[2]], y_px[face[2]]]
            ], dtype=np.int32)
            
            cv2.drawContours(img, [pts], 0, 200, -1)
        
        # Dibujar aristas
        for edge in mesh.edges:
            pt1 = (int(x_px[edge[0]]), int(y_px[edge[0]]))
            pt2 = (int(x_px[edge[1]]), int(y_px[edge[1]]))
            cv2.line(img, pt1, pt2, 0, 2)
        
        # Añadir ruido
        noise = np.random.normal(0, 2, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        cv2.imwrite(output_path, img)
        return img
        
    except Exception as e:
        print(f"❌ Error renderizando: {e}")
        return None


# ============================
# GENERADORES DE PIEZAS 3D
# ============================

def generate_simple_cylinder_3d(i):
    """Cilindro simple."""
    diameter_mm = random.uniform(50, 100)
    length_mm = random.uniform(80, 150)
    
    mesh = create_cylinder_mesh(diameter_mm, length_mm)
    
    img_path = os.path.join(IMG_DIR, f"{i:03d}_simple_cylinder.png")
    ann_path = os.path.join(ANN_DIR, f"{i:03d}_simple_cylinder.json")
    stl_path = os.path.join(STL_DIR, f"{i:03d}_simple_cylinder.stl")
    
    mesh.export(stl_path)
    render_mesh_to_image(mesh, img_path, view_angle=(45, 25, random.uniform(-10, 10)))
    
    ann = {
        'image_id': os.path.basename(img_path),
        'part_type': 'simple_cylinder',
        'diameter_mm': round(diameter_mm, 2),
        'length_mm': round(length_mm, 2),
        'stl_file': os.path.basename(stl_path)
    }
    with open(ann_path, 'w') as f:
        json.dump(ann, f, indent=2)
    
    return img_path


def generate_stepped_cylinder_3d(i):
    """Cilindro escalonado."""
    d1_mm = random.uniform(70, 100)
    d2_mm = random.uniform(40, 70)
    l1_mm = random.uniform(50, 80)
    l2_mm = random.uniform(50, 80)
    
    mesh = create_stepped_cylinder_mesh(d1_mm, d2_mm, l1_mm, l2_mm)
    
    img_path = os.path.join(IMG_DIR, f"{i:03d}_stepped_cylinder.png")
    ann_path = os.path.join(ANN_DIR, f"{i:03d}_stepped_cylinder.json")
    stl_path = os.path.join(STL_DIR, f"{i:03d}_stepped_cylinder.stl")
    
    mesh.export(stl_path)
    render_mesh_to_image(mesh, img_path, view_angle=(45, 25, random.uniform(-10, 10)))
    
    ann = {
        'image_id': os.path.basename(img_path),
        'part_type': 'stepped_cylinder',
        'd1_mm': round(d1_mm, 2),
        'd2_mm': round(d2_mm, 2),
        'l1_mm': round(l1_mm, 2),
        'l2_mm': round(l2_mm, 2),
        'stl_file': os.path.basename(stl_path)
    }
    with open(ann_path, 'w') as f:
        json.dump(ann, f, indent=2)
    
    return img_path


def generate_tapered_cylinder_3d(i):
    """Cilindro cónico."""
    d1_mm = random.uniform(70, 100)
    d2_mm = random.uniform(30, 60)
    length_mm = random.uniform(80, 150)
    
    mesh = create_tapered_cylinder_mesh(d1_mm, d2_mm, length_mm)
    
    img_path = os.path.join(IMG_DIR, f"{i:03d}_tapered_cylinder.png")
    ann_path = os.path.join(ANN_DIR, f"{i:03d}_tapered_cylinder.json")
    stl_path = os.path.join(STL_DIR, f"{i:03d}_tapered_cylinder.stl")
    
    mesh.export(stl_path)
    render_mesh_to_image(mesh, img_path, view_angle=(45, 25, random.uniform(-10, 10)))
    
    ann = {
        'image_id': os.path.basename(img_path),
        'part_type': 'tapered_cylinder',
        'd1_mm': round(d1_mm, 2),
        'd2_mm': round(d2_mm, 2),
        'length_mm': round(length_mm, 2),
        'stl_file': os.path.basename(stl_path)
    }
    with open(ann_path, 'w') as f:
        json.dump(ann, f, indent=2)
    
    return img_path


def generate_hollow_cylinder_3d(i):
    """Cilindro hueco."""
    outer_d_mm = random.uniform(70, 100)
    inner_d_mm = random.uniform(30, 60)
    length_mm = random.uniform(80, 150)
    
    mesh = create_hollow_cylinder_mesh(outer_d_mm, inner_d_mm, length_mm)
    
    img_path = os.path.join(IMG_DIR, f"{i:03d}_hollow_cylinder.png")
    ann_path = os.path.join(ANN_DIR, f"{i:03d}_hollow_cylinder.json")
    stl_path = os.path.join(STL_DIR, f"{i:03d}_hollow_cylinder.stl")
    
    mesh.export(stl_path)
    render_mesh_to_image(mesh, img_path, view_angle=(45, 25, random.uniform(-10, 10)))
    
    ann = {
        'image_id': os.path.basename(img_path),
        'part_type': 'hollow_cylinder',
        'outer_diameter_mm': round(outer_d_mm, 2),
        'inner_diameter_mm': round(inner_d_mm, 2),
        'length_mm': round(length_mm, 2),
        'stl_file': os.path.basename(stl_path)
    }
    with open(ann_path, 'w') as f:
        json.dump(ann, f, indent=2)
    
    return img_path


# ============================
# GENERAR DATASET
# ============================

def generate_3d_lathe_dataset(n=20):
    """
    Genera un dataset de piezas de torno 3D.
    """
    if not TRIMESH_AVAILABLE:
        print("❌ Error: trimesh no está instalado.")
        print("   Instala con: pip install trimesh numpy-stl pyassimp")
        return
    
    generators = [
        generate_simple_cylinder_3d,
        generate_stepped_cylinder_3d,
        generate_tapered_cylinder_3d,
        generate_hollow_cylinder_3d,
    ]
    
    for i in range(n):
        gen = random.choice(generators)
        try:
            img_path = gen(i)
            print(f"✓ Generated 3D: {img_path}")
        except Exception as e:
            print(f"❌ Error generando pieza {i}: {e}")


# ============================
# MAIN
# ============================

if __name__ == "__main__":
    if not TRIMESH_AVAILABLE:
        print("\n" + "="*60)
        print("⚠️  TRIMESH NO INSTALADO")
        print("="*60)
        print("Para generar modelos 3D, instala trimesh:")
        print("  pip install trimesh numpy-stl pyassimp")
        print("="*60 + "\n")
    else:
        print("Generando dataset de piezas de torno 3D realistas...")
        generate_3d_lathe_dataset(20)
        print(f"✓ Dataset 3D completado en {OUT_DIR}/")
        print(f"  - Imágenes: {IMG_DIR}/")
        print(f"  - Anotaciones: {ANN_DIR}/")
        print(f"  - Modelos STL: {STL_DIR}/")
