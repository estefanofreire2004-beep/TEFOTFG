# TEFOTFG
Here you can find all the files of Estefano Freire's final work, find several codes to analyze images and transform them into G-Code
tfg-image-to-gcode-kimla/
├── src/
│   ├── generate_dataset_2d_lathe.py
│   ├── generate_dataset_3d_lathe.py
│   └── analyze_image_milling_kimla.py
├── dataset/
│   ├── 2d_samples/        ← imágenes del dataset 2D (una por tipo)
│   └── 3d_samples/        ← imágenes del dataset 3D (una por tipo)
├── gcode/
│   └── ejemplo_2_para_kimla_milling.gcode
├── results/
│   ├── input_contour.png          ← imagen verde analizada
│   ├── machining_process.jpg      ← KIMLA cortando
│   └── final_part.jpg             ← pieza física resultado
└── README.md              ← descripción del proyecto