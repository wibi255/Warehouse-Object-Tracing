from ultralytics import YOLO

# Path ke file model dan konfigurasi data
model_path = 'yolov8n.pt'  # Ganti dengan model YOLOv8 yang sesuai (yolov8n, yolov8s, yolov8m, dll.)
data_path = 'D:\AI\Computer Vision\Product Count\data.yaml'    # File konfigurasi data YAML Anda

# Inisialisasi model
model = YOLO(model_path)

# Latih model
model.train(
    data=data_path,    # Path ke file data YAML
    epochs=50,         # Jumlah epoch untuk pelatihan
    imgsz=640,         # Ukuran gambar (resolusi input)
    batch=16,          # Ukuran batch
    device=0           # Gunakan GPU (0) atau CPU (-1)
)

# Evaluasi model
results = model.val(
    data=data_path,    # Path ke file data YAML
    imgsz=640          # Ukuran gambar untuk evaluasi
)

# Print hasil evaluasi
print("\n--- Hasil Evaluasi ---")
print(results)
