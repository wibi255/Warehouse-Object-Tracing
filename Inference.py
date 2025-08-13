import cv2
from ultralytics import YOLO

def main():
    # Load model custom
    model = YOLO(r'D:\AI\Computer Vision\Product Count\best_model.pt')
    print("Class Names:", model.names)

    # Setup video input
    video_path = r'D:\AI\Computer Vision\Product Count\LoadingVideo.mp4'
    cap = cv2.VideoCapture(video_path)
    
    # Konfigurasi tampilan
    TARGET_WIDTH = 900  # Lebar window yang diinginkan
    TARGET_HEIGHT = 600  # Tinggi window yang diinginkan
    
    # Konfigurasi garis horizontal
    LINE_POSITION = 300
    LINE_SPEED = 10
    counted_ids = set()
    total_products = 0
    
    # Warna khusus untuk product
    class_colors = {
        1: (0, 255, 0)  # Hijau untuk product
    }

    # Buat window resizeable
    cv2.namedWindow('Product Counter', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Product Counter', TARGET_WIDTH, TARGET_HEIGHT)
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # Tracking khusus product (class 1)
        results = model.track(
            frame,
            persist=True,
            classes=[1],
            conf=0.90,
            iou=0.5,
            verbose=False
        )
        
        # Kontrol keyboard
        key = cv2.waitKey(1) & 0xFF
        if key == ord('w'):
            LINE_POSITION = max(0, LINE_POSITION - LINE_SPEED)
        elif key == ord('s'):
            LINE_POSITION = min(frame.shape[0], LINE_POSITION + LINE_SPEED)
        elif key == ord('q'):
            break
        
        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.cpu().numpy().astype(int)
            class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
            
            for box, obj_id, cls_id in zip(boxes, ids, class_ids):
                y_center = int((box[1] + box[3]) // 2)
                
                if y_center < LINE_POSITION and obj_id not in counted_ids:
                    counted_ids.add(obj_id)
                    total_products += 1
                    print(f"Product Count: {total_products} - ID: {obj_id}")

                color = class_colors.get(cls_id, (0, 255, 0))
                cv2.rectangle(frame, 
                            (int(box[0]), int(box[1])), 
                            (int(box[2]), int(box[3])), 
                            color, 2)
                cv2.circle(frame, (int((box[0]+box[2])//2), y_center), 5, (0,0,255), -1)

        # Gambar overlay
        cv2.line(frame, 
                (0, LINE_POSITION), 
                (frame.shape[1], LINE_POSITION), 
                (0, 0, 255), 3)
        
        cv2.putText(frame,
                  f'Line Position: {LINE_POSITION}',
                  (20, frame.shape[0]-30),
                  cv2.FONT_HERSHEY_SIMPLEX,
                  0.7, (0, 0, 255), 2)
        
        cv2.putText(frame,
                  f'TOTAL PRODUCTS: {total_products}',
                  (20, 50),
                  cv2.FONT_HERSHEY_SIMPLEX,
                  1, (0, 255, 0), 2)

        # Resize frame ke ukuran yang lebih kecil
        resized_frame = cv2.resize(frame, (TARGET_WIDTH, TARGET_HEIGHT))
        cv2.imshow('Product Counter', resized_frame)

    cap.release()
    cv2.destroyAllWindows()
    print(f"Final Product Count: {total_products}")

if __name__ == '__main__':
    main()