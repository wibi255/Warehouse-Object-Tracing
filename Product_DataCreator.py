import cv2
import os

def extract_frames(video_path, output_folder, num_frames):
    # Membuat folder output jika belum ada
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Membuka video
    video_capture = cv2.VideoCapture(video_path)
    
    # Periksa apakah video berhasil dibuka
    if not video_capture.isOpened():
        print(f"Error: Tidak dapat membuka video {video_path}")
        return

    total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(1, total_frames // num_frames)  # Interval pengambilan frame

    print(f"Total frame dalam video: {total_frames}")
    print(f"Interval pengambilan frame: {frame_interval}")

    frame_count = 0
    extracted_count = 0

    while video_capture.isOpened() and extracted_count < num_frames:
        ret, frame = video_capture.read()

        if not ret:
            break

        # Simpan frame jika berada pada interval yang tepat
        if frame_count % frame_interval == 0:
            frame_filename = os.path.join(output_folder, f"{extracted_count}.jpg")
            cv2.imwrite(frame_filename, frame)
            extracted_count += 1

        frame_count += 1

    video_capture.release()
    print(f"Berhasil mengekstrak {extracted_count} frame ke folder {output_folder}")

# Contoh penggunaan
video_path = "D:\AI\Computer Vision\Product Count\LoadingVideo.mp4"  # Ganti dengan path video Anda
output_folder = "DataGambar"  # Ganti dengan nama folder output
num_frames = 50

extract_frames(video_path, output_folder, num_frames)