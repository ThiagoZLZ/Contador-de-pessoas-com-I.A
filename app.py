from ultralytics import YOLO
import cv2

def main():
    model = YOLO("yolov8n.pt")

    cap = cv2.VideoCapture("videos/onibus.mp4")

    frame_id = 0
    track_memory = {}

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        if frame_id % 2 != 0:
            continue

        frame = cv2.resize(frame, (1080, 720))

        results = model.track(
            frame,
            persist=True,
            tracker="botsort.yaml",
            classes=[0],
            conf=0.2,
            verbose=False
        )

        if results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                track_id = int(box.id) if box.id is not None else None
                if track_id is None:
                    continue

                # 🔥 mantém memória do ID
                track_memory[track_id] = 0

                # caixa azul
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

                cv2.putText(
                    frame,
                    f"ID {track_id}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 0),
                    2
                )

        # 🔥 envelhece IDs (mantém viva memória temporária)
        for k in list(track_memory.keys()):
            track_memory[k] += 1
            if track_memory[k] > 60:  # ~2 segundos
                del track_memory[k]

        cv2.imshow("Bus Tracking Stable", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()