from ultralytics import YOLO
import cv2

VIDEO_PATH = "videos/onibus.mp4"

# 🔲 ZONA DE ENTRADA (quadrado na porta)
ZONE_X1 = 750
ZONE_X2 = 800
ZONE_Y1 = 200
ZONE_Y2 = 600

# 📏 LINHA DE SAÍDA
PORTA_SAIDA_X = 750

MIN_MOVEMENT = 8


def in_zone(cx, cy):
    return ZONE_X1 <= cx <= ZONE_X2 and ZONE_Y1 <= cy <= ZONE_Y2


def main():
    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(VIDEO_PATH)

    prev_centers = {}

    inside_count = 5  # estado inicial do ônibus

    counted_in = set()
    counted_out = set()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (1080, 720))

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            conf=0.25,
            verbose=False
        )

        if results[0].boxes is not None:

            for box in results[0].boxes:

                if box.id is None:
                    continue

                track_id = int(box.id)

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

                if track_id in prev_centers:

                    px, py = prev_centers[track_id]

                    movement = abs(cx - px) + abs(cy - py)

                    # 🔥 ignora pessoas sentadas
                    if movement < MIN_MOVEMENT:
                        prev_centers[track_id] = (cx, cy)
                        continue

                    # =========================
                    # 🔵 ENTRADA (zona)
                    # direita → esquerda
                    # =========================
                    if in_zone(cx, cy):

                        if track_id not in counted_in and px > cx:
                            inside_count += 1
                            counted_in.add(track_id)
                            print("🔵 ENTROU | Total:", inside_count)

                    # =========================
                    # 🔴 SAÍDA (linha)
                    # esquerda → direita cruzando linha
                    # =========================
                    if track_id not in counted_out:
                        if px < PORTA_SAIDA_X <= cx:
                            inside_count -= 1
                            counted_out.add(track_id)
                            print("🔴 SAIU | Total:", inside_count)

                prev_centers[track_id] = (cx, cy)

        # UI
        cv2.rectangle(frame, (ZONE_X1, ZONE_Y1), (ZONE_X2, ZONE_Y2), (0, 255, 255), 2)

        cv2.line(frame, (PORTA_SAIDA_X, 0), (PORTA_SAIDA_X, 720), (0, 0, 255), 2)

        cv2.putText(frame, f"Pessoas: {inside_count}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Bus Counter", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()