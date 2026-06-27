import cv2
from hand_detection import (
    create_handler, 
    draw_landmarks_on_image, 
    hands_detection, 
    get_index_coord
)
import mediapipe as mp
import numpy as np
import time

def run():
    handler = create_handler()
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Échec de l'ouverture de la caméra avec OpenCV.")
        return
    
    frame_idx = 0

    while True:
        ret, frame = cap.read()

        frame = cv2.flip(frame, 1)

        if not ret:
            print("Erreur : Impossible de capturer une image.")
            break

        detection_result = hands_detection(frame, handler)

        list_coord_index = get_index_coord(detection_result, frame)

        mask = np.zeros((frame.shape[:2]), dtype=np.uint8)

        for index_1, index_2 in zip(list_coord_index, list_coord_index[1:]):
            cv2.rectangle(
                mask, 
                (index_1["x"], index_1["y"]), 
                (index_2["x"], index_2["y"]),
                255, 
                -1
            )
        
        neg_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, neg_frame = cv2.threshold(neg_frame, 125, 255, cv2.THRESH_BINARY)
        neg_frame = cv2.cvtColor(neg_frame, cv2.COLOR_GRAY2BGR)

        inside = cv2.bitwise_and(neg_frame, neg_frame, mask=mask)
        outside = cv2.bitwise_and(frame, frame, mask=cv2.bitwise_not(mask))
        result_frame = cv2.add(inside, outside)
        
        result_frame = draw_landmarks_on_image(result_frame, detection_result)

        cv2.imshow("Webcam Test", result_frame)
        if cv2.waitKey(1) == 27: 
            break  # esc to quit
        
        frame_idx += 1


    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run()