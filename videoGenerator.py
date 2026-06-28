import cv2
from ultralytics import YOLO
import numpy as np

SKELETON = [(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),
            (11,13),(13,15),(12,14),(14,16),(0,1),(0,2),(1,3),(2,4),(0,5),(0,6)]

def pt(kp):
    return tuple(kp.astype(int))

cap = cv2.VideoCapture("videos/clip01.mp4")
jointModel = YOLO("yolo26s-pose.pt")
racketModel = YOLO("models/train-model02/weights/best.pt")
out = cv2.VideoWriter("skeleton.mp4",
                      cv2.VideoWriter_fourcc(*"mp4v"),
                      cap.get(cv2.CAP_PROP_FPS),                          
                      (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
while True:
    ret, frame = cap.read()
    if not ret:
        break
    canvas = np.zeros_like(frame)
    jointResult = jointModel(frame, verbose=False)[0]
    if jointResult.keypoints is not None and len(jointResult.keypoints.xy) > 0:
        joints = jointResult.keypoints.xy[0].cpu().numpy()
        for (a,b) in SKELETON:
            cv2.line(canvas, pt(joints[a]), pt(joints[b]), (0,255,0), 2)
    racketResult = racketModel(frame, verbose=False)[0]
    if racketResult.keypoints is not None and len(racketResult.keypoints.xy) > 0:
        racketPts = racketResult.keypoints.xy[0].cpu().numpy()
        cv2.line(canvas, pt(racketPts[0]), pt(racketPts[1]), (0,0,255), 2)
    out.write(canvas)
out.release()
cap.release()