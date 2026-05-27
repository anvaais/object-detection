import cv2
import time
font = cv2.FONT_HERSHEY_SIMPLEX
bottomLeftCornerOfText = (5,15)
fontScale = 0.5
fontColor = (0,255,0)
lineType = 1

prev_frame_time = 0
new_frame_time = 0
frames = 0
Count = 0
Threshold = 8

def Fps(Video):
    global new_frame_time
    global prev_frame_time
    global fps
    global Count
    global Threshold
    global frames

    new_frame_time = time.time()
    fps = 1 / (new_frame_time - prev_frame_time)
    prev_frame_time = new_frame_time
    Count += 1
    if Count == Threshold:
        Count = 0
        frames = fps
    cv2.putText(Video, f"{round(frames, 1)}",
                bottomLeftCornerOfText,
                font,
                fontScale,
                fontColor,
                lineType)
    time.sleep(0.000000001)

prev_frame_time1 = 0
new_frame_time1 = 0
frames1 = 0
Count1 = 0
Threshold1 = 10

def Cycle():
    global new_frame_time1
    global prev_frame_time1
    global fps1
    global Count1
    global Threshold1
    global frames1

    new_frame_time1 = time.time()
    fps1 = 1 / (new_frame_time1 - prev_frame_time1)
    prev_frame_time1 = new_frame_time1
    Count1 += 1
    if Count1 == Threshold1:
        Count1 = 0
        frames1 = fps1
    time.sleep(0.00000001)