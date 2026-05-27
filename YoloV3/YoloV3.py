import cv2
import numpy as np
from FPS import *
import threading
import time
import os

Accuracy = 320               # Low-320    Medium-416   High-608
Confidence = 50
nmsThreshold = 0.5 
inpWidth = Accuracy      
inpHeight = Accuracy      
confThreshold = Confidence/100  
ClassSwitch = 0
Class = ['person', 'chair']

def printProgressBar (iteration, total, prefix = '', suffix = '', decimals = 1, length = 100, fill = '█', printEnd = "\r"):
    """
    Call in a loop to create terminal progress bar
    @params:
        iteration   - Required  : current iteration (Int)
        total       - Required  : total iterations (Int)
        prefix      - Optional  : prefix string (Str)
        suffix      - Optional  : suffix string (Str)
        decimals    - Optional  : positive number of decimals in percent complete (Int)
        length      - Optional  : character length of bar (Int)
        fill        - Optional  : bar fill character (Str)
        printEnd    - Optional  : end character (e.g. "\r", "\r\n") (Str)
    """
    percent = ("{0:." + str(decimals) + "f}").format(100 * (iteration / float(total)))
    filledLength = int(length * float(iteration) / total)  # Ensure float division
    bar = fill * filledLength + '-' * (length - filledLength)
    print(f'\r{prefix} |{bar}| {percent}% {suffix}', end=printEnd)
    if iteration == total:
        print()

def drawRec(Color, left, top, right, bottom, label, frame):
    cv2.rectangle(frame, (left, top), (right, bottom), Color, 1)
    labelSize, baseLine = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 1)
    top = max(top, labelSize[1])
    cv2.rectangle(frame, (left, top - round(1.5 * labelSize[1])), (left + round(1.5 * labelSize[0]), top + baseLine),
                  Color, cv2.FILLED) 
    cv2.putText(frame, f'{label}', (left, top - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0, 0), 1)

def drawPred(classId, conf, left, top, right, bottom, Aframe):
    label = '%.2f' % conf
    label = int(float(label) * 100)
    label = (str(label) + '%')
    assert (classId < len(classes))
    label = '%s:%s' % (classes[classId], label)
    if ClassSwitch:
        if classes[classId] in Class:
            if classes[classId] == 'person':
                drawRec((0, 255, 0), left, top, right, bottom, label, Aframe)
            elif classes[classId] == 'bicycle':
                drawRec((0, 255, 255), left, top, right, bottom, label, Aframe)
            elif classes[classId] == 'car':
                drawRec((255, 255, 255), left, top, right, bottom, label, Aframe)
            elif classes[classId] == 'motorbike':
                drawRec((108, 70, 157), left, top, right, bottom, label, Aframe)
            elif classes[classId] == 'bus':
                drawRec((157, 70, 108), left, top, right, bottom, label, Aframe)
            elif classes[classId] == 'tvmonitor':
                drawRec((255, 115, 255), left, top, right, bottom, label, Aframe)
            elif classes[classId] == 'book':
                drawRec((205, 98, 25), left, top, right, bottom, label, Aframe)
            elif classes[classId] == 'chair':
                drawRec((25, 8, 255), left, top, right, bottom, label, Aframe)
            elif classes[classId] == 'cell phone':
                drawRec((50, 205, 5), left, top, right, bottom, label, Aframe)
    else:
        drawRec((94, 155, 255), left, top, right, bottom, label, Aframe)

    






def getOutputsNames(net):
    layersNames = net.getLayerNames()
    return [layersNames[i - 1] for i in net.getUnconnectedOutLayers()]

def postprocess(frame, outs):
    frameHeight = frame.shape[0]
    frameWidth = frame.shape[1]
    classIds = []
    confidences = []
    boxes = []
    for out in outs:
        for detection in out:
            scores = detection[5:]
            classId = np.argmax(scores)
            confidence = scores[classId]
            if confidence > confThreshold:
                center_x = int(detection[0] * frameWidth)
                center_y = int(detection[1] * frameHeight)
                width = int(detection[2] * frameWidth)
                height = int(detection[3] * frameHeight)
                left = int(center_x - width / 2)
                top = int(center_y - height / 2)
                classIds.append(classId)
                confidences.append(float(confidence))
                boxes.append([left, top, width, height])
    indices = cv2.dnn.NMSBoxes(boxes, confidences, confThreshold, nmsThreshold)
    for i in indices:
        i = i
        box = boxes[i]
        left = box[0]
        top = box[1]
        width = box[2]
        height = box[3]
        drawPred(classIds[i], confidences[i], left, top, left + width, top + height, frame)


# Main()

# Resolve paths relative to this script's directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

classesFile = os.path.join(SCRIPT_DIR, "Weights", "Coco.names")
classes = True
with open(classesFile, 'rt') as f:
    classes = f.read().rstrip('\n').split('\n')

modelConfiguration = os.path.join(SCRIPT_DIR, "Weights", "YoloV3.cfg")
modelWeights = os.path.join(SCRIPT_DIR, "Weights", "YoloV3.weights")
net = cv2.dnn.readNetFromDarknet(modelConfiguration, modelWeights)

# Cpu Based 
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

# GPU Based
# net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
# net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)


# Read Camera
width = 1280
height = 720
ResizeFrame = 2

cap = cv2.VideoCapture(0) # "Videos/Test.mp4" ,   0, cv2.CAP_DSHOW

TotalFrames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
Size = (int(width / ResizeFrame), int(height / ResizeFrame))
Result = cv2.VideoWriter(os.path.join(SCRIPT_DIR, 'Results', 'Result.avi'),
                         cv2.VideoWriter_fourcc(*'MJPG'),
                         30, Size)






def Task1():
    global Counter, frame
    Counter = 0
    while cv2.waitKey(1) < 0:
        hasFrame, frame = cap.read()
        frame = cv2.resize(frame, (int(width / ResizeFrame), int(height / ResizeFrame)),
                         interpolation=cv2.INTER_AREA)
        blob = cv2.dnn.blobFromImage(frame, 1/255, (inpWidth, inpHeight), swapRB=True, crop=False)
        net.setInput(blob)
        outs = net.forward(getOutputsNames(net))
        postprocess(frame, outs)
        Counter += 1
        Fps(frame)
        cv2.imshow('Result', frame)
        try:
            Result.write(frame)
            print('%.1f'%(Counter/TotalFrames*100))
            l = '%.1f'%(Counter/TotalFrames*100)
            printProgressBar(Counter, TotalFrames, prefix='Progress:', suffix='Complete', length=100)
        except:
            pass
        


def Task2():
    pass
        


thread1 = threading.Thread(target=Task1)
thread2 = threading.Thread(target=Task2)

thread1.start()
thread2.start()


thread1.join()
thread2.join()



cap.release()
cv2.destroyAllWindows()

















