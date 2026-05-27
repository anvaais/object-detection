import cv2
import numpy as np
from FPS import *


Accuracy = 416               # Low-320    Medium-416   High-608
Confidence = 50
nmsThreshold = 0.1 
inpWidth = Accuracy      
inpHeight = Accuracy      
confThreshold = Confidence/100  
ClassSwitch = 1
Class = ['person', 'chair']




# Load class labels
classesFile = "Weights/coco.names"
classes = None
with open(classesFile, 'rt') as f:
    classes = f.read().rstrip('\n').split('\n')

# Load the pre-trained YOLOv3 model
modelConfiguration = "Weights/yolov3.cfg"
modelWeights = "Weights/yolov3.weights"
net = cv2.dnn.readNetFromDarknet(modelConfiguration, modelWeights)

# GPU Based
# Set preferable backend and target (CPU or GPU)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

# Cpu Based 
# net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
# net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

# Parameters
confThreshold = 0.5
nmsThreshold = 0.4

# Function to get the output layer names in the network
def getOutputsNames(net):
    layerNames = net.getLayerNames()
    return [layerNames[i - 1] for i in net.getUnconnectedOutLayers()]

# Function to post-process the detections
def postprocess(frame, outs):
    frameHeight, frameWidth, _ = frame.shape
    classIDs = []
    confidences = []
    boxes = []
    for out in outs:
        for detection in out:
            scores = detection[5:]
            classID = np.argmax(scores)
            confidence = scores[classID]
            if confidence > confThreshold:
                centerX = int(detection[0] * frameWidth)
                centerY = int(detection[1] * frameHeight)
                width = int(detection[2] * frameWidth)
                height = int(detection[3] * frameHeight)
                left = int(centerX - width / 2)
                top = int(centerY - height / 2)
                classIDs.append(classID)
                confidences.append(float(confidence))
                boxes.append([left, top, width, height])

    indices = cv2.dnn.NMSBoxes(boxes, confidences, confThreshold, nmsThreshold)
    for i in indices:
        i = i
        box = boxes[i]
        left, top, width, height = box
        drawPred(classIDs[i], confidences[i], left, top, left + width, top + height, frame)



def drawRec(Color, left, top, right, bottom, label):
    cv2.rectangle(frame, (left, top), (right, bottom), Color, 1)
    labelSize, baseLine = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 1)
    top = max(top, labelSize[1])
    cv2.rectangle(frame, (left, top - round(1.5 * labelSize[1])), (left + round(1.5 * labelSize[0]), top + baseLine),
                  Color, cv2.FILLED) 
    cv2.putText(frame, f'{label}', (left, top - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0, 0), 1)



# Function to draw bounding box and label
def drawPred(classId, conf, left, top, right, bottom, frame):
    label = '%.2f' % conf
    label = int(float(label) * 100)
    label = (str(label) + '%')
    assert (classId < len(classes))
    label = '%s:%s' % (classes[classId], label)
    if ClassSwitch:
        if classes[classId] in Class:
            if classes[classId] == 'person':
                drawRec((0, 255, 0), left, top, right, bottom, label)
            elif classes[classId] == 'bicycle':
                drawRec((0, 255, 255), left, top, right, bottom, label)
            elif classes[classId] == 'car':
                drawRec((255, 255, 255), left, top, right, bottom, label)
            elif classes[classId] == 'motorbike':
                drawRec((108, 70, 157), left, top, right, bottom, label)
            elif classes[classId] == 'bus':
                drawRec((157, 70, 108), left, top, right, bottom, label)
            elif classes[classId] == 'tvmonitor':
                drawRec((255, 115, 255), left, top, right, bottom, label)
            elif classes[classId] == 'book':
                drawRec((205, 98, 25), left, top, right, bottom, label)
            elif classes[classId] == 'chair':
                drawRec((25, 8, 255), left, top, right, bottom, label)
            elif classes[classId] == 'cell phone':
                drawRec((50, 205, 5), left, top, right, bottom, label)
    else:
        drawRec((94, 155, 255), left, top, right, bottom, label)





width = 1920
height = 1080
ResizeFrame = 2

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)


while cv2.waitKey(1) < 0:

    ret, frame = cap.read()
    blob = cv2.dnn.blobFromImage(frame, 1/255, (inpWidth, inpHeight), swapRB=True, crop=False)
    net.setInput(blob)
    outs = net.forward(getOutputsNames(net))
    postprocess(frame, outs)
    Fps(frame)
    cv2.imshow("YOLOv3", frame)




cap.release()
cv2.destroyAllWindows()
