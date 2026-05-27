import cv2
import numpy as np
from FPS import *

# Load class labels
classesFile = "Weights/coco.names"
classes = None
with open(classesFile, 'rt') as f:
    classes = f.read().rstrip('\n').split('\n')

# Load the pre-trained YOLOv3 model
modelConfiguration = "Weights/yolov3.cfg"
modelWeights = "Weights/yolov3.weights"
net = cv2.dnn.readNetFromDarknet(modelConfiguration, modelWeights)

# Set preferable backend and target (CPU or GPU)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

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

# Function to draw bounding box and label
def drawPred(classID, confidence, left, top, right, bottom, frame):
    cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
    label = f'{classes[classID]}: {confidence:.2f}'
    labelSize, baseLine = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    top = max(top, labelSize[1])
    cv2.rectangle(frame, (left, top - labelSize[1]), (left + labelSize[0], top + baseLine), (0, 255, 0), cv2.FILLED)
    cv2.putText(frame, label, (left, top), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

# Open camera
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    # Read frame from camera
    ret, frame = cap.read()

    # Create a blob from the input frame and perform a forward pass
    blob = cv2.dnn.blobFromImage(frame, 1/255, (608, 608), swapRB=True, crop=False)
    net.setInput(blob)
    outs = net.forward(getOutputsNames(net))

    # Post-process the detections
    postprocess(frame, outs)
    Fps(frame)
    # Show the frame
    cv2.imshow("YOLOv3", frame)

    # Break loop if 'q' is pressed
    if cv2.waitKey(1) == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
