import cv2
import numpy as np
from FPS import *
import os


# Initialize the parameters
Accuracy = 320               # Low-320    Medium-416   High-608
Confidence = 10
nmsThreshold = 0.4   #Non-maximum suppression threshold
inpWidth = Accuracy       #Width of network's input image      #increasing These Parameters Increases Accuracy But More Computation Usage
inpHeight = Accuracy      #Height of network's input image     +
confThreshold = Confidence/100  #Confidence threshold

# Functions !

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
    filledLength = int(length * iteration // total)
    bar = fill * filledLength + '-' * (length - filledLength)
    print(f'\r{prefix} |{bar}| {percent}% {suffix}', end = printEnd)
    # Print New Line on Complete
    if iteration == total:
        print()

def drawRec(Color, left, top, right, bottom, label):
    # Draw a bounding box.
    cv2.rectangle(frame, (left, top), (right, bottom), Color, 1)

    # Display the label at the top of the bounding box
    labelSize, baseLine = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 1)
    top = max(top, labelSize[1])
    cv2.rectangle(frame, (left, top - round(1.5 * labelSize[1])), (left + round(1.5 * labelSize[0]), top + baseLine),
                  Color, cv2.FILLED)  # , cv2.FILLED
    cv2.putText(frame, f'{label}', (left, top - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0, 0), 1)

# Draw the predicted bounding box
def drawPred(classId, conf, left, top, right, bottom):
    label = '%.2f' % conf
    label = int(float(label) * 100)
    label = (str(label) + '%')

    # Get the label for the class name and its confidence
    if classes:
        assert (classId < len(classes))
        label = '%s:%s' % (classes[classId], label)
        # print(label)

    if classes[classId] == 'person':
        drawRec((0,255,0), left, top, right, bottom, label)
    elif classes[classId] == 'bicycle':
        drawRec((0,255,255), left, top, right, bottom, label)
    elif classes[classId] == 'car':
        drawRec((255,255,255), left, top, right, bottom, label)
    elif classes[classId] == 'motorbike':
        drawRec((108,70,157), left, top, right, bottom, label)
    elif classes[classId] == 'bus':
        drawRec((157,70,108), left, top, right, bottom, label)
    elif classes[classId] == 'tvmonitor':
        drawRec((255,115,255), left, top, right, bottom, label)
    elif classes[classId] == 'book':
        drawRec((205,98,25), left, top, right, bottom, label)
    elif classes[classId] == 'chair':
        drawRec((25,8,255), left, top, right, bottom, label)
    elif classes[classId] == 'cell phone':
        drawRec((50,205,5), left, top, right, bottom, label)
    else:
        drawRec((94, 155, 255), left, top, right, bottom, label)






# Get the names of the output layers
def getOutputsNames(net):
    # Get the names of all the layers in the network
    layersNames = net.getLayerNames()
    # Get the names of the output layers, i.e. the layers with unconnected outputs
    output_layers = net.getUnconnectedOutLayersNames()
    # return [layersNames[i - 1] for i in net.getUnconnectedOutLayers()]
    return output_layers
# Remove the bounding boxes with low confidence using non-maxima suppression
def postprocess(frame, outs):
    frameHeight = frame.shape[0]
    frameWidth = frame.shape[1]

    # Scan through all the bounding boxes output from the network and keep only the
    # ones with high confidence scores. Assign the box's class label as the class with the highest score.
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

    # Perform non maximum suppression to eliminate redundant overlapping boxes with
    # lower confidences.
    indices = cv2.dnn.NMSBoxes(boxes, confidences, confThreshold, nmsThreshold)
    for i in indices:
        i = int (i)
        box = boxes[i]
        left = box[0]
        top = box[1]
        width = box[2]
        height = box[3]
        drawPred(classIds[i], confidences[i], left, top, left + width, top + height)







# Main()

# Load names of classes
classesFile = "Weights/Coco.names";
classes = True
with open(classesFile, 'rt') as f:
    classes = f.read().rstrip('\n').split('\n')

# Give the configuration and weight files for the model and load the network using them.
modelConfiguration = "Weights/YoloV3.cfg";
modelWeights = "Weights/YoloV3.weights";
net = cv2.dnn.readNetFromDarknet(modelConfiguration, modelWeights)

# Cpu Based 
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)


# GPU Based
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)


# Read Camera
width = 1920
height = 1080
ResizeFrame = 2


cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) # "Videos/Test.mp4" ,   0, cv2.CAP_DSHOW
cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

TotalFrames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
Counter = 0



# Saving Results
Size = (int(width / ResizeFrame), int(height / ResizeFrame))
Result = cv2.VideoWriter('Results/Result.avi',
                         cv2.VideoWriter_fourcc(*'MJPG'),
                         15, Size)

# Frame Processing
while cv2.waitKey(1) < 0:

    # get frame from the video
    hasFrame, frame = cap.read()
    frame = cv2.resize(frame, (int(width / ResizeFrame), int(height / ResizeFrame)),
                     interpolation=cv2.INTER_AREA)
    # Create a 4D blob from a frame.
    blob = cv2.dnn.blobFromImage(frame, 1 / 255, (inpWidth, inpHeight), [0, 0, 0], 1, crop=False)
    # Sets the input to the network
    net.setInput(blob)
    # Runs the forward pass to get output of the output layers
    outs = net.forward(getOutputsNames(net))
    # Remove the bounding boxes with low confidence
    postprocess(frame, outs)
    Counter += 1


    Fps(frame)
    cv2.imshow('Result', frame)
    Result.write(frame)
    print('%.1f'%(Counter/TotalFrames*100))
    l = '%.1f'%(Counter/TotalFrames*100)

    printProgressBar(Counter, TotalFrames, prefix='Progress:', suffix='Complete', length=100)





Result.release()
cap.release()
cv2.destroyAllWindows()






















