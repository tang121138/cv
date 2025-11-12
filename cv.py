import cv2
import numpy as np
import cv2 as cv
import os
from PIL import Image

def getImage(path):
    faces = []
    ids = []
# def face_detect(img):
#     gary = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
#     face_detect = cv.CascadeClassifier('haarcascade_frontalface_default.xml')
#     face = face_detect.detectMultiScale(gary, 1.1)
#     for x, y, w, h in face:
#         cv.rectangle(img, (x, y), (x + w, y + h), color=(0, 0, 255), thickness=2)
#         img_copied = img[y:y + h, x:x + w]
#         img_resized = cv.resize(img_copied, dsize=(200))
#     cv.imshow('result',img)

path = '.dataset/'
cmp = cv.VideoCapture(0)
cpunt = 5
if cmp.isOpened() == True:
    print('摄像头打开成功')
    count = 0
    while count < 5:

        flag,flame = cmp.read()
        if flag:
            count += 1
            print('已抓取第',count,"图片")
            num = 0
            face_detect = cv.CascadeClassifier('haarcascade_frontalface_default.xml')
            gary = cv.cvtColor(flame, cv.COLOR_BGR2GRAY)
            face = face_detect.detectMultiScale(gary, 1.1)
            for (x, y, w, h) in face:
                cv.rectangle(flame, (x, y), (x + w, y + h), color=(0, 0, 255), thickness=2)
                img_copied = flame[y:y + h, x:x + w]
                img_resized = cv.resize(img_copied, dsize=(200,200))

                num += 1
                cv2.imwrite('dataset\\faces\\myface_%02d_%02d.jpg'%(count,num),img_resized)

                cv.rectangle(flame, (x, y), (x + w, y + h), color=(0, 0, 255), thickness=2)
            cv.imshow('result',flame)

            cv.waitKey(2000)
            # face_detect(flame)

        else:
            continue

    # face_detect(flame)
    # if ord('q') == cv.waitKey(1):
    #     break
cmp.release()

cv.destroyAllWindows()
