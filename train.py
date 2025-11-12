import cv2 as cv
import os
import numpy as np

faces = []
labels = []
dataset_path = 'dataset'
label_mapping = {}
current_label = 0
for f in os.listdir(dataset_path):
    person_folder_path = os.path.join(dataset_path, f)

    if os.path.isdir(person_folder_path):
        if f not in labels:
            label_mapping[f] = current_label
            current_label += 1
        for image_file in os.listdir(person_folder_path):
            if image_file.lower().endswith(('.pgm', '.jpg', '.jpeg', '.png')):
                image_path = os.path.join(person_folder_path, image_file)
                img = cv.imread(image_path, cv.IMREAD_GRAYSCALE)
                if img is not None:
                    faces.append(img)
                    labels.append(label_mapping[f])
                else:
                    print(f"无法读取图像: {image_path}")
if len(faces) >0 :
    os.makedirs('trainer', exist_ok=True)
    recognize = cv.face.LBPHFaceRecognizer().create()
    recognize.train(faces,np.array(labels, dtype=np.int32))
    recognize.write('trainer\\train.yml')
    print('人脸数据训练完成')

else:
    print('无人脸图片')

