# \# Hackathon YOLO Project

### 

### \## Description

This project implements object detection using YOLO (You Only Look Once) models. It can detect multiple objects in images or videos using Python, OpenCV, and PyTorch. The project includes scripts for training, prediction, and visualization.



### \## Features

\- Detect objects in images and videos

\- Train YOLO model on a custom dataset

\- Visualize detection results

\- Easy to configure with `yolo\_params.yaml` and `classes.txt`



### \## Installation with Anaconda



1\. Clone the repository:

```bash

git clone https://github.com/siddeshds200547-spec/Hackathon-YOLO-Project.git



cd Hackathon-YOLO-Project

conda create -n yolo-env python=3.10 -y

conda activate yolo-env

conda install numpy opencv-python matplotlib -y

pip install torch torchvision

python train.py --config yolo\_params.yaml --classes classes.txt

python predict.py --weights yolov8s.pt --source test\_images/ --classes classes.txt

python visualize.py --input output/ --save results/

### 

### File Structure



* train.py, predict.py, visualize.py — main scripts



* yolov8s.pt — pretrained YOLO model weights



* yolo\_params.yaml — configuration file for training/inference



* classes.txt — list of object classes



* test\_images/ — sample images for testing



### Contributing



Contributions are welcome! Open issues or submit pull requests to improve the project.

