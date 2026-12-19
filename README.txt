AI 375 | Computer Vision | Assignment 2
AI 375  /  VisDrone

Open the separately submitted Report.pdf for the five-page study, results/comparison.csv for test metrics, results/examples for full-resolution predictions and the separately submitted demo.mp4 for the camera demonstration. The executable Python scripts and captured outputs are the primary submission. AI375.ipynb is an optional self-contained Colab rerun.

DATA AND PREPROCESSING
Source https://github.com/VisDrone/VisDrone-Dataset
Archives https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-{train,val,test-dev}.zip
Pretrained model https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt
The data archives are downloaded as needed. The script sorts each official split and shuffles with seed 375. It skips the first 100 shuffled test-dev candidates to keep the exploratory pilot separate, checks hashes and names, clips boxes, and writes normalized YOLO labels. The final image list, hashes, annotations and ignored boxes are in results/manifest.json. The pilot used 160 train images and four epochs. It motivated a longer run. The final evaluation uses a disjoint test sample.
VisDrone original 1+2,3,4,10,9,6 correspond to COCO 0,1,2,3,5,7 respectively. Classes in order are person, bicycle, car, motorcycle, bus and truck. Vans, tricycles, covered tricycles, other and ignored annotations are excluded. Training omits these labels. During scoring, predictions with more than half their area in an ignored box are excluded unless overlapping a valid target at IoU >= 0.50. This is a six-class study, not official leaderboard scoring.

REPRODUCE FROM A CLEAN COPY
Use Python 3.12, curl, and an isolated environment. Original run used CPU PyTorch 2.8.0 and torchvision 0.23.0. See results/environment.json, args.yaml and results.csv. The scripts regenerate absolute paths. From the repository root run
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python src/train.py
python src/score.py
python src/figures.py
python src/report.py
The default run uses 240 training, 40 validation and 80 test-dev images at 448, batch 8, 12 epochs, AdamW and seed 375. The optional PROFILE=colab GPU run uses 1200/160/250 at 640, batch 16 and 12 epochs. Keep the profile consistent across commands. A new run replaces outputs, so use a new directory. Times and results may vary. The original per-image timers include preprocessing and postprocessing and exclude disk reads.
The inspected comparison panels are illustrative. Test scores use every image including frames with zero detections.

DEMO
python src/stream.py
This option requires ffmpeg on PATH and live HLS availability. The source is the Sport Arena Myslenice public parking camera at https://zima.sportarenamyslenice.pl/st/kamery . The script buffers live HLS segments, performs inference at source playback speed and overlays class, score, elapsed time and instantaneous model-call FPS. For readability the demo uses confidence 0.30. Test metrics use 0.10. See the separately submitted stream.json for source timing. The exact live scene will change.
Alternatively use python src/demo.py for your webcam. Aim at relevant objects, press SPACE to begin, and wait 18 seconds. This alternative uses 0.10. Review the output.

REPOSITORY
https://github.com/talalzia1/AI375-YOLOv8-Assignment-2
