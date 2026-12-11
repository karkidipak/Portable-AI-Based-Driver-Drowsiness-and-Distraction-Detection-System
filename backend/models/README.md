
# Backend model assets

| File | Purpose | Source and license | SHA-256 |
|---|---|---|---|
| `face_detection_yunet_2023mar.onnx` | Face boxes only; it is paired with Kazemi landmarks and is not used as a landmark substitute. | OpenCV Zoo YuNet, MIT; model folder and license: <https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet> | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `face_landmark_model.dat` | OpenCV FacemarkKazemi 68-point landmark model for eye, mouth, and pose geometry. | OpenCV `opencv_3rdparty` commit `8afa57abc8229d611c4937165d20e2a2d9fc5a12`; the model README identifies the OpenCV 3-clause BSD license: <https://github.com/opencv/opencv_3rdparty/tree/8afa57abc8229d611c4937165d20e2a2d9fc5a12> | `eeab592db2861a6c94d592a48456cf59945d31483ce94a6bc4d3a4e318049ba3` |
| `yolo11n.onnx` | YOLO11n COCO object detector; COCO class 67 (`cell phone`) remains enabled. | Exported at 416x416 from the project-supplied `../yolo11n.pt` (checkpoint metadata: AGPL-3.0). Ultralytics licensing: <https://www.ultralytics.com/license>; YOLO11 docs: <https://docs.ultralytics.com/models/yolo11/> | `4ab0faf097a0af757cd4aa0464557cb7803860e5d4f37b7202fb77b731f88905` |

The two face model files and YOLO ONNX file are included in this directory.
The Kazemi model is 68 points (not the unrelated 98-point PFLD model). YuNet
only detects a face rectangle; OpenCV FacemarkKazemi separately predicts all
68 facial points.

The YOLO checkpoint's embedded metadata names the AGPL-3.0 license. Ultralytics
states that embedded deployments that do not comply with AGPL-3.0 require an
Enterprise license. Review those terms for the intended distribution before
shipping the model or application.

## Recovery downloads and checksums

Run these from the backend directory if a face model file is missing:

```bash
curl -L --fail -o models/face_landmark_model.dat \
  https://raw.githubusercontent.com/opencv/opencv_3rdparty/8afa57abc8229d611c4937165d20e2a2d9fc5a12/face_landmark_model.dat
curl -L --fail -o models/face_detection_yunet_2023mar.onnx \
  https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
```

Verify the OpenCV asset checksums before use:

```bash
printf '%s  %s\n' \
  '7505c44ca4eb54b4ab1e4777cb96ac05' \
  'models/face_landmark_model.dat' | md5sum --check
printf '%s  %s\n' \
  '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4' \
  'models/face_detection_yunet_2023mar.onnx' | sha256sum --check
```

The phone ONNX model was exported from the checked-in checkpoint using
Ultralytics with `imgsz=416`, `dynamic=False`, and ONNX opset 12. If it must be
recreated, install the Windows requirements plus `onnx`, then from the backend
directory run:

```powershell
python -m pip install onnx
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt').export(format='onnx', imgsz=416, dynamic=False, opset=12, simplify=False)"
Move-Item .\yolo11n.onnx .\models\yolo11n.onnx
```

The test suite expects a locally supplied, licensed face image through
`AUTONOMOUS_FACE_TEST_IMAGE`; no person's photo is redistributed with these
model assets.
