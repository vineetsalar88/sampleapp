# YOLO11n on Android: From Colab to Camera

Copyright (C) 2026 Rahul Pathak and project contributors.

A classroom demonstration of model interoperability with a pretrained Ultralytics YOLO11n object detector.

Students export the model to ONNX in Google Colab, compare detections with the original PyTorch model, download a model bundle, and load it into an Android camera application powered by ONNX Runtime. Inference is performed locally on the Android device; no image frames are uploaded to a server.

## What is included

- [`05_yolo_android_colab.ipynb`](../05_yolo_android_colab.ipynb) - demonstrate a pretrained detector, export it to ONNX, verify model outputs, and download `yolo11n_android_bundle.zip`.
- `app/` - Kotlin Android camera app using CameraX and ONNX Runtime Mobile.
- `.github/workflows/build-yolo-android.yml` - build and unit-test the Android app; publish an installable debug APK as a workflow artifact and as an asset when a version tag is pushed.

## Classroom workflow

1. Open `05_yolo_android_colab.ipynb` in Google Colab and use the CPU runtime. The notebook downloads the public pretrained checkpoint, runs object detection on a selected image, exports the ONNX model, and checks its predictions.
2. Download `yolo11n_android_bundle.zip` from Colab. It contains the ONNX model and its matching COCO class-label contract.
3. Run **Build Android APK** in the repository's Actions tab, or push a version tag such as `yolo-android-v1.0.0` to build and publish a GitHub Release.
4. Download `app-debug.apk` from the successful workflow run, or download it from the versioned GitHub Release.
5. Install the APK on an Android 8.0 (API 26) or newer phone. Android may ask you to allow installation from the browser or file manager that opened the APK.
6. Open **YOLO ONNX Camera**, choose **Load model bundle**, and select `yolo11n_android_bundle.zip`. Allow camera access and choose **Start camera**.

The bundle is separate from the APK so students can run the demo without distributing pretrained weights inside the application binary. After the bundle is imported, the app performs inference offline. Camera frames remain on the device.

## Model and device contract

The Colab notebook and Android application share a documented model contract:

- Model: Ultralytics YOLO11n, pretrained on the COCO classes.
- Export: ONNX, batch 1, fixed 320 x 320 input, FP32, raw detections (no embedded NMS).
- Input: RGB float values in `[0, 1]`, NCHW `[1, 3, 320, 320]`, letterboxed with padding value 114.
- Output: 80 COCO class scores per candidate plus an `xywh` box, decoded with class-aware non-maximum suppression in the app using the confidence, IoU, and maximum-detection values recorded in the matching bundle.

The Android implementation validates the ONNX tensor shapes and label count before enabling inference. Exporter or model-output incompatibilities produce a visible load error rather than silently changing the output interpretation.

Camera throughput depends on the phone and thermal state. This is a live **latest-frame** demonstration, not a promise of a particular frame rate or latency.

## Running and building

The Colab notebook and Android app are independent: you do not need Android Studio to run the notebook, and students do not need Android Studio to install a released APK.

To build locally, open this `android-app/` directory in Android Studio with JDK 17 and Android SDK 36. Or build in GitHub Actions; the workflow installs the required toolchain. The build downloads dependencies from Google's Maven and Maven Central repositories.

**GitHub Actions build:** add this project as `android-app/` in the session repository and add `.github/workflows/build-yolo-android.yml` at the repository root. Open **Actions → Build YOLO ONNX Android APK → Run workflow**. Download `app-debug.apk` from the completed run's **Artifacts** section. Artifacts expire according to GitHub's retention policy.

**Permanent class download:** after adding the workflow at the repository root, push a tag matching `yolo-android-v*`, for example `yolo-android-v1.0.0`. After the workflow succeeds, the APK is attached to the corresponding GitHub Release. Publish the corresponding source code with the release.

## Licensing and attribution

This demonstration's source code is distributed under **GNU AGPL-3.0**; see [`LICENSE`](LICENSE). The app includes an in-app attribution and licence notice with a link to this public source repository.

The pretrained Ultralytics model and Ultralytics software have their own licensing terms. The notebook downloads the official `yolo11n.pt` checkpoint at runtime; it is not included in this repository. Read the upstream [Ultralytics licence](https://www.ultralytics.com/license) and [repository](https://github.com/ultralytics/ultralytics) before redistributing models or using them outside the stated educational/open-source scope.

This project also uses ONNX Runtime Android (MIT) and AndroidX CameraX (Apache-2.0). Their original notices remain with their respective upstream projects and packages.

## Troubleshooting

- **Colab export or installation fails:** use a fresh CPU runtime, rerun cells from the top, and ensure the runtime can access package/model downloads.
- **App cannot find the model:** in the app, select the complete `yolo11n_android_bundle.zip` downloaded from the Colab notebook. The bundle should contain both `yolo11n.onnx` and `yolo11n_labels.json`.
- **Model is rejected:** use the bundle generated by this notebook version. The app deliberately checks input/output tensor shapes before inference.
- **Camera does not start:** grant camera permission in Android settings, close other camera apps, and try a device running Android 8.0 or later.
- **Camera looks slow:** the app keeps only the latest camera frame while inference is running. Performance varies with the phone's CPU and thermal limits.

## Integrating with the workshop repository

Copy this entire `android-app/` directory into the repository root. Copy the root `.github/workflows/build-yolo-android.yml` into the repository's `.github/workflows/` directory. Add a link to this README and the Colab notebook to the repository's main README; retain any existing workshop documentation.

## References

- [Ultralytics ONNX export](https://docs.ultralytics.com/integrations/onnx/)
- [ONNX Runtime Mobile](https://onnxruntime.ai/docs/get-started/with-mobile.html)
- [CameraX image analysis](https://developer.android.com/media/camera/camerax/analyze)
- [Workshop GitHub repository](https://github.com/tesla-is/Deploy-AI-SAIDE-IIT-Ropar)
