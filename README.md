# FER2013 · Facial expression recognition

This team project explores seven facial expression labels on 48 × 48 grayscale images. A predicted expression describes what the image looks like. It cannot establish what a person feels.

## Local web app · ملامح

The [Arabic interface](index.html) supports photo uploads and live webcam input. The [FastAPI server](app.py) runs on your computer and returns the three highest-scoring expression labels.

All eight trained [models](models/) are included. Each accepts a 48 × 48 grayscale image and predicts seven expression classes. The app uses **ImprovedCNN** by default.

Clone the repository or extract the full project ZIP. Keep the `models/` folder next to `app.py` and run these commands from the project root in a Python environment.

```sh
python -m pip install -r requirements.txt
python app.py
```

Choose a model from the dropdown to compare predictions on the same photo. The server loads all eight networks at startup, so the first launch can take a little time.

The server opens the app in your browser on `http://127.0.0.1:8000/` or another available local port. Use `python app.py --no-browser` to open the printed URL yourself. The `/health` endpoint lists the loaded models.

Upload a JPG, PNG or WebP image up to 10 MB, or allow camera access for live predictions. Select the cropped-face option only if the image already contains a tightly cropped face. Press Ctrl+C in the terminal to stop the server.

## Run in Google Colab

1. Download [FER2013_All_in_One.ipynb](FER2013_All_in_One.ipynb), upload it to Colab and select a GPU runtime.
2. Start at the top. The data cell uses [FER2013 on Kaggle](https://www.kaggle.com/datasets/msambare/fer2013) through KaggleHub. You can also set `LOCAL` to a folder containing `train/` and `test/`, or supply `/content/archive.zip`.
3. Review the class counts, preprocessing and shared validation split. The notebook reserves 15% of the cleaned training data for validation.
4. Set `USE_DRIVE = True` to keep checkpoints across Colab sessions if desired. The default writes under `/content`.
5. Run the training and evaluation cells before the comparison, API and export sections.

## Experiments

| Approach | Models |
| --- | --- |
| Train from scratch | [MLP](models/MLP.keras), [CNN](models/CNN.keras), [ImprovedCNN](models/ImprovedCNN.keras) |
| Transfer learning | [MobileNetV2](models/MobileNetV2.keras), [EfficientNetB0](models/EfficientNetB0.keras), [DenseNet121](models/DenseNet121.keras), [VGG16](models/VGG16.keras), [ResNet50](models/ResNet50.keras) |

The notebook selects checkpoints by validation accuracy and reports per-class metrics, macro F1 and confusion matrices. It includes Grad-CAM examples, TFLite conversion and code to build a FastAPI demo.

The saved notebook contains preprocessing outputs. Run the training cells to reproduce the comparison tables or export additional models.
