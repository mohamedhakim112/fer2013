# FER2013 · Facial expression recognition

This team project explores seven facial expression labels on 48 × 48 grayscale images. A predicted expression describes what the image looks like. It cannot establish what a person feels.

## Run in Google Colab

1. Download [FER2013_All_in_One.ipynb](FER2013_All_in_One.ipynb), upload it to Colab and select a GPU runtime.
2. Start at the top. The data cell uses [FER2013 on Kaggle](https://www.kaggle.com/datasets/msambare/fer2013) through KaggleHub. You can also set `LOCAL` to a folder containing `train/` and `test/`, or supply `/content/archive.zip`.
3. Review the class counts, preprocessing and shared validation split. The notebook reserves 15% of the cleaned training data for validation.
4. Set `USE_DRIVE = True` to keep checkpoints across Colab sessions if desired. The default writes under `/content`.
5. Run the training and evaluation cells before the comparison, API and export sections.

## Experiments

| Approach | Models |
| --- | --- |
| Train from scratch | MLP, small CNN, improved CNN |
| Transfer learning | MobileNetV2, EfficientNetB0, DenseNet121, ResNet50, VGG16 |

The notebook selects checkpoints by validation accuracy and reports per-class metrics, macro F1 and confusion matrices. It includes Grad-CAM examples, TFLite conversion and code to build a FastAPI demo.

The saved notebook contains preprocessing outputs. Training the models, generating comparison tables and exporting weights require a new run.
