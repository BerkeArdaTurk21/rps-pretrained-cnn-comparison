# Comparing Four Pretrained CNNs on Rock-Paper-Scissors

Lab Assignment 3 — *Comparative Evaluation of Four Pretrained Deep Learning Architectures for Image Classification* (Deep Learning Lab, Vizja University).

VGG16, ResNet50, MobileNetV2 and EfficientNetB0 (Keras Applications, ImageNet weights, `include_top=False`) are trained with the same data split, augmentation, optimizer, learning rates, epochs and seed, then compared on accuracy, speed and size. A Streamlit app serves all four fine-tuned models.

- **Live app:** <https://berke-turk-rps-pretrained-cnn-comparison.streamlit.app/>
- **Notebook (with outputs and the answers to the 10 discussion questions):** [`notebooks/Lab3_Pretrained_CNN_Comparison.ipynb`](notebooks/Lab3_Pretrained_CNN_Comparison.ipynb) · [open in Colab](https://colab.research.google.com/github/BerkeArdaTurk21/rps-pretrained-cnn-comparison/blob/main/notebooks/Lab3_Pretrained_CNN_Comparison.ipynb)
- **Report (6 pages):** [`report/Lab3_Report_Pretrained_CNN_Comparison.pdf`](report/Lab3_Report_Pretrained_CNN_Comparison.pdf)
- **All measured metrics:** [`results/metrics.csv`](results/metrics.csv)
- **Trained models:** [`models/`](models)

## Results

Official test set, 372 images (124 per class), used only for the final evaluation:

| Model | Accuracy | Macro P | Macro R | Macro F1 | ROC-AUC | Params | Size (MB) | Training (s) | Inference (ms/image) |
|---|---|---|---|---|---|---|---|---|---|
| VGG16 | 0.8790 | 0.9020 | 0.8790 | 0.8788 | 0.9939 | 14,716,227 | 56.2 | 588 | 4.65 |
| ResNet50 | **0.9785** | **0.9793** | **0.9785** | **0.9783** | 0.9999 | 23,593,859 | 90.6 | 544 | 3.54 |
| MobileNetV2 | 0.9301 | 0.9422 | 0.9301 | 0.9293 | 0.9997 | **2,261,827** | **9.2** | **407** | **1.69** |
| EfficientNetB0 | 0.9328 | 0.9413 | 0.9328 | 0.9313 | **1.0000** | 4,053,414 | 16.3 | 449 | 1.91 |

Inference time: NVIDIA RTX 4060 Laptop GPU, batch size 32, after warm-up, average of 5 passes over the test set. Precision, recall, F1 and one-vs-rest ROC-AUC are macro averages.

- **Most accurate:** ResNet50 (364 of 372 correct).
- **Best for a small device:** MobileNetV2, about 10 times smaller than ResNet50 and the fastest at batch 32. EfficientNetB0 is only one test image better.
- **Fine-tuning mattered for every model:** test accuracy rose from 0.61-0.76 (new head only) to 0.88-0.98.
- **Main error:** paper predicted as rock. Rock was never missed.

| Accuracy curves | Confusion matrices |
|---|---|
| ![accuracy curves](figures/fig1_accuracy_curves.png) | ![confusion matrices](figures/fig4_confusion_matrices.png) |

## Method

| | |
|---|---|
| Dataset | [Rock-Paper-Scissors](https://www.tensorflow.org/datasets/catalog/rock_paper_scissors): 2,016 training, 504 validation (stratified 20 % of the training split), 372 test images |
| Input | 224 × 224 × 3, each model with its own `preprocess_input` |
| Augmentation (training only) | horizontal flip, rotation up to ±36°, zoom ±10 %, translation ±10 % |
| Head | GlobalAveragePooling2D → Dropout(0.2) → Dense(3, softmax) |
| Stage 1, feature extraction | backbone frozen, Adam 1e-4, 15 epochs |
| Stage 2, fine-tuning | last backbone stage unfrozen, BatchNormalization frozen, Adam 1e-5, 10 epochs |
| Model selection | lowest validation loss; the test set was not used |
| Seed / batch size | 42 / 32 |

## Demo on unseen real photos

Six real hand photos from Wikimedia Commons, not part of the dataset: VGG16, MobileNetV2 and EfficientNetB0 got 4 of 6 right, ResNet50 3 of 6. All models called both paper photos (closed fingers, back of the hand) rock. The training images are computer-generated hands on a white background, so real photos are harder.

![demo predictions](figures/demo_predictions.png)

## Streamlit app

Upload a photo, use the camera or pick a sample image, and compare the four predictions side by side.

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

**Streamlit Community Cloud:** repository `BerkeArdaTurk21/rps-pretrained-cnn-comparison`, branch `main`, main file `streamlit_app.py`, Python 3.12.

## Limitations

- One run with one seed; one test image is 0.27 percentage points, so MobileNetV2 and EfficientNetB0 are practically equal.
- Validation accuracy reached about 1.00 while test accuracy stayed at 0.88-0.98: the validation images come from the training split, the test split is harder.
- Batch-1 latency in the notebook mostly measures Keras/PyTorch overhead per layer, not the cost on a mobile device.

## Software and credits

Python 3.12, Keras 3.16 (PyTorch backend), PyTorch 2.11 (CUDA 12.8), scikit-learn 1.9. Dataset: Laurence Moroney, CC BY 2.0. Demo photos: CC BY-SA 3.0, see [`demo_images/CREDITS.md`](demo_images/CREDITS.md).
