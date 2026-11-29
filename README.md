# Handwritten Digit Recognition for Automated Form Processing

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/YOUR_REPO/blob/main/Handwritten_Digit_Recognition.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)

A small end-to-end system that takes a noisy scan of handwritten digits, cleans it up, separates the individual digits, and reads them with a convolutional neural network. I built it as a course project on image processing, with the use case of reading numeric fields (phone numbers, IDs, amounts) from scanned forms.

## How it works

```
Scanned image
     │
     ▼
Noise removal ──► Median filter + Gaussian blur
     │
     ▼
Binarization ───► Otsu's threshold + morphological opening
     │
     ▼
Segmentation ───► Contour detection, left-to-right ordering,
     │            padding and resizing to 28×28 (MNIST style)
     ▼
Classification ─► CNN trained on MNIST
     │
     ▼
Recognized number, e.g. "908175"
```

### Why the preprocessing matters
A model trained on clean MNIST digits struggles when real scans contain speckle and uneven paper. The notebook measures this directly. It adds Gaussian and salt-and-pepper noise to the test set, then compares accuracy on clean images, on noisy images fed straight to the model, and on noisy images after the preprocessing step. A bar chart of the three results is generated in the notebook.

## Model

A compact CNN with two convolutional blocks (Conv → BatchNorm → Conv → MaxPool → Dropout), followed by a dense layer and a 10-way softmax. Random rotation, zoom, and translation are applied during training so the model copes better with real handwriting than MNIST alone would suggest.

On the MNIST test set it reaches roughly **99% accuracy**. The exact figure varies slightly between runs. The notebook prints the confusion matrix and a full per-class report.

## Getting started

The easiest way is Google Colab, which needs no local setup:

1. Click the **Open in Colab** badge above.
2. Optionally switch the runtime to GPU (Runtime → Change runtime type).
3. Run all cells. Training takes a few minutes.

To run locally instead:

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
pip install tensorflow opencv-python numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Handwritten_Digit_Recognition.ipynb
```

Note that the upload cell near the end uses `google.colab.files`, so it only works in Colab. Locally, replace it with a plain `cv2.imread("your_image.jpg", 0)`.

## Trying your own handwriting

Section 7 of the notebook lets you upload a photo. For good results:

- Write on plain white paper with a dark pen.
- Keep digits separate, with a small gap between them.
- Photograph in even lighting, with the paper filling most of the frame.

## Limitations

I would rather be upfront about these than have them discovered later.

- **Touching digits are not split.** Segmentation is contour-based, so two connected digits are treated as one object and usually misread.
- **Digits only.** The classifier knows ten classes. Anything else in the image (letters, arrows, diagrams) will still be forced into a digit. I saw this when testing on a whiteboard photo: the border and drawings were all "recognized" as numbers. The system is meant for form-style input with digits on a plain background.
- **Clean layout assumed.** Skewed pages, heavy shadows, and ruled lines can hurt segmentation.

## Possible improvements

- Extend to letters using EMNIST (26 or 47 classes)
- Add a confidence threshold so uncertain predictions are flagged instead of guessed
- Filter contours by aspect ratio and size to ignore borders and stray marks
- Handle touching digits with a watershed or projection-profile split
- Detect form fields first, then read each field separately

## Tech stack

Python, TensorFlow/Keras, OpenCV, NumPy, Matplotlib, Seaborn, scikit-learn

## Dataset

[MNIST](http://yann.lecun.com/exdb/mnist/): 60,000 training and 10,000 test images of handwritten digits, loaded through `keras.datasets`.

## License

Released under the MIT License. Feel free to use and adapt it.
