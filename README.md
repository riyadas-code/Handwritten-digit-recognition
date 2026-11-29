# Handwritten Digit Recognition for Automated Form Processing

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/riyadas-code/Handwritten-digit-recognition/blob/main/Handwritten_Digit_Recognition.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)

A small end-to-end system that takes a noisy scan of handwritten digits, cleans it up, separates the individual digits, and reads them with a convolutional neural network. I built it as a course project on image processing, with the use case of reading numeric fields (phone numbers, IDs, amounts) from scanned forms.

![Sample input](test_handwritten_digits.png)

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
Recognized number, e.g. "407293"
```

The median filter [16] removes salt-and-pepper speckle while keeping stroke edges sharp. Otsu's method [3] picks the binarization threshold automatically, and characters are located with border-following contour analysis [15].

### Why the preprocessing matters
A model trained on clean MNIST digits struggles when real scans contain speckle and uneven paper. The notebook measures this directly. It adds Gaussian and salt-and-pepper noise to the test set, then compares accuracy on clean images, on noisy images fed straight to the model, and on noisy images after the preprocessing step. A bar chart of the three results is generated in the notebook.

## Model

A compact CNN with two convolutional blocks (Conv → BatchNorm → Conv → MaxPool → Dropout), followed by a dense layer and a 10-way softmax. The design follows the LeNet family [1] with modern additions: batch normalization [11], dropout [10], and the Adam optimizer [12]. Random rotation, zoom, and translation are applied during training [13, 18] so the model copes better with real handwriting than MNIST alone would suggest.

On the MNIST test set [2] it reaches roughly **99% accuracy**. The exact figure varies slightly between runs. The notebook prints the confusion matrix and a full per-class report.

## Getting started

The easiest way is Google Colab, which needs no local setup:

1. Click the **Open in Colab** badge above.
2. Optionally switch the runtime to GPU (Runtime → Change runtime type).
3. Run all cells. Training takes a few minutes.

To run locally instead:

```bash
git clone https://github.com/riyadas-code/Handwritten-digit-recognition.git
cd Handwritten-digit-recognition
pip install tensorflow opencv-python numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Handwritten_Digit_Recognition.ipynb
```

Note that the upload cell near the end uses `google.colab.files`, so it only works in Colab. Locally, replace it with a plain `cv2.imread("your_image.jpg", 0)`.

## Trying your own handwriting

Section 7 of the notebook lets you upload a photo. The file `test_handwritten_digits.png` in this repository is a ready-made sample you can use. For your own images:

- Write on plain white paper with a dark pen.
- Keep digits separate, with a small gap between them.
- Photograph in even lighting, with the paper filling most of the frame.

## Limitations

I would rather be upfront about these than have them discovered later.

- **Touching digits are not split.** Segmentation is contour-based, so two connected digits are treated as one object and usually misread.
- **Digits only.** The classifier knows ten classes. Anything else in the image (letters, arrows, diagrams) will still be forced into a digit. I saw this when testing on a whiteboard photo: the border and drawings were all "recognized" as numbers. The system is meant for form-style input with digits on a plain background.
- **Clean layout assumed.** Skewed pages, heavy shadows, and ruled lines can hurt segmentation.

## Possible improvements

- Extend to letters using EMNIST [4] (26 or 47 classes)
- Add a confidence threshold so uncertain predictions are flagged instead of guessed
- Filter contours by aspect ratio and size to ignore borders and stray marks
- Try adaptive binarization such as Sauvola [17] for uneven lighting
- Handle touching digits with a watershed or projection-profile split
- Detect form fields first, then read each field separately

## Tech stack

Python, TensorFlow/Keras [6, 7], OpenCV [5], NumPy, Matplotlib, Seaborn, scikit-learn

## Dataset

[MNIST](http://yann.lecun.com/exdb/mnist/): 60,000 training and 10,000 test images of handwritten digits, loaded through `keras.datasets`.

## References

1. Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, "Gradient-based learning applied to document recognition," *Proceedings of the IEEE*, vol. 86, no. 11, pp. 2278–2324, 1998.
2. Y. LeCun, C. Cortes, and C. J. C. Burges, "The MNIST database of handwritten digits." http://yann.lecun.com/exdb/mnist/
3. N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Trans. Systems, Man, and Cybernetics*, vol. 9, no. 1, pp. 62–66, 1979.
4. G. Cohen, S. Afshar, J. Tapson, and A. van Schaik, "EMNIST: An extension of MNIST to handwritten letters," arXiv:1702.05373, 2017.
5. G. Bradski, "The OpenCV Library," *Dr. Dobb's Journal of Software Tools*, 2000.
6. M. Abadi et al., "TensorFlow: A system for large-scale machine learning," in *Proc. 12th USENIX OSDI*, 2016, pp. 265–283.
7. F. Chollet et al., "Keras," 2015. https://keras.io
8. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed. Pearson, 2018.
9. A. Krizhevsky, I. Sutskever, and G. E. Hinton, "ImageNet classification with deep convolutional neural networks," in *Advances in Neural Information Processing Systems*, vol. 25, 2012.
10. N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov, "Dropout: A simple way to prevent neural networks from overfitting," *Journal of Machine Learning Research*, vol. 15, no. 1, pp. 1929–1958, 2014.
11. S. Ioffe and C. Szegedy, "Batch normalization: Accelerating deep network training by reducing internal covariate shift," in *Proc. ICML*, 2015, pp. 448–456.
12. D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," in *Proc. ICLR*, 2015.
13. P. Y. Simard, D. Steinkraus, and J. C. Platt, "Best practices for convolutional neural networks applied to visual document analysis," in *Proc. ICDAR*, 2003, pp. 958–963.
14. D. Ciresan, U. Meier, and J. Schmidhuber, "Multi-column deep neural networks for image classification," in *Proc. IEEE CVPR*, 2012, pp. 3642–3649.
15. S. Suzuki and K. Abe, "Topological structural analysis of digitized binary images by border following," *Computer Vision, Graphics, and Image Processing*, vol. 30, no. 1, pp. 32–46, 1985.
16. T. S. Huang, G. J. Yang, and G. Y. Tang, "A fast two-dimensional median filtering algorithm," *IEEE Trans. Acoustics, Speech, and Signal Processing*, vol. 27, no. 1, pp. 13–18, 1979.
17. J. Sauvola and M. Pietikäinen, "Adaptive document image binarization," *Pattern Recognition*, vol. 33, no. 2, pp. 225–236, 2000.
18. C. Shorten and T. M. Khoshgoftaar, "A survey on image data augmentation for deep learning," *Journal of Big Data*, vol. 6, art. 60, 2019.
19. A. Baldominos, Y. Saez, and P. Isasi, "A survey of handwritten character recognition with MNIST and EMNIST," *Applied Sciences*, vol. 9, no. 15, art. 3169, 2019.
20. R. Plamondon and S. N. Srihari, "Online and off-line handwriting recognition: A comprehensive survey," *IEEE Trans. Pattern Analysis and Machine Intelligence*, vol. 22, no. 1, pp. 63–84, 2000.

## License

Released under the MIT License. Feel free to use and adapt it.
