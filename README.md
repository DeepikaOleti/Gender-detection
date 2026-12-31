# Gender-detection
Gender classification from face images using classical ML, a custom CNN and MobileNetV2 transfer learning (95.4% test accuracy).
# Gender Detection from Face Images (PRAICP-1001)

Predicts `man` or `woman` from a face image. The project compares classical
machine learning, a custom CNN and MobileNetV2 transfer learning.

## Dataset
- 2,307 face images (1,173 man, 1,134 woman)
- 2,302 images after removing duplicate or conflicting files
- Split: 70% train, 15% validation, 15% test (stratified)

## Approach
1. Exploratory data analysis
2. Duplicate removal, resizing to 96×96 and data augmentation (deep models)
3. Baselines: Logistic Regression, SVM and Random Forest with PCA
4. Custom CNN
5. MobileNetV2 transfer learning with fine-tuning
6. Face detection (Haar cascade) and prediction on an image

## Results (validation / test accuracy)
- **MobileNetV2 (selected):** 94.2% / 95.4%
- **Custom CNN:** 93.6% / 96.5%
- **SVM (RBF):** 83.8% / 90.5%
- **Logistic Regression:** 82.6% / 84.1%
- **Random Forest:** 82.0% / 84.4%

The model was selected on validation accuracy.

## Tech Stack
Python, TensorFlow/Keras, scikit-learn, OpenCV, pandas, NumPy,
Matplotlib, Seaborn

## How to Run
1. Place `PRAICP-1001-GenderDetc.zip` next to the notebook.
2. Open `PRAICP-1001-GenderDetc.ipynb` in Jupyter.
3. Run all cells. Internet is needed to install packages and download
   the MobileNetV2 weights.

## Limitations
- The two deep learning models perform very similarly.
- Results come from a single data split.
- Only exact duplicates were removed.
- Prediction has not been evaluated on new full photos.
- The model predicts from facial appearance only and should not be used
  to determine a person's identity.

## Future Work
- Cross-validation and near-duplicate detection
- Larger, more diverse data
- Stronger face detector and real-time webcam prediction
