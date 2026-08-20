# Pothole Detection System

## Overview
This project implements a computer vision model designed to detect potholes from images. It uses a Convolutional Neural Network (CNN) built with TensorFlow/Keras to classify images and improve road safety by identifying damaged road sections.

## Technologies Used
* **Python**: Core programming language.
* **Jupyter Notebook**: For interactive model development and data exploration.
* **TensorFlow / Keras**: Deep learning framework used for building and training the CNN.
* **OpenCV (`cv2`)**: For image processing.
* **NumPy**: For numerical array operations.
* **Matplotlib**: For data visualization.

## Project Structure
* `detectionpothole.ipynb`: The main Jupyter Notebook containing the model architecture, training loop, and evaluation logic.
* `Automated-Pothole-Detection-Using-Deep-Learning-A-Road-Safety-Solution.pptx`: Project presentation.
* `detectionpothole report.docx`: Detailed project report.
* `potholedetection/datasets/`: The dataset directory containing `train/` and `validation/` subsets along with label CSV files. *(Excluded from GitHub due to size limitations)*
* `pothole_detection_model.h5`: The trained Keras model weights. *(Excluded from GitHub due to size limitations)*

## Important Notes on Running the Project

**1. Excluded Files (Dataset and Model):**
To keep the repository within GitHub's size constraints, the `potholedetection/datasets/` folder (~244 MB) and the `pothole_detection_model.h5` file (~88 MB) have not been uploaded to this repository. 
To run the notebook locally from scratch, you will need to:
* Provide your own dataset of pothole/non-pothole images and structure them in the `datasets/` folder as expected by the script.
* Train the model to generate a new `.h5` model file.

**2. Machine-Specific Paths:**
The Jupyter Notebook (`detectionpothole.ipynb`) currently contains hardcoded absolute paths (e.g., `C:\Users\mp406\Desktop\datasets\train`) pointing to the local machine where the model was originally developed. Before running the notebook on your own machine, you must update these paths in the code to point to your local dataset directory.

## How to Run
1. Clone this repository.
2. Install the required dependencies: `pip install tensorflow opencv-python numpy matplotlib jupyter`
3. Download or prepare the pothole dataset and place it in the appropriate directories.
4. Open the notebook: `jupyter notebook detectionpothole.ipynb`
5. Update the dataset paths in the notebook to match your local setup.
6. Run the cells sequentially to train the model and test its predictions.

## Limitations & Future Improvements
* **Limitations**: The model relies on local absolute paths which limits portability. The dataset is currently excluded, meaning the model must be trained from scratch by new users unless the `.h5` file is provided via a large file hosting service.
* **Future Improvements**: 
  - Refactor dataset paths to be dynamic/relative (`os.path.join`).
  - Use Git LFS for versioning the `.h5` model and dataset, or host them on a cloud bucket.
  - Implement a web or command-line interface to upload an image and get a prediction without running the notebook.
