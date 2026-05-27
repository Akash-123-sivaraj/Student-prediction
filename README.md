# Student Performance Prediction System

A Python Tkinter desktop application that predicts student performance using a synthetic student dataset and multiple machine learning algorithms implemented directly in Python.

Repository: https://github.com/Akash-123-sivaraj/Student-prediction.git  
Contact: akashsivaraj16936@gmail.com

## Project Overview

This project provides a GUI-based student performance prediction system for Cambridge Institute of Technology, K R Puram, Bangalore. The application generates a synthetic dataset of student records, trains selected ML models, compares their evaluation metrics, and predicts whether a student is likely to pass or fail based on academic inputs.

The application is implemented in a single Python file and uses Python standard-library modules only. No external ML packages are required because the models are manually implemented.

## Features

- Tkinter desktop GUI with multiple tabs
- Synthetic dataset generation with 200 student records
- Dataset table with pass/fail status
- Model training and evaluation
- Prediction form for custom student input
- Accuracy comparison chart
- At-risk student list
- Manually implemented ML algorithms:
  - Logistic Regression
  - Decision Tree
  - Random Forest
  - Gaussian Naive Bayes
  - Linear SVM

## Folder Structure

```text
Student-prediction/
|-- .git/
|-- student_prediction.py
|-- README.md
```

### File Details

| File | Description |
| --- | --- |
| `student_prediction.py` | Main application file containing the GUI, dataset generator, ML models, training logic, prediction logic, and charts. |
| `README.md` | Project documentation with setup, run commands, and folder structure. |

## Requirements

- Python 3.8 or higher
- Tkinter support

Tkinter is included with most standard Python installations. If Tkinter is missing, install it using your operating system package manager.

## Running Commands

### 1. Clone the Repository

```bash
git clone https://github.com/Akash-123-sivaraj/Student-prediction.git
```

### 2. Move Into the Project Folder

```bash
cd Student-prediction
```

### 3. Run the Application

On Windows:

```bash
python student_prediction.py
```

On macOS/Linux:

```bash
python3 student_prediction.py
```

## How to Use

1. Open the application using the run command.
2. View the generated student dataset in the `Dataset` tab.
3. Go to the `Train Models` tab.
4. Select the models you want to train.
5. Click `Train All Selected Models`.
6. Open the `Predict` tab and enter student details.
7. Choose a trained model and click `Predict Performance`.
8. Check model accuracy and at-risk students in the `Results & Charts` tab.

## Input Fields

The prediction form uses the following values:

| Field | Expected Range |
| --- | --- |
| Study Hours per day | 1 to 10 |
| Attendance Percentage | 50 to 100 |
| Previous Marks | 30 to 100 |
| Assignment Score | 40 to 100 |
| Internal Marks | 30 to 50 |

## Notes

- The dataset is generated inside the application; there is no external CSV or database file.
- Models are trained on an 80/20 train-test split.
- The GUI must be run in an environment that supports desktop windows.
- This project is suitable for academic demonstrations and learning basic machine learning workflows.

## Author

Akash Sivaraj  
Email: akashsivaraj16936@gmail.com
