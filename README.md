# Neural Network From Scratch for Student Performance Prediction

## Overview

This project is a custom deep learning application built completely from scratch using Python and NumPy. The project demonstrates the core concepts of neural networks including forward propagation, backpropagation, activation functions, gradient descent, and model training without using high-level deep learning frameworks such as TensorFlow or PyTorch.

The application predicts student performance levels based on:
- Study Hours
- Attendance Percentage
- Previous Marks
- Assignment Scores

The project also includes a deployed Streamlit web application where users can interact with the model in real time.

---

## Live Demo

Deployed Application:

https://neural-student-predictor.streamlit.app/

---

## Features

- Custom neural network implementation using NumPy
- Forward propagation and backpropagation from scratch
- ReLU and Softmax activation functions
- Cross-entropy loss calculation
- Gradient descent optimization
- Student performance prediction system
- Interactive Streamlit web interface
- Training loss visualization
- Modular project architecture
- GitHub-ready deployment structure

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NumPy | Matrix operations and neural network computations |
| Pandas | Dataset handling |
| Matplotlib | Loss curve visualization |
| Scikit-learn | Data preprocessing and splitting |
| Streamlit | Web application deployment |
| Git & GitHub | Version control and project hosting |

---

## Project Structure

```txt
NEURAL-STUDENT-PREDICTOR
│
├── graphs
│   └── loss_curve.png
│
├── models
│   ├── trained_weights.npy
│   └── accuracy.txt
│
├── notebooks
│   └── experimentation.ipynb
│
├── screenshots
│   ├── graph.png
│   ├── home.png
│   └── prediction.png
│
├── .gitignore
├── app.py
├── data.csv
├── dataset.py
├── model.py
├── README.md
├── requirements.txt
├── train.py
└── utils.py
```

---

## Neural Network Architecture

### Input Features
The model uses four input features:
- Study Hours
- Attendance Percentage
- Previous Marks
- Assignment Scores

### Architecture
- Input Layer: 4 neurons
- Hidden Layer: 8 neurons
- Output Layer: 3 neurons

### Output Classes
- Low
- Medium
- High

---

## Dataset Information

The dataset contains student academic information used to train the neural network model.

### Dataset Columns

| Column | Description |
|---|---|
| study_hours | Daily study duration |
| attendance | Attendance percentage |
| previous_marks | Previous academic marks |
| assignments | Assignment scores |
| performance | Target prediction label |

---

## Training Process

The neural network training includes:
1. Data preprocessing
2. Weight initialization
3. Forward propagation
4. Loss calculation
5. Backpropagation
6. Gradient descent optimization
7. Model evaluation
8. Loss curve generation

The model generates a training loss curve showing how the prediction error decreases over epochs.

---

## Screenshots

### Home Page

<img width="2940" height="1768" alt="image" src="https://github.com/user-attachments/assets/4ea67c6e-ff6f-4b9a-b61a-0afbdca3b30e" />


### Prediction Result

<img width="1470" height="884" alt="Image" src="https://github.com/user-attachments/assets/3ceaaf1d-2974-499b-9571-bc202406ee79" />

### Training Loss Curve

<img width="647" height="548" alt="Image" src="https://github.com/user-attachments/assets/bb6836da-12d5-433f-a23c-6ec4e32653f6" />

---

## Installation

### Clone the Repository

```bash
git clone https://github.com/athiraarun06/neural-student-predictor.git
```

### Navigate to Project Directory

```bash
cd neural-student-predictor
```

### Create Virtual Environment

```bash
python3 -m venv venv
```

### Activate Virtual Environment

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip3 install -r requirements.txt
```

---

## Running the Project

### Train the Model

```bash
python3 train.py
```

### Run the Streamlit Application

```bash
streamlit run app.py
```

---

## Deployment

The project is deployed using Streamlit Cloud.

Deployment Link:

https://neural-student-predictor.streamlit.app/

---

## Future Improvements

- Add larger real-world datasets
- Improve prediction accuracy
- Add model evaluation metrics
- Implement multiple hidden layers
- Add user authentication
- Store prediction history
- Deploy using Docker
- Add TensorBoard-like visualization

---

## Learning Outcomes

This project helped in understanding:
- Neural network fundamentals
- Matrix operations in deep learning
- Forward and backward propagation
- Loss optimization techniques
- Model training workflow
- Web deployment using Streamlit
- End-to-end AI project development

---

## License

This project is licensed under the MIT License.

```txt
MIT License

Copyright (c) 2026 Athira Arun

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files to deal in the Software
without restriction, including without limitation the rights to use, copy,
modify, merge, publish, distribute, sublicense, and/or sell copies of the
Software.
```

---

## Author

Athira Arun


---
