# Simple_RNN_MovieReviewAnalysis

This project implements a sentiment analysis system for IMDB movie reviews using a Simple Recurrent Neural Network (RNN) model. The system includes a Streamlit web application for interactive review classification.

## Technologies Used

- Python
- TensorFlow / Keras
- Streamlit
- NumPy

## Project Structure

```
.
├── main.py
├── movie review Ui.png         I
├── README.md
├── simplernn_model.h5
├── Simplernn.ipynb
└── requirements.txt
```

## Model Details

The sentiment analysis model is a Simple RNN built with TensorFlow/Keras.

- **Architecture**:
  - Embedding Layer: Converts words into dense vectors.
  - SimpleRNN Layer: Processes sequences and captures temporal dependencies.
  - Dense Output Layer: Produces a binary classification (positive/negative).
- **Dataset**: IMDB movie review dataset (25,000 training reviews, 25,000 testing reviews).
- **Training**: The model was trained with `binary_crossentropy` loss and `adam` optimizer, achieving approximately 85% accuracy. Early stopping was used to prevent overfitting.

## Installation

1.  **Clone the repository**:

    ```bash
    git clone https://github.com/BinCha1/Simple_RNN_MovieReviewAnalysis.git
    cd Simple_RNN_MovieReviewAnalysis
    ```

2.  **Create a virtual environment (recommended)**:

    ```bash
    python -m venv venv
    .env\Scripts\activate   # On Windows
    source venv/bin/activate    # On macOS/Linux
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

# ui of movie review analysis

![Movie Review UI](movie%20review%20Ui.png)

## Usage

1.  **Run the Streamlit application**:
    ```bash
    streamlit run main.py
    ```
2.  Open your web browser and navigate to the local URL provided by Streamlit (usually `http://localhost:8501`).
3.  Enter a movie review in the text area and click "Predict Sentiment" to see the analysis.
