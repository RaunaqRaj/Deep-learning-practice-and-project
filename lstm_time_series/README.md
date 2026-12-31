# LSTM Time Series Forecasting

## Project Overview

This project implements a Long Short-Term Memory (LSTM) neural network using TensorFlow and Keras to predict the next value in a synthetic sine-wave time series.

The model learns sequential patterns using the previous 20 observations to predict the next value.

## Technologies Used

- Python
- NumPy
- TensorFlow / Keras
- Matplotlib
- Pytest

## Dataset

A synthetic sine-wave dataset was generated using NumPy.

- Total observations: 1,000
- Sequence length: 20
- Total sequences: 980
- Training split: 80%
- Testing split: 20%

## Model Architecture

- Input: 20 time steps, 1 feature
- LSTM layer: 32 units
- Dense output layer: 1 neuron

## Training Configuration

- Optimizer: Adam
- Loss function: Mean Squared Error (MSE)
- Metric: Mean Absolute Error (MAE)
- Epochs: 20
- Batch size: 32

## Evaluation Results

| Metric | Result |
|---|---:|
| Test MSE | 0.0000027108 |
| Test MAE | 0.0012452 |

The model's predicted values closely follow the actual sine-wave values.

## Project Structure

```text
lstm_time_series/
├── data/
├── models/
│   └── sine_lstm.keras
├── src/
│   ├── __init__.py
│   └── main.py
├── tests/
├── README.md
└── requirements.txt
```

## Run the Project

```bash
pip install -r requirements.txt
python -m src.main
```

## Future Improvements

- Experiment with different sequence lengths.
- Compare SimpleRNN and LSTM.
- Experiment with GRU.
- Test on real-world time-series datasets.
- Implement recursive multi-step forecasting.