# 🏡 Smart Home Value Estimator

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A beginner Machine Learning project that estimates the market value of a house
using **Linear Regression**, presented in a dark-themed **Streamlit** web app.

## Features used by the model

| Input            | Meaning                                       |
| ---------------- | --------------------------------------------- |
| `area`           | Built-up area in square feet                  |
| `bedrooms`       | Number of bedrooms (1–5)                      |
| `bathrooms`      | Number of bathrooms (1–4)                     |
| `age`            | Age of the house in years                     |
| `location_score` | Location quality, 1 (poor) to 10 (prime)      |

Target: `price` — the value the model estimates.

## Project files

```
smart-home-value-estimator/
│── app.py                  # Streamlit app (4 tabs, dark theme)
│── train_model.py          # trains + saves the model
│── house_price.csv         # dataset (1,000 houses)
│── model.pkl               # saved trained model
│── requirements.txt        # libraries to install
│── .streamlit/config.toml  # custom app theme
│── LICENSE
│── .gitignore
│── README.md
```

## How to run

```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

The app opens in your browser with four tabs: **Overview**, **Explore Data**,
**Charts**, and **Estimate Price**.

## Notes

- The model is trained on a 75/25 train–test split (`random_state=7`).
- Evaluation uses MAE, MSE, and the R² score.
- Only Linear Regression is used — the goal is to learn the basics end-to-end.

## License

This project is licensed under the [MIT License](LICENSE).
