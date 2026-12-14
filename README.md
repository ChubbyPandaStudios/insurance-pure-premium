Markdown# Insurance Pure Premium Modeling

Predicting the pure premium (expected claim cost per unit of exposure) on the French Motor Third-Party Liability dataset (freMTPL2).

## Project Overview

Insurance pricing starts with the **pure premium** — the expected cost of claims before expenses, commissions, or profit are added. This project models pure premium using real policy-level data and compares three approaches:

- **Linear regression** (Ridge on a log1p-transformed target)
- **Tweedie regression** (specifically designed for zero-inflated, right-skewed claims data)
- **Neural network** (MLPRegressor)

The central finding is a classic modeling trade-off: the linear model achieved the best MAE, but this result was misleading. On mean Tweedie deviance — the proper scoring rule for this type of data — both the Tweedie model and the neural network performed dramatically better.

## Key Results

| Model              | MAE  | RMSE | Tweedie Deviance (p=1.9) |
|--------------------|------|------|---------------------------|
| Linear (log1p)     | 154  | 7161 | ~27.4 million             |
| Best Tweedie       | 269  | 7159 | 38.1                      |
| Neural Net         | 293  | 7159 | 37.6                      |

The linear model’s strong MAE came from predicting near zero on a dataset where ~95% of policies have no claims. Tweedie deviance revealed that it failed to capture the actual claim distribution.

## Discussion & Model Choice

**Interpretability vs. raw predictive power**

- **Tweedie regression** is the strongest choice when interpretability and alignment with the data-generating process matter. Coefficients (or the linear predictor) have a clear meaning, the model explicitly handles zero inflation through the Poisson-Gamma mixture, and mean Tweedie deviance is the proper evaluation metric. For pricing work where regulators, actuaries, or stakeholders need to understand the model, Tweedie (or a GLM more broadly) is usually preferred.

- **Neural networks** (and other high-capacity models) are the better direction when the goal is maximum predictive accuracy. They can capture complex interactions and non-linearities automatically, but they are black-box models and require more care with calibration and explanation.

**Other models worth testing**

- **Two-part frequency-severity model**: Separately model claim frequency (e.g., Poisson or negative binomial) and claim severity (e.g., Gamma), then multiply the predictions. This is a classic actuarial approach and often performs competitively with Tweedie while remaining interpretable.
- **Gradient boosting machines** (XGBoost, LightGBM, CatBoost) with a Tweedie objective — frequently the strongest pure predictive performers on this type of data.
- **More advanced neural architectures** or embedding-based models for high-cardinality categoricals.
- **Ordinary GLM with log link** on a transformed target as an additional transparent baseline.

In this project the tuned Tweedie model and the neural net were close on Tweedie deviance, with the neural net slightly ahead. The linear model won on MAE only because it effectively predicted near zero. The practical takeaway is that the “best” model depends on whether the priority is interpretability (favor Tweedie) or raw predictive performance (favor neural nets or gradient boosting).

## Why Tweedie?

Pure premium data has two challenging features:
- A large point mass at zero (most policies have no claims)
- A long right tail of positive claim amounts

The Tweedie distribution with power between 1 and 2 is a Poisson-Gamma mixture that naturally handles both. In this project the best Tweedie model used **power = 1.9**.

## Skills Demonstrated

- Insurance / actuarial problem framing (pure premium, exposure weighting, frequency-severity thinking)
- Exploratory data analysis on zero-inflated, skewed targets
- Feature preprocessing with scikit-learn pipelines and ColumnTransformer
- Model comparison across linear, GLM (Tweedie), and neural network approaches
- Proper metric selection (MAE vs. mean Tweedie deviance)
- Hyperparameter tuning with GridSearchCV
- Model serialization and deployment with Streamlit
- Clear communication of modeling trade-offs

## Project Structure
```
├── app.py                          # Streamlit demo app
├── tweedie_pure_premium.pkl        # Saved best Tweedie model
├── pure_premium_modeling.ipynb     # Full analysis notebook
├── requirements.txt
└── README.md
```

## View the Streamlit App

Use the interactive demo to enter policy details and get a pure premium prediction from the tuned Tweedie model (power=1.9).

[Launch the Pure Premium Predictor](https://insurance-pure-premium-tweedie.streamlit.app/)
