# Machine Learning and Forecasting

Four machine learning projects from my Applied AI & Analytics coursework at Singapore Polytechnic: classification, regression, clustering and time-series forecasting. Built with **Python, pandas, scikit-learn, Optuna and statsmodels**.

| Notebook | Question | Result |
| --- | --- | --- |
| [Machine failure](1-machine-failure-classification.ipynb) | Which factory machines are faulty? | Random Forest caught **154 of 203** faulty machines with 8 false alarms |
| [House prices](2-house-price-regression.ipynb) | What will a house sell for? | Gradient Boosting, R² **0.52**, RMSE about $122,600 |
| [Customer segmentation](3-customer-segmentation.ipynb) | What types of customers are there? | **4 segments** with K-Means, silhouette 0.357 |
| [Energy forecasting](4-energy-consumption-forecasting.ipynb) | How much electricity, gas and water will be used? | Electricity forecast error of **2.6%** (MAPE) |


## 1. Machine failure classification

I compared Logistic Regression, Decision Tree, KNN and Random Forest, then tuned them with grid and random search. The final Random Forest scored 99.05% accuracy, but only 3.4% of machines are faulty, so always predicting "normal" would already score about 96.6%. The number that matters more is recall on faulty machines: **76%**. Torque and rotation speed were the strongest predictors.

![Random Forest feature importance](images/machine-failure-feature-importance.png)

## 2. House price regression

I compared six regression models and tuned them with grid search, random search and Optuna. Optuna is scored with 5-fold cross-validation, so the test set stays unseen. Tuning gave no clear gain over the default Gradient Boosting model (RMSE about $118,700), and the test set only has 133 houses. House area was by far the most important feature.

![Gradient Boosting feature importance](images/house-price-feature-importance.png)

## 3. Customer segmentation

I compared K-Means, Gaussian Mixture and hierarchical clustering using silhouette, Davies–Bouldin and Calinski–Harabasz scores. K-Means with four clusters came out best on all three. The most useful segment to act on was a group of high earners who spend little.

![K-Means clusters shown with PCA](images/segmentation-clusters.png)

## 4. Energy consumption forecasting

I compared Seasonal Naive, Holt, Holt-Winters and SARIMA models using a time-ordered train, validation and test split, then forecast 60 months ahead. Final models were chosen on the validation set.

| Series | Model | Test error (MAPE) |
| --- | --- | --- |
| Electricity | Holt-Winters | **2.6%** |
| Gas | Holt-Winters | 11.9% |
| Water | Holt | 18.4% |

Electricity has a clear yearly pattern, so it forecasts well. Water has no stable pattern, and the model only captures its overall level.

![Electricity: actual vs predicted on the test period](images/forecast-electricity.png)

## Running the notebooks

The coursework datasets are not included. To rerun a notebook, place its CSV file in the same folder.
