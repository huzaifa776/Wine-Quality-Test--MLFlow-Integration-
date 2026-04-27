# Wine Quality Prediction with MLflow Integration

## 🚀 Overview
This project demonstrates how to build a deep learning model to predict the quality of white wine. It highlights the integration of **TensorFlow/Keras** for model building, **Hyperopt** for hyperparameter tuning, and **MLflow** for robust experiment tracking and model management. 

## 🛠️ Features & Workflow
* **Data Processing**: Loads the `winequality-white.csv` dataset and splits it into training, validation, and testing sets (80/20 split strategy). 
* **Model Architecture**: Utilizes a Keras `Sequential` neural network featuring a `Normalization` layer (adapted to the training data's mean and variance), a hidden `Dense` layer with 64 units (ReLU activation), and a single-unit `Dense` output layer for regression.
* **Hyperparameter Tuning**: Leverages the `Hyperopt` library (Tree-structured Parzen Estimator approach) to search for the optimal Stochastic Gradient Descent (SGD) learning rate (`lr`) and `momentum` over multiple trials.
* **Experiment Tracking**: Uses `MLflow` to automatically log run parameters, track the validation Root Mean Squared Error (`val_rmse`), and securely save the model artifacts (including the explicit schema/tensor specifications) in the local `mlruns` directory.

## 📊 Dataset
The model is trained on the `winequality-white.csv` dataset. It evaluates physicochemical properties to predict the `quality` rating. The features include:
* fixed acidity
* volatile acidity
* citric acid
* residual sugar
* chlorides
* free sulfur dioxide
* total sulfur dioxide
* density
* pH
* sulphates
* alcohol

## 📦 Dependencies
To run this notebook, ensure you have the following Python packages installed:
* `pandas`
* `numpy`
* `scikit-learn`
* `tensorflow` / `keras`
* `hyperopt`
* `mlflow`

## 💡 Usage
1. Clone the repository and ensure `winequality-white.csv` is in the same directory as the notebook.
2. Open and run `wine-quality.ipynb` sequentially. 
3. The script will initialize an MLflow experiment named `Wine_Quality_Prediction_Hyperopt_MLflow`.
4. After the notebook finishes executing the Hyperopt trials, you can view the logged metrics, parameters, and models by running the MLflow UI in your terminal:
   ```bash
   mlflow ui
   ```
5. Navigate to `http://localhost:5000` in your browser to compare the different training runs and access the saved model artifacts.
