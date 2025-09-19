import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, recall_score, confusion_matrix
from sklearn.utils import shuffle
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
import ast


# 1. Data Loading and Preprocessing
def load_and_preprocess_data(file_path):
    """Load data and perform preprocessing, including feature concatenation"""
    # Read CSV file
    df = pd.read_csv(file_path)

    # Parse feature columns (convert strings to numpy arrays)
    df['x_d'] = df['x_d'].apply(lambda x: np.array(ast.literal_eval(x)))
    df['x_t'] = df['x_t'].apply(lambda x: np.array(ast.literal_eval(x)))

    # Feature concatenation
    df['combined_features'] = df.apply(lambda row: np.concatenate([row['x_d'], row['x_t']]), axis=1)

    # Extract features and labels
    X = np.array(df['combined_features'].tolist())
    y = df['Label'].values

    # Data standardization
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Shuffle data
    X_shuffled, y_shuffled = shuffle(X_scaled, y, random_state=42)

    return train_test_split(X_shuffled, y_shuffled, test_size=0.2, random_state=42, stratify=y_shuffled)


# 2. Model Definition
def build_models(input_dim, num_classes):
    """Construct all prediction models"""
    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)

    # Logistic Regression
    lr = LogisticRegression(solver='liblinear', max_iter=1000, random_state=42)

    # Support Vector Machine
    svm = SVC(kernel='poly', C=1.0, degree=50, gamma='scale', probability=True, random_state=42)

    # Fully Connected Neural Network
    def build_fcnn():
        model = Sequential([
            Dense(1024, activation='relu', input_dim=input_dim),
            BatchNormalization(),
            Dropout(0.2),

            Dense(512, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),

            Dense(256, activation='relu'),
            BatchNormalization(),
            Dropout(0.2)
        ])

        # Set output layer based on number of classes
        if num_classes == 1:
            model.add(Dense(1, activation='sigmoid'))
            model.compile(optimizer=Adam(learning_rate=1e-4),
                          loss='binary_crossentropy',
                          metrics=['accuracy'])
        else:
            model.add(Dense(num_classes, activation='softmax'))
            model.compile(optimizer=Adam(learning_rate=1e-4),
                          loss='categorical_crossentropy',
                          metrics=['accuracy'])
        return model

    return {
        'rf': rf,
        'lr': lr,
        'svm': svm,
        'fcnn': build_fcnn
    }


# 3. Model Training and Hyperparameter Optimization
def train_models(models, X_train, y_train, num_classes):
    """Train all models and optimize hyperparameters using grid search"""
    trained_models = {}

    # Define cross-validation strategy
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Train traditional machine learning models
    for name, model in models.items():
        if name == 'fcnn':
            continue  # Handle neural network separately

        print(f"Training {name} model...")
        # Simple grid search (can be expanded as needed)
        param_grid = {}
        if name == 'rf':
            param_grid = {'n_estimators': [50, 100, 200]}
        elif name == 'lr':
            param_grid = {'C': [0.1, 1, 10]}
        elif name == 'svm':
            param_grid = {'C': [0.1, 1, 10]}

        grid_search = GridSearchCV(model, param_grid, cv=cv, scoring='roc_auc', n_jobs=-1)
        grid_search.fit(X_train, y_train)

        print(f"{name} best parameters: {grid_search.best_params_}")
        trained_models[name] = grid_search.best_estimator_

    # Train neural network
    print("Training FCNN model...")
    fcnn = models['fcnn']()
    y_train_fcnn = to_categorical(y_train, num_classes=num_classes) if num_classes > 1 else y_train

    # Early stopping to prevent overfitting
    from tensorflow.keras.callbacks import EarlyStopping
    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    fcnn.fit(
        X_train, y_train_fcnn,
        epochs=150,
        batch_size=128,
        validation_split=0.1,
        callbacks=[early_stopping],
        verbose=1
    )
    trained_models['fcnn'] = fcnn

    return trained_models


# 4. Ensemble Prediction
def ensemble_predict(models, X, num_classes):
    """Fuse prediction results from multiple models using weighted voting"""
    # Get prediction probabilities from each model
    predictions = {}

    for name, model in models.items():
        if name == 'fcnn':
            if num_classes == 1:
                pred = model.predict(X).ravel()
            else:
                pred = model.predict(X)[:, 1]  # Take positive class probability
        else:
            pred = model.predict_proba(X)[:, 1]  # Take positive class probability
        predictions[name] = pred

    # Simple weighting (can be dynamically adjusted based on validation set performance in practice)
    # Equal weights used here, modify as needed
    weights = {
        'rf': 0.75,
        'lr': 0.15,
        'svm': 0.05,
        'fcnn': 0.05
    }

    # Calculate weighted average
    final_pred = np.zeros_like(predictions['rf'])
    for name, pred in predictions.items():
        final_pred += pred * weights[name]

    return final_pred, predictions


# 5. Performance Evaluation
def evaluate_performance(y_true, y_pred_proba):
    """Calculate and print various performance metrics"""
    # Calculate AUC
    auc = roc_auc_score(y_true, y_pred_proba)

    # Calculate AUPR
    aupr = average_precision_score(y_true, y_pred_proba)

    # Calculate Recall and Specificity (using 0.5 as threshold)
    y_pred = (y_pred_proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    recall = recall_score(y_true, y_pred)
    specificity = tn / (tn + fp)

    # Print results
    print("\nPerformance evaluation results:")
    print(f"AUC: {auc:.4f}")
    print(f"AUPR: {aupr:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"Specificity: {specificity:.4f}")

    return {
        'auc': auc,
        'aupr': aupr,
        'recall': recall,
        'specificity': specificity
    }


# Main function
def main():
    # Load and preprocess data
    print("Loading and preprocessing data...")
    X_train, X_test, y_train, y_test = load_and_preprocess_data('result/output.csv')

    # Determine number of classes
    num_classes = len(np.unique(y_train))
    print(f"Detected {num_classes} classes")

    # Build models
    input_dim = X_train.shape[1]
    models = build_models(input_dim, num_classes)

    # Train models
    trained_models = train_models(models, X_train, y_train, num_classes)

    # Make predictions
    print("Making predictions...")
    final_pred, individual_preds = ensemble_predict(trained_models, X_test, num_classes)

    # Evaluate ensemble model performance
    ensemble_metrics = evaluate_performance(y_test, final_pred)

    # Evaluate individual model performance
    print("\nIndividual model performance:")
    for name, pred in individual_preds.items():
        print(f"\n{name} model:")
        evaluate_performance(y_test, pred)


if __name__ == "__main__":
    main()
