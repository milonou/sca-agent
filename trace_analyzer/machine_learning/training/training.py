import os
import numpy as np
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from trace_analyzer.core.logging_utils import setup_logger
from trace_analyzer.core.config import PATHS, ATTACKS
from sklearn.pipeline import Pipeline

from trace_analyzer.preprocessing import preprocessing

# Deep Learning Framework imports
# Try TensorFlow first, then PyTorch as fallback
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, Dense, Flatten, Dropout
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping
    TENSORFLOW_AVAILABLE = True
    logger = setup_logger(__name__)
    # logger.info("TensorFlow is available for CNN training")
except ImportError:
    TENSORFLOW_AVAILABLE = False
    logger = setup_logger(__name__)
    logger.warning("TensorFlow not available for CNN training")

# Try PyTorch as alternative
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    PYTORCH_AVAILABLE = True
    if not TENSORFLOW_AVAILABLE:
        logger = setup_logger(__name__)
        logger.info("PyTorch is available as CNN framework alternative")
except ImportError:
    PYTORCH_AVAILABLE = False
    if not TENSORFLOW_AVAILABLE:
        logger = setup_logger(__name__)
        logger.warning("Neither TensorFlow nor PyTorch available. CNN training will fall back to MLP.")

# Set the preferred CNN framework
CNN_FRAMEWORK_AVAILABLE = TENSORFLOW_AVAILABLE or PYTORCH_AVAILABLE


logger = setup_logger(__name__)

class AttackTrainer:

    def __init__(self, dataset, attack_settings):
        self.dataset = dataset
        self.attack_settings = attack_settings or {}


    def train_cnn(self):
        """Train and evaluate a Convolutional Neural Network model."""
        if not CNN_FRAMEWORK_AVAILABLE:
            logger.warning("Neither TensorFlow nor PyTorch available. CNN training will fall back to MLP.")
            return self.train_mlp()
            
        # Choose framework: TensorFlow preferred, PyTorch as fallback
        if TENSORFLOW_AVAILABLE:
            return self._train_cnn_tensorflow()
        elif PYTORCH_AVAILABLE:
            return self._train_cnn_pytorch()
    
    def _train_cnn_tensorflow(self):
        """Train CNN using TensorFlow/Keras."""
        X_train, X_test, y_train, y_test = preprocessing.ecc_training_preprocess(self.dataset)
        logger.info(f"Training CNN model with TensorFlow. Settings: {self.attack_settings}")

        # Get default CNN settings from config
        cnn_defaults = ATTACKS['SETTINGS']['SCA-ML-CNN']
        
        # Extract CNN-specific parameters with config defaults
        num_layers = self.attack_settings.get('layers', cnn_defaults['layers'])
        filters_list = self.attack_settings.get('filters', cnn_defaults['filters'])
        kernel_size = self.attack_settings.get('kernel_size', cnn_defaults['kernel_size'])
        epochs = self.attack_settings.get('epochs', cnn_defaults['epochs'])
        batch_size = self.attack_settings.get('batch_size', cnn_defaults['batch_size'])
        learning_rate = self.attack_settings.get('learning_rate', cnn_defaults['learning_rate'])
        
        # Ensure we have enough filter values for the number of layers
        if len(filters_list) < num_layers:
            # Repeat the last filter value if we don't have enough
            filters_list = filters_list + [filters_list[-1]] * (num_layers - len(filters_list))
        
        # Reshape data for Keras Conv1D: (batch, timesteps, channels/features).
        # For SCA feature vectors we treat each feature as a "timestep".
        X_train_cnn = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
        X_test_cnn = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
        
        logger.info(f"CNN input shape: {X_train_cnn.shape}")
        
        # Build CNN model
        model = Sequential()
        
        # Keras Conv1D operates on the "timesteps" dimension (axis=1). When the feature vector
        # is small (e.g., 5 features), repeated conv+pool can quickly collapse the length and
        # cause negative/invalid output sizes. We use padding='same' and only apply pooling
        # when the current length supports it.
        current_length = int(X_train_cnn.shape[1])
        effective_kernel = int(kernel_size)
        if current_length < effective_kernel:
            logger.warning(
                "CNN kernel_size=%s is larger than input length=%s; clamping kernel_size to %s",
                kernel_size, current_length, current_length
            )
            effective_kernel = max(1, current_length)

        # Prefer an explicit Input layer to avoid Keras warnings about passing input_shape to Conv1D.
        model.add(Input(shape=(X_train_cnn.shape[1], 1)))
        # First convolutional layer
        model.add(
            Conv1D(
                filters=filters_list[0],
                kernel_size=effective_kernel,
                activation='relu',
                padding='same',
            )
        )
        if current_length >= 2:
            model.add(MaxPooling1D(pool_size=2))
            current_length = max(1, current_length // 2)
        
        # Additional convolutional layers
        for i in range(1, num_layers):
            model.add(
                Conv1D(
                    filters=filters_list[i],
                    kernel_size=effective_kernel,
                    activation='relu',
                    padding='same',
                )
            )
            if current_length >= 2:
                model.add(MaxPooling1D(pool_size=2))
                current_length = max(1, current_length // 2)
            model.add(Dropout(0.2))  # Add dropout for regularization
        
        # Flatten and add dense layers
        model.add(Flatten())
        model.add(Dense(128, activation='relu'))
        model.add(Dropout(0.5))
        model.add(Dense(64, activation='relu'))
        model.add(Dense(1, activation='sigmoid'))  # Binary classification
        
        # Compile model
        model.compile(optimizer=Adam(learning_rate=learning_rate),
                     loss='binary_crossentropy',
                     metrics=['accuracy'])
        
        logger.info(f"CNN model summary:")
        model.summary()
        
        # Early stopping to prevent overfitting
        early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        
        # Train model
        history = model.fit(X_train_cnn, y_train,
                           batch_size=batch_size,
                           epochs=epochs,
                           validation_data=(X_test_cnn, y_test),
                           callbacks=[early_stopping],
                           verbose=1)

        return model

    def _train_cnn_pytorch(self):
        """Train CNN using PyTorch."""
        X_train, X_test, y_train, y_test = preprocessing.ecc_training_preprocess(self.dataset)
        logger.info(f"Training CNN model with PyTorch. Settings: {self.attack_settings}")

        # Get default CNN settings from config
        cnn_defaults = ATTACKS['SETTINGS']['SCA-ML-CNN']
        
        # Extract CNN-specific parameters with config defaults
        num_layers = self.attack_settings.get('layers', cnn_defaults['layers'])
        filters_list = self.attack_settings.get('filters', cnn_defaults['filters'])
        kernel_size = self.attack_settings.get('kernel_size', cnn_defaults['kernel_size'])
        epochs = self.attack_settings.get('epochs', cnn_defaults['epochs'])
        batch_size = self.attack_settings.get('batch_size', cnn_defaults['batch_size'])
        learning_rate = self.attack_settings.get('learning_rate', cnn_defaults['learning_rate'])
        
        # Ensure we have enough filter values for the number of layers
        if len(filters_list) < num_layers:
            # Repeat the last filter value if we don't have enough
            filters_list = filters_list + [filters_list[-1]] * (num_layers - len(filters_list))
        
        # Reshape data for CNN (samples, timesteps, features)
        # For side-channel analysis, we treat each feature as a time step
        X_train_cnn = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
        X_test_cnn = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
        
        logger.info(f"CNN input shape: {X_train_cnn.shape}")
        
        # Define PyTorch CNN model
        class CNN(nn.Module):
            def __init__(self, input_length, num_filters):
                super(CNN, self).__init__()
                self.conv1 = nn.Conv1d(1, num_filters, kernel_size=kernel_size, padding=1)
                self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
                self.dropout = nn.Dropout(0.2)
                
                # Calculate the size after convolution and pooling
                conv_output_length = (input_length + 2 - kernel_size + 1) // 2
                self.fc1 = nn.Linear(num_filters * conv_output_length, 128)
                self.fc2 = nn.Linear(128, 64)
                self.fc3 = nn.Linear(64, 1)

            def forward(self, x):
                x = self.pool(F.relu(self.conv1(x)))
                x = self.dropout(x)
                x = x.view(x.size(0), -1)  # Flatten
                x = F.relu(self.fc1(x))
                x = F.dropout(x, p=0.5, training=self.training)
                x = F.relu(self.fc2(x))
                x = torch.sigmoid(self.fc3(x))  # Sigmoid for binary classification
                return x

        # Create model instance
        model = CNN(X_train_cnn.shape[2], filters_list[0])
        criterion = nn.BCELoss()  # Binary cross-entropy
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)

        # Convert data to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train_cnn)
        y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1) # Ensure y is 2D for BCEWithLogitsLoss
        X_test_tensor = torch.FloatTensor(X_test_cnn)
        y_test_tensor = torch.FloatTensor(y_test).unsqueeze(1)

        # Create DataLoader
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        # Training loop
        model.train()
        for epoch in range(epochs):
            running_loss = 0.0
            for i, (inputs, labels) in enumerate(train_loader):
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item()
                
                if (i + 1) % 50 == 0:  # Log every 50 batches
                    logger.info(f'Epoch [{epoch+1}/{epochs}], Step [{i+1}/{len(train_loader)}], Loss: {running_loss/50:.4f}')
                    running_loss = 0.0

        return model

    def train_rf(self):
        # Get default RF settings from config
        logger.info(f"Training RF with settings: {self.attack_settings}")
        rf_defaults = ATTACKS['SETTINGS']['SCA-ML-RF']
        
        # Get RF parameters with config defaults
        depth = self.attack_settings.get('max_depth', rf_defaults['max_depth'])
        trees = self.attack_settings.get('n_estimators', rf_defaults['n_estimators'])
        random_state = self.attack_settings.get('random_state', rf_defaults['random_state'])
 
        logger.info(f"Training RF with depth: {depth} and trees: {trees}")
        attributes_train, attributes_test, labels_train, labels_test = preprocessing.ecc_training_preprocess(self.dataset)
 
        chart_output = []
         
        logger.info("Cross-validating...")
 
         # Cross-validation sweep range can be configured; defaults to 10..100 step 10
        rf_cv_start = rf_defaults.get('cv_trees_start', 10)
        rf_cv_stop = rf_defaults.get('cv_trees_stop', 110)
        rf_cv_step = rf_defaults.get('cv_trees_step', 10)
        logger.info(f"RF CV sweep: start={rf_cv_start}, stop={rf_cv_stop}, step={rf_cv_step}")
 
        best_mean = float('-inf')
        best_n = None
        for n_est in range(rf_cv_start, rf_cv_stop, rf_cv_step):
            rf_candidate = RandomForestClassifier(
                n_estimators=n_est,
                random_state=random_state,
                max_depth=depth,
                n_jobs=-1,
            )
            scores = cross_val_score(rf_candidate, attributes_train, labels_train, cv=5)
            mean_score = float(scores.mean())
            chart_output.append("(%d,%0.1f)" % (n_est, mean_score * 100))
            if mean_score > best_mean:
                best_mean = mean_score
                best_n = n_est
 
        logger.info("Random Forest Cross-Validation Chart output ")
        print('[%s]' % ', '.join(map(str, chart_output)))

        # Fit final model using the best n_estimators discovered by CV
        final_n = best_n if best_n is not None else trees
        logger.info(f"Training final RF model with n_estimators={final_n} (best CV mean={best_mean:.4f})")
        rf_classifier = RandomForestClassifier(
            n_estimators=final_n,
            random_state=random_state,
            max_depth=depth,
            n_jobs=-1,
        )
        rf_classifier.fit(attributes_train, labels_train)
        return rf_classifier

    def train_svm(self):
        """Train and evaluate a Support Vector Machine model."""
        X_train, X_test, y_train, y_test = preprocessing.ecc_training_preprocess(self.dataset)
        logger.info(f"Training SVM model with settings: {self.attack_settings}")

        # Get default SVM settings from config
        svm_defaults = ATTACKS['SETTINGS']['SCA-ML-SVM']
        
        # Extract SVM-specific parameters with config defaults
        kernel = self.attack_settings.get('kernel', svm_defaults['kernel'])
        C = self.attack_settings.get('C', svm_defaults['C'])
        gamma = self.attack_settings.get('gamma', svm_defaults['gamma'])
        
        # Use a pipeline to scale data, which is standard for SVM
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('svm', SVC(kernel=kernel, C=C, gamma=gamma, probability=True))
        ])

        pipeline.fit(X_train, y_train)
        return pipeline

    def train_mlp(self):
        """Train and evaluate a Multi-Layer Perceptron model."""
        X_train, X_test, y_train, y_test = preprocessing.ecc_training_preprocess(self.dataset)
        logger.info(f"Training MLP model with settings: {self.attack_settings}")

        # Get default MLP settings from config
        mlp_defaults = ATTACKS['SETTINGS']['SCA-ML-MLP']
        
        # Extract MLP-specific parameters with config defaults
        hidden_layer_sizes = tuple(self.attack_settings.get('hidden_layers', mlp_defaults['hidden_layers']))
        activation = self.attack_settings.get('activation', mlp_defaults['activation'])
        solver = self.attack_settings.get('solver', mlp_defaults['solver'])
        max_iter = self.attack_settings.get('max_iter', mlp_defaults['max_iter'])
        learning_rate = self.attack_settings.get('learning_rate', mlp_defaults['learning_rate'])
        learning_rate_init = self.attack_settings.get('learning_rate_init', mlp_defaults['learning_rate_init'])
        alpha = self.attack_settings.get('alpha', mlp_defaults['alpha'])
        # Convergence-related sensible defaults (overridable via settings)
        early_stopping = self.attack_settings.get('early_stopping', mlp_defaults.get('early_stopping', True))
        n_iter_no_change = self.attack_settings.get('n_iter_no_change', mlp_defaults.get('n_iter_no_change', 10))
        tol = self.attack_settings.get('tol', mlp_defaults.get('tol', 1e-4))
        validation_fraction = self.attack_settings.get('validation_fraction', mlp_defaults.get('validation_fraction', 0.1))
        random_state = self.attack_settings.get('random_state', mlp_defaults.get('random_state', 42))

        # Guard against UI passing a numeric learning_rate (should be a str)
        if isinstance(learning_rate, (int, float)):
            try:
                learning_rate_init = float(learning_rate)
            except Exception:
                pass
            learning_rate = mlp_defaults.get('learning_rate', 'constant')
         
        # Use a pipeline to scale data before feeding it to the MLP
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('mlp', MLPClassifier(
                hidden_layer_sizes=hidden_layer_sizes,
                activation=activation,
                solver=solver,
                max_iter=max_iter,
                learning_rate=learning_rate,
                learning_rate_init=learning_rate_init,
                alpha=alpha,
                early_stopping=early_stopping,
                n_iter_no_change=n_iter_no_change,
                tol=tol,
                validation_fraction=validation_fraction,
                random_state=random_state
            ))
        ])

        pipeline.fit(X_train, y_train)
        return pipeline

    def test_rf(self, model):
        """Test the provided Random Forest model."""
        _, X_test, _, y_test = preprocessing.ecc_training_preprocess(self.dataset)
        predictions = model.predict(X_test)
        return y_test, predictions

    def test_mlp(self, model):
        """Test the provided MLP model."""
        _, X_test, _, y_test = preprocessing.ecc_training_preprocess(self.dataset)
        predictions = model.predict(X_test)
        return y_test, predictions

    def test_svm(self, model):
        """Test the provided SVM model."""
        _, X_test, _, y_test = preprocessing.ecc_training_preprocess(self.dataset)
        # The model is a pipeline, so it handles scaling automatically
        predictions = model.predict(X_test)
        return y_test, predictions

    def test_cnn(self, model):
        """Test the provided CNN model."""
        if not TENSORFLOW_AVAILABLE:
            logger.warning("TensorFlow not available. CNN testing will fall back to MLP.")
            return self.test_mlp(model)
            
        _, X_test, _, y_test = preprocessing.ecc_training_preprocess(self.dataset)
        
        # Reshape data for CNN (samples, timesteps, features)
        X_test_cnn = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
        
        # Make predictions
        predictions_prob = model.predict(X_test_cnn)
        predictions = (predictions_prob > 0.5).astype(int).flatten()
        
        return y_test, predictions