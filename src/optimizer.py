"""
Optimization Algorithms from Scratch
Implementation of Custom Optimization Algorithms from Scratch:
- Loss Functions: Mean Squared Error (MSE), Mean Absolute Error (MAE)
- Batch Gradient Descent (BGD)
- Stochastic Gradient Descent (SGD)
- Mini-batch Gradient Descent (MBGD)
- Convergence trajectory tracking and comparison
"""

import numpy as np

def mean_squared_error(y_true, y_pred):
    """Calculates Mean Squared Error loss."""
    return float(np.mean((y_true - y_pred) ** 2))

def mean_absolute_error(y_true, y_pred):
    """Calculates Mean Absolute Error loss."""
    return float(np.mean(np.abs(y_true - y_pred)))

def batch_gradient_descent(X, y, learning_rate=0.01, epochs=100):
    """
    Batch Gradient Descent: Updates model weights using the entire dataset per epoch.
    Model: y = w1 * x1 + ... + wn * xn + b
    """
    n_samples, n_features = X.shape
    weights = np.zeros(n_features)
    bias = 0.0
    loss_history = []
    
    for epoch in range(epochs):
        # Forward pass
        y_pred = np.dot(X, weights) + bias
        loss = mean_squared_error(y, y_pred)
        loss_history.append(loss)
        
        # Gradients over entire batch
        dw = -(2 / n_samples) * np.dot(X.T, (y - y_pred))
        db = -(2 / n_samples) * np.sum(y - y_pred)
        
        # Gradient update
        weights -= learning_rate * dw
        bias -= learning_rate * db
        
    return {
        "algorithm": "Batch Gradient Descent",
        "weights": weights,
        "bias": bias,
        "loss_history": loss_history,
        "final_loss": round(loss_history[-1], 4)
    }

def stochastic_gradient_descent(X, y, learning_rate=0.01, epochs=100):
    """
    Stochastic Gradient Descent (SGD): Updates weights for every single training instance.
    """
    n_samples, n_features = X.shape
    weights = np.zeros(n_features)
    bias = 0.0
    loss_history = []
    
    for epoch in range(epochs):
        indices = np.random.permutation(n_samples)
        for i in indices:
            xi = X[i:i+1]
            yi = y[i:i+1]
            y_pred_i = np.dot(xi, weights) + bias
            
            dw = -2 * np.dot(xi.T, (yi - y_pred_i))
            db = -2 * np.sum(yi - y_pred_i)
            
            weights -= learning_rate * dw.flatten()
            bias -= learning_rate * db
            
        # Compute epoch loss
        current_loss = mean_squared_error(y, np.dot(X, weights) + bias)
        loss_history.append(current_loss)
        
    return {
        "algorithm": "Stochastic Gradient Descent (SGD)",
        "weights": weights,
        "bias": bias,
        "loss_history": loss_history,
        "final_loss": round(loss_history[-1], 4)
    }

def mini_batch_gradient_descent(X, y, batch_size=32, learning_rate=0.01, epochs=100):
    """
    Mini-Batch Gradient Descent: Updates weights using mini-batches of size 'batch_size'.
    """
    n_samples, n_features = X.shape
    weights = np.zeros(n_features)
    bias = 0.0
    loss_history = []
    
    for epoch in range(epochs):
        indices = np.random.permutation(n_samples)
        X_shuffled = X[indices]
        y_shuffled = y[indices]
        
        for i in range(0, n_samples, batch_size):
            X_batch = X_shuffled[i:i+batch_size]
            y_batch = y_shuffled[i:i+batch_size]
            b_size = len(X_batch)
            
            y_pred_b = np.dot(X_batch, weights) + bias
            dw = -(2 / b_size) * np.dot(X_batch.T, (y_batch - y_pred_b))
            db = -(2 / b_size) * np.sum(y_batch - y_pred_b)
            
            weights -= learning_rate * dw
            bias -= learning_rate * db
            
        current_loss = mean_squared_error(y, np.dot(X, weights) + bias)
        loss_history.append(current_loss)
        
    return {
        "algorithm": f"Mini-Batch GD (Batch={batch_size})",
        "weights": weights,
        "bias": bias,
        "loss_history": loss_history,
        "final_loss": round(loss_history[-1], 4)
    }

if __name__ == "__main__":
    from etl_pipeline import query_warehouse
    df = query_warehouse('SELECT "PM2.5", PM10, AQI FROM city_air_quality WHERE City=\'Ahmedabad\' LIMIT 500')
    # Standardize features for gradient stability
    X = df[['PM2.5', 'PM10']].values
    X_norm = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-8)
    y = df['AQI'].values
    y_norm = (y - np.mean(y)) / (np.std(y) + 1e-8)
    
    bgd = batch_gradient_descent(X_norm, y_norm, learning_rate=0.05, epochs=50)
    print("BGD Final Loss:", bgd["final_loss"])
