"""Model definitions: stacked LSTM, Simple RNN and a Linear Regression baseline."""
import numpy as np
from sklearn.linear_model import LinearRegression


def _keras():
    # Imported lazily so the data pipeline and tests work without TensorFlow installed.
    from tensorflow import keras
    return keras


def build_lstm(window, n_features, lr=1e-3):
    keras = _keras()
    L = keras.layers
    model = keras.Sequential([
        L.Input(shape=(window, n_features)),
        L.LSTM(128, return_sequences=True),
        L.Dropout(0.2),
        L.LSTM(64),
        L.Dropout(0.2),
        L.Dense(32, activation="relu"),
        L.Dense(1),
    ], name="stacked_lstm")
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="mse")
    return model


def build_simple_rnn(window, n_features, lr=1e-3):
    keras = _keras()
    L = keras.layers
    model = keras.Sequential([
        L.Input(shape=(window, n_features)),
        L.SimpleRNN(128, return_sequences=True),
        L.Dropout(0.2),
        L.SimpleRNN(64),
        L.Dropout(0.2),
        L.Dense(32, activation="relu"),
        L.Dense(1),
    ], name="simple_rnn")
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="mse")
    return model


def get_callbacks():
    keras = _keras()
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
    ]


def fit_model(model, ds, epochs=100, batch_size=32, verbose=1):
    return model.fit(
        ds.X_train, ds.y_train,
        validation_data=(ds.X_val, ds.y_val),
        epochs=epochs, batch_size=batch_size,
        callbacks=get_callbacks(), shuffle=False, verbose=verbose,
    )


def fit_linear_regression(ds):
    """Baseline: Linear Regression on the flattened window."""
    lr = LinearRegression()
    lr.fit(ds.X_train.reshape(len(ds.X_train), -1), ds.y_train)
    return lr


def predict_linear(lr, X):
    return lr.predict(X.reshape(len(X), -1))
