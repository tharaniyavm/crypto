from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import MinMaxScaler

try:
    import tensorflow as tf
    from tensorflow.keras import Model
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.layers import (
        Add,
        Dense,
        Dropout,
        Embedding,
        GlobalAveragePooling1D,
        Input,
        LayerNormalization,
        MultiHeadAttention,
    )
except ImportError:
    st.error("TensorFlow is required to run this app. Please install it with: pip install tensorflow")
    st.stop()


st.set_page_config(page_title="Bitcoin Transformer Forecaster", page_icon="🪙", layout="wide")
st.title("🪙 Bitcoin Transformer Multi-Horizon Forecasting")
st.markdown(
    "Train a **Transformer encoder** to forecast Bitcoin prices 1, 3, and 7 days "
    "ahead from historical price windows."
)

st.sidebar.header("📥 Data & Model Parameters")
uploaded_file = st.sidebar.file_uploader("Upload bitcoin.csv", type=["csv"])
window_size = st.sidebar.slider("Lookback Window (days)", 7, 60, 14)
train_split = st.sidebar.slider("Training Data Ratio", 0.5, 0.9, 0.8)
epochs = st.sidebar.slider("Training Epochs", 5, 100, 20)
batch_size = st.sidebar.selectbox("Batch Size", [16, 32, 64], index=1)


def parse_date(value):
    value = str(value).strip()
    if "-" in value:
        parsed = pd.to_datetime(value, format="%m-%d-%Y", errors="coerce")
        if pd.isna(parsed):
            parsed = pd.to_datetime(value, format="%d-%m-%Y", errors="coerce")
        return parsed
    if "/" in value:
        parsed = pd.to_datetime(value, format="%m/%d/%Y", errors="coerce")
        if pd.isna(parsed):
            parsed = pd.to_datetime(value, format="%d/%m/%Y", errors="coerce")
        return parsed
    return pd.to_datetime(value, errors="coerce")


def load_and_preprocess(file):
    df = pd.read_csv(file)
    if not {"Date", "Price"}.issubset(df.columns):
        raise ValueError("The CSV must contain `Date` and `Price` columns.")

    df["Date"] = pd.to_datetime(df["Date"].map(parse_date), errors="coerce")
    df["Price"] = pd.to_numeric(
        df["Price"].astype(str).str.replace(r"[$,\s]", "", regex=True),
        errors="coerce",
    )
    df = df.dropna(subset=["Date", "Price"])
    duplicate_count = int(df["Date"].duplicated(keep="first").sum())
    df = (
        df.drop_duplicates(subset="Date", keep="first")
        .sort_values("Date")
        .reset_index(drop=True)
    )
    if df.empty:
        raise ValueError("No rows with valid dates and prices were found in the CSV.")
    return df, duplicate_count


def create_datasets(series, lookback):
    X, y, target_starts, target_ends = [], [], [], []
    for start in range(len(series) - lookback - 7 + 1):
        first_target = start + lookback
        last_target = first_target + 6
        X.append(series[start:first_target])
        y.append(series[[first_target, first_target + 2, last_target]])
        target_starts.append(first_target)
        target_ends.append(last_target)
    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.float32),
        np.asarray(target_starts),
        np.asarray(target_ends),
    )


def build_transformer(lookback):
    model_width = 64
    inputs = Input(shape=(lookback, 1))
    x = Dense(model_width)(inputs)

    positions = tf.expand_dims(tf.range(start=0, limit=lookback, delta=1), axis=0)
    position_embeddings = Embedding(input_dim=lookback, output_dim=model_width)(positions)
    x = Add()([x, position_embeddings])

    attention = MultiHeadAttention(
        num_heads=4,
        key_dim=model_width // 4,
        dropout=0.1,
    )(x, x)
    x = LayerNormalization(epsilon=1e-6)(Add()([x, attention]))

    feed_forward = Dense(model_width * 2, activation="relu")(x)
    feed_forward = Dropout(0.1)(feed_forward)
    feed_forward = Dense(model_width)(feed_forward)
    x = LayerNormalization(epsilon=1e-6)(Add()([x, feed_forward]))

    x = GlobalAveragePooling1D()(x)
    x = Dense(32, activation="relu")(x)
    outputs = Dense(3, name="horizon_forecasts")(x)
    return Model(inputs=inputs, outputs=outputs)


data_path = Path(__file__).resolve().parents[1] / "bitcoin.csv"
data_source = uploaded_file if uploaded_file is not None else data_path

if uploaded_file is None and not data_path.exists():
    st.info("Upload a Bitcoin CSV to get started. The file must contain `Date` and `Price` columns.")
    st.stop()

try:
    df, duplicate_count = load_and_preprocess(data_source)
except (OSError, ValueError, pd.errors.ParserError) as error:
    st.error(f"Could not load the Bitcoin data: {error}")
    st.stop()

if duplicate_count:
    st.warning(f"Removed {duplicate_count:,} duplicate-date row(s), keeping the first price for each date.")

st.success(
    f"Loaded {len(df):,} daily observations from "
    f"{df['Date'].min():%Y-%m-%d} through {df['Date'].max():%Y-%m-%d}."
)
with st.expander("👀 View processed dataset"):
    st.dataframe(df, width="stretch")

st.sidebar.subheader("📅 Forecast Anchor")
selected_date = st.sidebar.date_input(
    "Choose baseline date",
    value=df["Date"].max().date(),
    min_value=df["Date"].min().date(),
    max_value=df["Date"].max().date(),
)

if len(df) < window_size + 7:
    st.error(f"At least {window_size + 7} valid daily observations are required for this lookback window.")
    st.stop()

prices = df["Price"].to_numpy(dtype=np.float64)
split_index = int(len(prices) * train_split)
if split_index <= window_size + 6 or split_index >= len(prices) - 7:
    st.error("The selected train split leaves too few samples for both training and evaluation.")
    st.stop()

scaler = MinMaxScaler()
scaler.fit(prices[:split_index].reshape(-1, 1))
scaled_prices = scaler.transform(prices.reshape(-1, 1)).flatten()
X, y, target_starts, target_ends = create_datasets(scaled_prices, window_size)
X = X.reshape((-1, window_size, 1))

train_mask = target_ends < split_index
test_mask = target_starts >= split_index
X_train, y_train = X[train_mask], y[train_mask]
X_test, y_test = X[test_mask], y[test_mask]

st.info(f"Training samples: **{len(X_train):,}** · Evaluation samples: **{len(X_test):,}**")
if len(X_train) == 0 or len(X_test) == 0:
    st.error("Not enough samples for the selected lookback window and train split.")
    st.stop()

if st.button("🚀 Train Transformer model", type="primary"):
    with st.spinner("Training the Transformer forecasting model..."):
        model = build_transformer(window_size)
        model.compile(optimizer="adam", loss="mse")
        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=batch_size,
            shuffle=False,
            callbacks=[EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)],
            verbose=0,
        )

    st.success("Training complete.")
    st.subheader("📉 Training and Validation Loss")
    loss_frame = pd.DataFrame(
        {
            "Training loss": history.history["loss"],
            "Validation loss": history.history["val_loss"],
        },
        index=pd.Index(range(1, len(history.history["loss"]) + 1), name="Epoch"),
    )
    st.line_chart(loss_frame)

    test_predictions = model.predict(X_test, verbose=0)
    actual_prices = scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(-1, 3)
    predicted_prices = scaler.inverse_transform(test_predictions.reshape(-1, 1)).reshape(-1, 3)

    st.subheader("📊 Horizon-wise Evaluation")
    horizon_labels = ["1-day", "3-day", "7-day"]
    errors = actual_prices - predicted_prices
    comparison = pd.DataFrame(
        {
            "MAE": np.mean(np.abs(errors), axis=0),
            "RMSE": np.sqrt(np.mean(np.square(errors), axis=0)),
        },
        index=pd.Index(horizon_labels, name="Forecast horizon"),
    )
    st.dataframe(comparison.style.format("${:,.2f}"), width="stretch")
    st.bar_chart(comparison[["MAE", "RMSE"]])

    st.subheader("📈 Held-out Forecast Comparison")
    test_target_starts = target_starts[test_mask]
    horizon_tabs = st.tabs(horizon_labels)
    for horizon, (days, tab) in enumerate(zip((1, 3, 7), horizon_tabs)):
        target_indices = test_target_starts + (days - 1)
        plot_data = pd.DataFrame(
            {
                "Actual": actual_prices[:, horizon],
                "Predicted": predicted_prices[:, horizon],
            },
            index=pd.DatetimeIndex(df["Date"].iloc[target_indices], name="Date"),
        )
        with tab:
            st.line_chart(plot_data)

    anchor = pd.Timestamp(selected_date)
    matching_rows = df.index[df["Date"] == anchor]
    st.subheader(f"🔮 Forecast from {anchor:%Y-%m-%d}")
    if matching_rows.empty:
        st.error("The selected date is missing from the dataset. Choose a date with an available observation.")
    else:
        anchor_index = int(matching_rows[0])
        if anchor_index < window_size - 1:
            st.error(f"Choose a date with at least {window_size} historical observations available.")
        else:
            baseline_price = prices[anchor_index]
            custom_window = scaled_prices[anchor_index - window_size + 1 : anchor_index + 1]
            forecast = model.predict(custom_window.reshape(1, window_size, 1), verbose=0)[0]
            forecast_prices = scaler.inverse_transform(forecast.reshape(-1, 1)).flatten()
            st.metric("Baseline Bitcoin price", f"${baseline_price:,.2f}")

            forecast_columns = st.columns(3)
            for horizon, (days, column) in enumerate(zip((1, 3, 7), forecast_columns)):
                delta = forecast_prices[horizon] - baseline_price
                column.metric(
                    f"{days}-day forecast · {(anchor + pd.Timedelta(days=days)):%Y-%m-%d}",
                    f"${forecast_prices[horizon]:,.2f}",
                    delta=f"-${abs(delta):,.2f}" if delta < 0 else f"+${delta:,.2f}",
                    delta_color="normal",
                )

            historical = df.iloc[max(0, anchor_index - window_size + 1):anchor_index + 1]
            forecast_dates = pd.DatetimeIndex(
                [anchor + pd.Timedelta(days=days) for days in (1, 3, 7)],
                name="Date",
            )
            forecast_plot = pd.DataFrame(
                {
                    "Historical price": np.append(
                        historical["Price"].to_numpy(),
                        [np.nan, np.nan, np.nan],
                    ),
                    "Forecast": np.append(
                        np.full(len(historical), np.nan),
                        forecast_prices,
                    ),
                },
                index=pd.DatetimeIndex(
                    list(historical["Date"]) + list(forecast_dates),
                    name="Date",
                ),
            )
            st.subheader("📈 Baseline Forecast Plot")
            st.line_chart(forecast_plot)