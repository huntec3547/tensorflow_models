from keras.layers import Input, BatchNormalization, Flatten, LSTM, AdditiveAttention, Multiply, Dense, Dropout
from keras.models import Model


def build_model(X_train):
    inputs = Input(shape=(X_train.shape[1], 1))

    #LSTM layers
    lstm1 = LSTM(units=50, return_sequences=True)(inputs)
    lstm2 = LSTM(units=50, return_sequences=True)(inputs)

    #Self-attention mechanism
    attention = AdditiveAttention(name='attention_weight')
    attention_result = attention([lstm1, lstm2])
    multiply_result = Multiply()([lstm2, attention_result])

    #Flatten and final layers 
    flatten = Flatten()(multiply_result)
    dropout = Dropout(0.2)(flatten)
    batch_norm = BatchNormalization()(dropout)
    outputs = Dense(1)(batch_norm)

    # Create model
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam', loss='mean_squared_error')
    model.summary()
    return model