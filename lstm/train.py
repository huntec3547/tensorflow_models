from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard, CSVLogger

def train_model(model, X_train, y_train):
    try:
        early_stopping = EarlyStopping(monitor='val_loss', patience=10)
        # Callback to save the model periodically
        model_checkpoint = ModelCheckpoint('./model/best_model.h5', save_best_only=True, monitor='val_loss')

        # Callback to reduce learning rate when a metric has stopped improving
        reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=5)

        # Callback for TensorBoard
        tensorboard = TensorBoard(log_dir='./logs')

        # Callback to log details to a CSV file
        csv_logger = CSVLogger('training_log.csv')

        # Combining all callbacks
        callbacks_list = [early_stopping, model_checkpoint, reduce_lr, tensorboard, csv_logger]

        # Fit the model with the callbacks
        history = model.fit(X_train, y_train, epochs=100, batch_size=25, validation_split=0.2, callbacks=callbacks_list)
        return history   
     
    except Exception as e:
        print(e)    
