import os
from .config import (WEIGHTS_SRCNN, WEIGHTS_DNCNN, WEIGHTS_RESNET, WEIGHTS_SERESNET, FIG_LOSS_CURVES)

from keras.models import Sequential, Model
from keras.layers import (Input, BatchNormalization, Conv2D, Activation, Lambda, Subtract, Conv2DTranspose, PReLU)
from keras.regularizers import l2
from keras.layers import Reshape, Dense, Flatten, Add, GlobalAveragePooling2D, Multiply
from keras.callbacks import ModelCheckpoint, EarlyStopping
from keras.optimizers import SGD, Adam
from scipy.io import loadmat
import keras.backend as K
import numpy as np
import math
from scipy import interpolate


def interpolation(noisy, SNR, Number_of_pilot, interp):
    num_samples = noisy.shape[0]
    noisy_image = np.zeros((num_samples, 72, 14, 2))

    noisy_image[:, :, :, 0] = np.real(noisy)
    noisy_image[:, :, :, 1] = np.imag(noisy)

    if (Number_of_pilot == 48):
        idx = [14*i for i in range(1, 72,6)]+[4+14*(i) for i in range(4, 72,6)]+[7+14*(i) for i in range(1, 72,6)]+[11+14*(i) for i in range(4, 72,6)]
    elif (Number_of_pilot == 16):
        idx= [4+14*(i) for i in range(1, 72,9)]+[9+14*(i) for i in range(4, 72,9)]
    elif (Number_of_pilot == 24):
        idx = [14*i for i in range(1,72,9)]+ [6+14*i for i in range(4,72,9)]+ [11+14*i for i in range(1,72,9)]
    elif (Number_of_pilot == 8):
      idx = [4+14*(i) for  i in range(5,72,18)]+[9+14*(i) for i in range(8,72,18)]
    elif (Number_of_pilot == 36):
      idx = [14*(i) for  i in range(1,72,6)]+[6+14*(i) for i in range(4,72,6)] + [11+14*i for i in range(1,72,6)]

    r = [x//14 for x in idx]
    c = [x%14 for x in idx]

    interp_noisy = np.zeros((num_samples, 72, 14, 2))

    for i in range(len(noisy)):
        z = [noisy_image[i,j,k,0] for j,k in zip(r,c)]
        if(interp == 'rbf'):
            f = interpolate.Rbf(np.array(r).astype(float), np.array(c).astype(float), z,function='gaussian')
            X , Y = np.meshgrid(range(72),range(14))
            z_intp = f(X, Y)
            interp_noisy[i,:,:,0] = z_intp.T

        z = [noisy_image[i,j,k,1] for j,k in zip(r,c)]
        if(interp == 'rbf'):
            f = interpolate.Rbf(np.array(r).astype(float), np.array(c).astype(float), z,function='gaussian')
            X , Y = np.meshgrid(range(72),range(14))
            z_intp = f(X, Y)
            interp_noisy[i,:,:,1] = z_intp.T

    interp_noisy = np.concatenate((interp_noisy[:,:,:,0], interp_noisy[:,:,:,1]),axis=0).reshape(2*num_samples, 72, 14, 1)

    return interp_noisy


def SRCNN_model():
    input_shape = (72,14,1)
    x = Input(shape = input_shape)
    c1 = Conv2D(filters=64, kernel_size=(9,9), padding='same', kernel_initializer='he_normal', activation='relu')(x)
    c2 = Conv2D(filters=32, kernel_size=(1,1), padding='same', kernel_initializer='he_normal', activation='relu')(c1)
    c3 = Conv2D(filters=1, kernel_size=(5,5), padding='same', kernel_initializer='he_normal')(c2)
    model = Model(inputs = x, outputs = c3)
    adam = Adam(lr=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-8)
    model.compile(optimizer=adam, loss='mean_squared_error', metrics=['mean_squared_error'])
    return model


def SRCNN_train(train_data, train_label, val_data, val_label, channel_model, num_pilots, SNR):
    srcnn_model = SRCNN_model()
    print(srcnn_model.summary())

    weight_path = os.path.join(WEIGHTS_SRCNN, f"SRCNN_{channel_model}_{num_pilots}_{SNR}.weights.h5")
    checkpoint = ModelCheckpoint(weight_path, monitor='val_loss', verbose=1, save_best_only=True,
                                  save_weights_only=True, mode='min')
    early_stop = EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True, verbose=1)
    callbacks_list = [checkpoint, early_stop]

    history = srcnn_model.fit(train_data, train_label, batch_size=128, validation_data=(val_data, val_label),
                               callbacks=callbacks_list, shuffle=True, epochs=50, verbose=1)

    srcnn_model.save_weights(weight_path)

    np.save(os.path.join(FIG_LOSS_CURVES, "srcnn_train_loss.npy"), history.history['loss'])
    np.save(os.path.join(FIG_LOSS_CURVES, "srcnn_val_loss.npy"), history.history['val_loss'])


def SRCNN_predict(input_data, channel_model, num_pilots, SNR):
    srcnn_model = SRCNN_model()
    weight_path = os.path.join(WEIGHTS_SRCNN, f"SRCNN_{channel_model}_{num_pilots}_{SNR}.weights.h5")
    srcnn_model.load_weights(weight_path)
    return srcnn_model.predict(input_data)


def DNCNN_model():
    inpt = Input(shape=(72,14,1))
    x = Conv2D(filters=64, kernel_size=(3,3), strides=(1,1), padding='same')(inpt)
    x = Activation('relu')(x)
    for i in range(18):
        x = Conv2D(filters=64, kernel_size=(3,3), strides=(1,1), padding='same')(x)
        x = BatchNormalization(axis=-1, epsilon=1e-3)(x)
        x = Activation('relu')(x)
    x = Conv2D(filters=1, kernel_size=(3,3), strides=(1,1), padding='same')(x)
    x = Subtract()([inpt, x])
    model = Model(inputs=inpt, outputs=x)
    adam = Adam(lr=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-8)
    model.compile(optimizer=adam, loss='mean_squared_error', metrics=['mean_squared_error'])
    return model


def DNCNN_train(train_data, train_label, val_data, val_label, channel_model, num_pilots, SNR):
    dncnn_model = DNCNN_model()
    print(dncnn_model.summary())

    weight_path = os.path.join(WEIGHTS_DNCNN, f"DNCNN_{channel_model}_{num_pilots}_{SNR}.weights.h5")
    checkpoint = ModelCheckpoint(weight_path, monitor='val_loss', verbose=1, save_best_only=True,
                                  save_weights_only=True, mode='min')
    early_stop = EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True, verbose=1)
    callbacks_list = [checkpoint, early_stop]

    history = dncnn_model.fit(train_data, train_label, batch_size=128, validation_data=(val_data, val_label),
                               callbacks=callbacks_list, shuffle=True, epochs=50, verbose=1)
    dncnn_model.save_weights(weight_path)

    np.save(os.path.join(FIG_LOSS_CURVES, "dncnn_train_loss.npy"), history.history['loss'])
    np.save(os.path.join(FIG_LOSS_CURVES, "dncnn_val_loss.npy"), history.history['val_loss'])


def DNCNN_predict(input_data, channel_model, num_pilots, SNR):
    dncnn_model = DNCNN_model()
    weight_path = os.path.join(WEIGHTS_DNCNN, f"DNCNN_{channel_model}_{num_pilots}_{SNR}.weights.h5")
    dncnn_model.load_weights(weight_path)
    return dncnn_model.predict(input_data)


def MMSE_estimation(noisy, snr_db):
    # NOTE: known-flawed global scalar shrinkage, not true MMSE. Fix deferred per project decision.
    snr_linear = 10 ** (snr_db / 10)
    signal_power = np.mean(np.abs(noisy) ** 2)
    sigma2 = signal_power / snr_linear
    weight = signal_power / (signal_power + sigma2)
    return weight * noisy


def RESNET_model():
    inpt = Input(shape=(72,14,1))
    x = Conv2D(filters=64, kernel_size=(3,3), strides=(1,1), padding='same')(inpt)
    x = Activation('relu')(x)

    for i in range(9):
        shortcut = x
        x = Conv2D(filters=64, kernel_size=(3,3), strides=(1,1), padding='same')(x)
        x = BatchNormalization(axis=-1, epsilon=1e-3)(x)
        x = Activation('relu')(x)
        x = Conv2D(filters=64, kernel_size=(3,3), strides=(1,1), padding='same')(x)
        x = BatchNormalization(axis=-1, epsilon=1e-3)(x)
        x = Add()([shortcut, x])
        x = Activation('relu')(x)

    x = Conv2D(filters=1, kernel_size=(3,3), strides=(1,1), padding='same')(x)
    model = Model(inputs=inpt, outputs=x)
    adam = Adam(lr=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-8)
    model.compile(optimizer=adam, loss='mean_squared_error', metrics=['mean_squared_error'])
    return model


def RESNET_train(train_data, train_label, val_data, val_label, channel_model, num_pilots, SNR):
    resnet_model = RESNET_model()
    print(resnet_model.summary())

    weight_path = os.path.join(WEIGHTS_RESNET, f"RESNET_{channel_model}_{num_pilots}_{SNR}.weights.h5")
    checkpoint = ModelCheckpoint(weight_path, monitor='val_loss', verbose=1, save_best_only=True,
                                  save_weights_only=True, mode='min')
    early_stop = EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True, verbose=1)

    history = resnet_model.fit(train_data, train_label, batch_size=128, validation_data=(val_data, val_label),
                                callbacks=[checkpoint, early_stop], shuffle=True, epochs=50, verbose=1)
    resnet_model.save_weights(weight_path)

    np.save(os.path.join(FIG_LOSS_CURVES, "resnet_train_loss.npy"), history.history['loss'])
    np.save(os.path.join(FIG_LOSS_CURVES, "resnet_val_loss.npy"), history.history['val_loss'])


def RESNET_predict(input_data, channel_model, num_pilots, SNR):
    resnet_model = RESNET_model()
    weight_path = os.path.join(WEIGHTS_RESNET, f"RESNET_{channel_model}_{num_pilots}_{SNR}.weights.h5")
    resnet_model.load_weights(weight_path)
    return resnet_model.predict(input_data)


def se_block(x, filters, reduction=16):
    se = GlobalAveragePooling2D()(x)
    se = Dense(filters // reduction, activation='relu')(se)
    se = Dense(filters, activation='sigmoid')(se)
    se = Reshape((1, 1, filters))(se)
    return Multiply()([x, se])


def SERESNET_model():
    inpt = Input(shape=(72,14,1))
    x = Conv2D(filters=64, kernel_size=(3,3), strides=(1,1), padding='same')(inpt)
    x = Activation('relu')(x)

    for i in range(9):
        shortcut = x
        x = Conv2D(filters=64, kernel_size=(3,3), strides=(1,1), padding='same')(x)
        x = BatchNormalization(axis=-1, epsilon=1e-3)(x)
        x = Activation('relu')(x)
        x = Conv2D(filters=64, kernel_size=(3,3), strides=(1,1), padding='same')(x)
        x = BatchNormalization(axis=-1, epsilon=1e-3)(x)
        x = se_block(x, filters=64, reduction=16)
        x = Add()([shortcut, x])
        x = Activation('relu')(x)

    x = Conv2D(filters=1, kernel_size=(3,3), strides=(1,1), padding='same')(x)
    model = Model(inputs=inpt, outputs=x)
    adam = Adam(lr=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-8)
    model.compile(optimizer=adam, loss='mean_squared_error', metrics=['mean_squared_error'])
    return model


def SERESNET_train(train_data, train_label, val_data, val_label, channel_model, num_pilots, SNR):
    seresnet_model = SERESNET_model()
    print(seresnet_model.summary())

    weight_path = os.path.join(WEIGHTS_SERESNET, f"SERESNET_{channel_model}_{num_pilots}_{SNR}.weights.h5")
    checkpoint = ModelCheckpoint(weight_path, monitor='val_loss', verbose=1, save_best_only=True,
                                  save_weights_only=True, mode='min')
    early_stop = EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True, verbose=1)

    history = seresnet_model.fit(train_data, train_label, batch_size=128, validation_data=(val_data, val_label),
                                  callbacks=[checkpoint, early_stop], shuffle=True, epochs=50, verbose=1)
    seresnet_model.save_weights(weight_path)

    np.save(os.path.join(FIG_LOSS_CURVES, "seresnet_train_loss.npy"), history.history['loss'])
    np.save(os.path.join(FIG_LOSS_CURVES, "seresnet_val_loss.npy"), history.history['val_loss'])


def SERESNET_predict(input_data, channel_model, num_pilots, SNR):
    seresnet_model = SERESNET_model()
    weight_path = os.path.join(WEIGHTS_SERESNET, f"SERESNET_{channel_model}_{num_pilots}_{SNR}.weights.h5")
    seresnet_model.load_weights(weight_path)
    return seresnet_model.predict(input_data)








# ---------------- ResNet-G: ResNet body + global skip (noise subtraction) ----------------
def RESNETG_model():
    inpt = Input(shape=(72,14,1))
    x = Conv2D(filters=64, kernel_size=(3,3), strides=(1,1), padding='same')(inpt)
    x = Activation('relu')(x)

    for i in range(9):
        shortcut = x
        x = Conv2D(filters=64, kernel_size=(3,3), strides=(1,1), padding='same')(x)
        x = BatchNormalization(axis=-1, epsilon=1e-3)(x)
        x = Activation('relu')(x)
        x = Conv2D(filters=64, kernel_size=(3,3), strides=(1,1), padding='same')(x)
        x = BatchNormalization(axis=-1, epsilon=1e-3)(x)
        x = Add()([shortcut, x])
        x = Activation('relu')(x)

    x = Conv2D(filters=1, kernel_size=(3,3), strides=(1,1), padding='same')(x)  # predicts residual R
    x = Subtract()([inpt, x])                                                   # output = input - R
    model = Model(inputs=inpt, outputs=x)
    adam = Adam(lr=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-8)
    model.compile(optimizer=adam, loss='mean_squared_error', metrics=['mean_squared_error'])
    return model


def RESNETG_train(train_data, train_label, val_data, val_label, channel_model, num_pilots, SNR):
    model = RESNETG_model()
    print(model.summary())

    weight_path = os.path.join(WEIGHTS_RESNET, f"RESNETG_{channel_model}_{num_pilots}_{SNR}.weights.h5")
    checkpoint = ModelCheckpoint(weight_path, monitor='val_loss', verbose=1, save_best_only=True,
                                 save_weights_only=True, mode='min')
    early_stop = EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True, verbose=1)

    history = model.fit(train_data, train_label, batch_size=128, validation_data=(val_data, val_label),
                        callbacks=[checkpoint, early_stop], shuffle=True, epochs=50, verbose=1)
    model.save_weights(weight_path)

    np.save(os.path.join(FIG_LOSS_CURVES, f"resnetg_train_loss_{SNR}.npy"), history.history['loss'])
    np.save(os.path.join(FIG_LOSS_CURVES, f"resnetg_val_loss_{SNR}.npy"), history.history['val_loss'])


def RESNETG_predict(input_data, channel_model, num_pilots, SNR):
    model = RESNETG_model()
    weight_path = os.path.join(WEIGHTS_RESNET, f"RESNETG_{channel_model}_{num_pilots}_{SNR}.weights.h5")
    model.load_weights(weight_path)
    return model.predict(input_data)


# ---------------- SE-ResNet-G: SE-ResNet body + global skip ----------------
def SERESNETG_model():
    inpt = Input(shape=(72,14,1))
    x = Conv2D(filters=64, kernel_size=(3,3), strides=(1,1), padding='same')(inpt)
    x = Activation('relu')(x)

    for i in range(9):
        shortcut = x
        x = Conv2D(filters=64, kernel_size=(3,3), strides=(1,1), padding='same')(x)
        x = BatchNormalization(axis=-1, epsilon=1e-3)(x)
        x = Activation('relu')(x)
        x = Conv2D(filters=64, kernel_size=(3,3), strides=(1,1), padding='same')(x)
        x = BatchNormalization(axis=-1, epsilon=1e-3)(x)
        x = se_block(x, filters=64, reduction=16)
        x = Add()([shortcut, x])
        x = Activation('relu')(x)

    x = Conv2D(filters=1, kernel_size=(3,3), strides=(1,1), padding='same')(x)
    x = Subtract()([inpt, x])
    model = Model(inputs=inpt, outputs=x)
    adam = Adam(lr=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-8)
    model.compile(optimizer=adam, loss='mean_squared_error', metrics=['mean_squared_error'])
    return model


def SERESNETG_train(train_data, train_label, val_data, val_label, channel_model, num_pilots, SNR):
    model = SERESNETG_model()
    print(model.summary())

    weight_path = os.path.join(WEIGHTS_SERESNET, f"SERESNETG_{channel_model}_{num_pilots}_{SNR}.weights.h5")
    checkpoint = ModelCheckpoint(weight_path, monitor='val_loss', verbose=1, save_best_only=True,
                                 save_weights_only=True, mode='min')
    early_stop = EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True, verbose=1)

    history = model.fit(train_data, train_label, batch_size=128, validation_data=(val_data, val_label),
                        callbacks=[checkpoint, early_stop], shuffle=True, epochs=50, verbose=1)
    model.save_weights(weight_path)

    np.save(os.path.join(FIG_LOSS_CURVES, f"seresnetg_train_loss_{SNR}.npy"), history.history['loss'])
    np.save(os.path.join(FIG_LOSS_CURVES, f"seresnetg_val_loss_{SNR}.npy"), history.history['val_loss'])


def SERESNETG_predict(input_data, channel_model, num_pilots, SNR):
    model = SERESNETG_model()
    weight_path = os.path.join(WEIGHTS_SERESNET, f"SERESNETG_{channel_model}_{num_pilots}_{SNR}.weights.h5")
    model.load_weights(weight_path)
    return model.predict(input_data)