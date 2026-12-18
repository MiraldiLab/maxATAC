import logging

from maxatac.utilities.system_tools import Mute
import tensorflow as tf
import numpy as np

with Mute():
    from tensorflow.keras import backend as K
    from tensorflow.keras.callbacks import ModelCheckpoint
    from tensorflow.keras.layers import (
        Input,
        Conv1D,
        MaxPooling1D,
        Lambda,
        BatchNormalization,
        Dense,
        Flatten
    )
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.losses import MeanSquaredError

    from maxatac.utilities.constants import KERNEL_INITIALIZER, INPUT_LENGTH, INPUT_CHANNELS, INPUT_FILTERS, \
        INPUT_KERNEL_SIZE, INPUT_ACTIVATION, OUTPUT_FILTERS, OUTPUT_KERNEL_SIZE, FILTERS_SCALING_FACTOR, DILATION_RATE, \
        OUTPUT_LENGTH, CONV_BLOCKS, PADDING, POOL_SIZE, ADAM_BETA_1, ADAM_BETA_2, DEFAULT_ADAM_LEARNING_RATE, \
        DEFAULT_ADAM_DECAY


# maxATAC v1 Loss Function
'''def maxatac_loss_function(
        y_true,
        y_pred,
        y_pred_min=0.0000001,  # 1e-7
        y_pred_max=0.9999999,  # 1 - 1e-7
        y_true_min=-0.5
):
    y_true = K.flatten(y_true)
    y_pred = tf.clip_by_value(
        K.flatten(y_pred),
        y_pred_min,
        y_pred_max
    )
    losses = tf.boolean_mask(
        tensor=-y_true * K.log(y_pred) - (1 - y_true) * K.log(1 - y_pred),
        mask=K.greater_equal(y_true, y_true_min)
    )
    return tf.reduce_mean(input_tensor=losses)'''

class cross_entropy(tf.keras.losses.Loss):
    """
    Cross Entropy Loss function is used in maxATAC v1
    """
    def __init__(self, name="cross_entropy", **kwargs):
        super().__init__(name=name)
        #self.y_true = y_true
        #self.y_pred = y_pred
        self.y_pred_min = 0.0000001  # 1e-7
        self.y_pred_max = 0.9999999  # 1 - 1e-7
        self.y_true_min = -0.5

    def call(self, y_true, y_pred):
        """
        Calculate the loss according to maxATAC paper
        """

        yt = K.flatten(y_true)
        yp = tf.clip_by_value(
            K.flatten(y_pred),
            self.y_pred_min,
            self.y_pred_max
        )
        losses = tf.boolean_mask(
            tensor=-yt * K.log(yp) - (1 - yt) * K.log(1 - yp),
            mask=K.greater_equal(yt, self.y_true_min)
        )
        return tf.reduce_mean(input_tensor=losses)

class mse(tf.keras.losses.Loss):
    def __init__(self, name="mse", **kwargs):
        super().__init__(name=name)

    def call(self, y_true, y_pred):
        return tf.keras.losses.MSE(y_true,y_pred)

class poissonnll(tf.keras.losses.Loss):
    def __init__(self, name="poissonnll", **kwargs):
        super().__init__(name=name)

    def call(self, y_true, y_pred):

        y_pred = tf.clip_by_value(y_pred, -0.9999, 1e10)
        logInput = tf.math.log(y_pred + 1)

        Target = y_true + 1

        loss = tf.nn.log_poisson_loss(log_input=logInput,
                                   targets=Target,
                                   compute_full_loss=True)

        return loss

class cauchy_lf(tf.keras.losses.Loss):
    def __init__(self, name="cauchy_lf", gamma=0.9, **kwargs):
        super().__init__(name=name)
        self.gamma = gamma

    def call(self, y_true, y_pred):
        """
        Compute the Cauchy loss function.

        Arguments:
        y_true -- tensor of true values
        y_pred -- tensor of predicted values
        gamma -- scale parameter, controls the robustness to outliers, 0.1 < gamma < 10

        Returns:
        computed Cauchy loss
        
        Thamsanqa Mlotshwa et al., Cauchy Loss Function: Robustness Under Gaussian and Cauchy Noise?
        https://arxiv.org/pdf/2302.07238
        """
        # Compute squared error
        squared_error = tf.square(y_true - y_pred)

        # Compute the Cauchy loss
        loss = ((self.gamma ** 2)/2) * tf.math.log(1 + (squared_error / (self.gamma ** 2)))

        return tf.reduce_mean(loss)  # Return the mean loss
