import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import VGG16
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import matplotlib.pyplot as plt
from skimage import io

# Load and preprocess images
def load_and_preprocess_images(image_paths, target_size=(224, 224)):
    images = []
    for path in image_paths:
        img = load_img(path, target_size=target_size)
        img = img_to_array(img)
        img = np.expand_dims(img, axis=0)
        images.append(img)
    return np.vstack(images)

# Define the image captioning model
def image_captioning_model(input_shape, vocab_size, max_length):
    # Image feature extractor (VGG16)
    base_model = VGG16(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = False
    
    # Caption generator (LSTM)
    inputs = keras.Input(shape=input_shape)
    x = base_model(inputs)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.RepeatVector(max_length)(x)
    x = layers.LSTM(128, return_sequences=True)(x)
    outputs = layers.TimeDistributed(layers.Dense(vocab_size, activation='softmax'))(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs)
    return model

# Define the caption generator
def generate_caption(model, image, tokenizer, max_length):
    # Preprocess the image
    img = load_and_preprocess_images([image])
    
    # Generate the caption
    predict = model.predict(img)
    caption = ''
    for i in range(max_length):
        word_index = np.argmax(predict[0][i])
        word = tokenizer.index_word[word_index]
        caption += word + ' '
    return caption.strip()

# Load the dataset
image_paths = [...]  # list of image paths
captions = [...]  # list of captions

# Create the tokenizer
tokenizer = Tokenizer(num_words=1000)
tokenizer.fit_on_texts(captions)

# Convert captions to sequences
sequences = tokenizer.texts_to_sequences(captions)
max_length = max(len(seq) for seq in sequences)
padded_sequences = pad_sequences(sequences, maxlen=max_length)

# Define the model parameters
input_shape = (224, 224, 3)
vocab_size = len(tokenizer.word_index) + 1

# Create and compile the model
model = image_captioning_model(input_shape, vocab_size, max_length)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train the model
model.fit(load_and_preprocess_images(image_paths), padded_sequences, epochs=10)

# Test the model
image_path = 'test_image.jpg'
caption = generate_caption(model, image_path, tokenizer, max_length)
print(caption)