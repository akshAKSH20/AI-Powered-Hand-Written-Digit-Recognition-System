import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# Load MNIST dataset
(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()

# Normalize pixel values to [0, 1] and reshape for CNN
train_images = train_images.reshape((60000, 28, 28, 1)).astype('float32') / 255
test_images = test_images.reshape((10000, 28, 28, 1)).astype('float32') / 255

# Build the CNN model
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
history = model.fit(train_images, train_labels, epochs=5, 
                    validation_data=(test_images, test_labels))

test_loss, test_acc = model.evaluate(test_images, test_labels)
print(f"Test accuracy: {test_acc * 100:.2f}%")

plt.plot(history.history['accuracy'], label='accuracy')
plt.plot(history.history['val_accuracy'], label='val_accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()
import tkinter as tk
from PIL import Image, ImageDraw
import numpy as np

class DigitRecognizer:
    def __init__(self, model):
        self.model = model
        self.window = tk.Tk()
        self.window.title("Handwritten Digit Recognizer")
        
        self.canvas = tk.Canvas(self.window, width=280, height=280, bg='black')
        self.canvas.pack()
        
        self.image = Image.new('L', (280, 280), 0)
        self.draw = ImageDraw.Draw(self.image)
        
        self.label = tk.Label(self.window, text="Draw a digit and click Predict!", font=('Arial', 16))
        self.label.pack()
        
        self.predict_button = tk.Button(self.window, text="Predict", command=self.predict)
        self.predict_button.pack()
        
        self.clear_button = tk.Button(self.window, text="Clear", command=self.clear)
        self.clear_button.pack()
        
        self.canvas.bind("<B1-Motion>", self.paint)
        
    def paint(self, event):
        x, y = event.x, event.y
        self.canvas.create_oval(x-10, y-10, x+10, y+10, fill='white', outline='white')
        self.draw.ellipse([x-10, y-10, x+10, y+10], fill=255)
        
    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new('L', (280, 280), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.label.config(text="Draw a digit and click Predict!")
        
    def predict(self):
        # Preprocess the drawn image
        img = self.image.resize((28, 28))  # Resize to MNIST size
        img = np.array(img)
        img = img.reshape(1, 28, 28, 1).astype('float32') / 255  # Normalize
        
        # Predict
        prediction = self.model.predict(img)
        digit = np.argmax(prediction)
        confidence = np.max(prediction) * 100
        
        self.label.config(text=f"Predicted Digit: {digit} (Confidence: {confidence:.2f}%)")
        
    def run(self):
        self.window.mainloop()

# Run the GUI
if __name__ == "__main__":
    recognizer = DigitRecognizer(model)
    recognizer.run()
model.save('mnist_cnn.h5')
model = tf.keras.models.load_model('mnist_cnn.h5')