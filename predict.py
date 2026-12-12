import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt


# 1. The same class as in the notebook (the layers must be identical)
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10, dropout=0.25):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# 2. Load the saved file into a new model
checkpoint = torch.load("outputs/mnist_cnn.pt", map_location="cpu", weights_only=True)
model = SimpleCNN()
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
MEAN, STD = checkpoint["mean"], checkpoint["std"]


# 3. Predict one image: a 28 x 28 picture, white digit on a black background
def predict(image_u8):
    x = image_u8.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    x = torch.from_numpy(x[np.newaxis, np.newaxis, :, :].astype(np.float32))   # shape (1, 1, 28, 28)
    with torch.no_grad():
        probabilities = torch.softmax(model(x), dim=1)[0]
    return int(probabilities.argmax()), probabilities.numpy()


picture = plt.imread("input.jfif")        # PNG file, values between 0 and 1
if picture.ndim == 3:                     # colour image: keep one colour channel only
    picture = picture[:, :, 0]
image_u8 = (picture * 255).astype(np.uint8)

digit, probabilities = predict(image_u8)
print(f"Predicted digit: {digit} (confidence {probabilities.max():.1%})")
