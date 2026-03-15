import torch
from torchvision import transforms
from PIL import Image
from src.model import BrainTumorModel

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

model = BrainTumorModel()
model.load_state_dict(torch.load("model/brain_model.pth"))
model.eval()

classes = ["no_tumor","tumor"]

def predict(image):

    img = Image.open(image)

    img = transform(img).unsqueeze(0)

    with torch.no_grad():
        output = model(img)

    pred = torch.argmax(output)

    return classes[pred]