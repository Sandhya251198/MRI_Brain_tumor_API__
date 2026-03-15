import torch
from torchvision import datasets,transforms
from torch.utils.data import DataLoader
from model import BrainTumorModel

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

train_data = datasets.ImageFolder("../dataset/train",transform=transform)
train_loader = DataLoader(train_data,batch_size=16,shuffle=True)

model = BrainTumorModel()

loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(),lr=0.001)
print(train_data.class_to_idx)
for epoch in range(5):

    for images,labels in train_loader:

        preds = model(images)

        loss = loss_fn(preds,labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print("epoch done")

torch.save(model.state_dict(),"../model/brain_model.pth")