import torch
from torch.utils.data import DataLoader, Subset
import torchvision.datasets as datasets
from torchvision.models import ResNet50_Weights
import torch.nn as nn
from torchvision.models import resnet50, vit_b_16, ViT_B_16_Weights
import matplotlib.pyplot as plt

#Basic settings
batch_size= 32
seed= 42
# Use GPU if it exists, otherwise CPU
device= "cuda" if torch.cuda.is_available() else "cpu"
print("Device:",device)

#Use the same transform as ResNet50
weights= ResNet50_Weights.IMAGENET1K_V1
transform= weights.transforms()

#Load trainval dataset
data= datasets.OxfordIIITPet(
    root="./data",
    split="trainval",
    target_types="category",
    download=True,
    transform=transform
)
# Load test dataset
test_data= datasets.OxfordIIITPet(
    root="./data",
    split="test",
    target_types="category",
    download=True,
    transform=transform
)
#Split trainval into train and validation
train_size= int(0.8 * len(data))
val_size= len(data) - train_size

gen= torch.Generator().manual_seed(seed)
all_ids= torch.randperm(len(data), generator=gen).tolist()

train_ids= all_ids[:train_size]
val_ids= all_ids[train_size:]

train_data= Subset(data, train_ids)
val_data= Subset(data, val_ids)

#Create dataloaders
train_loader= DataLoader(train_data, batch_size=batch_size, shuffle=True)
val_loader= DataLoader(val_data, batch_size=batch_size, shuffle=False)
test_loader= DataLoader(test_data, batch_size=batch_size, shuffle=False)

#Print basic information
print("Train images:", len(train_data))
print("Validation images:", len(val_data))
print("Test images:", len(test_data))
print("Classes:", len(data.classes))

#Check one batch
images,labels= next(iter(train_loader))

print("Images batch:", images.shape)
print("Labels batch:", labels.shape)

# Training settings
epochs = 2     
lr = 0.001
num_classes = 37

# Train one epoch
def train_one_epoch(model,loader,optimizer,loss_fn):
    model.train()
    total_loss= 0
    correct= 0
    total= 0

    for images,labels in loader:
        images= images.to(device)
        labels= labels.to(device)

        optimizer.zero_grad()

        outputs= model(images)
        loss= loss_fn(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()*labels.size(0)

        preds= outputs.argmax(1)
        correct +=(preds==labels).sum().item()
        total += labels.size(0)

    return total_loss/ total, correct/total

# Evaluate model
def evaluate(model,loader,loss_fn):
    model.eval()

    total_loss= 0
    correct= 0
    total= 0

    all_preds= []
    all_labels= []

    with torch.no_grad():
        for images,labels in loader:
            images= images.to(device)
            labels= labels.to(device)

            outputs= model(images)
            loss= loss_fn(outputs,labels)

            total_loss += loss.item()*labels.size(0)

            preds= outputs.argmax(1)
            correct += (preds==labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return total_loss/total, correct/total, all_preds, all_labels


# Create confusion matrix
def make_confusion_matrix(labels,preds,title,filename):
    matrix= torch.zeros(num_classes,num_classes,dtype=torch.int32)

    for true_label,pred_label in zip(labels,preds):
        matrix[true_label,pred_label]+= 1

    plt.figure(figsize=(8,8))
    plt.imshow(matrix)
    plt.title(title)
    plt.xlabel("Predicted class")
    plt.ylabel("True class")
    plt.colorbar()
    plt.savefig(filename, bbox_inches="tight")
    plt.show()

#Run one experiment
def run_experiment(model,name,train_only_last_layer):
    print("\n", name)

    #Freeze all layers for linear probing
    if train_only_last_layer:
        for p in model.parameters():
            p.requires_grad = False

    #Choose final layer depending on model
    if "ResNet" in name:
        model.fc = nn.Linear(model.fc.in_features, num_classes)

        if train_only_last_layer:
            for p in model.fc.parameters():
                p.requires_grad = True

    if "ViT" in name:
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)

        if train_only_last_layer:
            for p in model.heads.head.parameters():
                p.requires_grad = True

    model= model.to(device)

    loss_fn= nn.CrossEntropyLoss()

    #Only train parameters that are not frozen
    optimizer= torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr
    )

    for epoch in range(epochs):
        train_loss,train_acc= train_one_epoch(model,train_loader,optimizer,loss_fn)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, loss_fn)

        print("Epoch:", epoch + 1)
        print("Train loss:", round(train_loss, 4),"Train acc:", round(train_acc, 4))
        print("Val loss:", round(val_loss, 4),"Val acc:", round(val_acc, 4))

    test_loss,test_acc,test_preds,test_labels= evaluate(model,test_loader,loss_fn)

    print("Test loss:", round(test_loss, 4))
    print("Test acc:", round(test_acc, 4))

    make_confusion_matrix(
        test_labels,
        test_preds,
        name,
        name.replace(" ", "_") + "_confusion_matrix.png"
    )

    return test_acc

# 1. ResNet50 linear probing
resnet_lp = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
acc_resnet_lp = run_experiment(resnet_lp, "ResNet50 Linear Probing", True)

#2.ResNet50 full fine-tuning
resnet_full = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
acc_resnet_full = run_experiment(resnet_full, "ResNet50 Full Fine Tuning", False)

#3.ViT linear probing
vit_weights = ViT_B_16_Weights.IMAGENET1K_V1
vit_lp = vit_b_16(weights=vit_weights)
acc_vit_lp = run_experiment(vit_lp, "ViT Linear Probing", True)

#4.ViT full fine-tuning
vit_full = vit_b_16(weights=vit_weights)
acc_vit_full = run_experiment(vit_full, "ViT Full Fine Tuning", False)

#Print final results
print("\nFinal Results")
print("ResNet50 Linear Probing:", round(acc_resnet_lp, 4))
print("ResNet50 Full Fine Tuning:", round(acc_resnet_full, 4))
print("ViT Linear Probing:", round(acc_vit_lp, 4))
print("ViT Full Fine Tuning:", round(acc_vit_full, 4))