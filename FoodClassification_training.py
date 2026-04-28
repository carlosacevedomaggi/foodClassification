# classification model by Carlos Acevedo
# ECE 518 Project
#
# architecture :
# input: each image 28x28x3
# conv1: kernel = 3x3, padding = 1, stride = 1, channel = 32
# ReLU
# Max Pooling: kernel=2x2. stride=2
# Conv2: kernel = 3x3, padding=1, stride=1, channel=64
# ReLU
# Max Pooling: kernel=2x2, stride=2
# FC1: input = 64x7x7=3136, output=256
# FC2: input = 256, output=101
# softmax: classification.
#
#




import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from food101_dataset import Food101, pil_to_tensor_train, pil_to_tensor_eval

# Jetson / CUDA: use pinned memory and cuDNN autotune for steady input shapes
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True



# define the network
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1, stride=1)
        self.relu1 = nn.ReLU()
        self.maxpool1 = nn.MaxPool2d(2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1, stride=1)
        self.relu2 = nn.ReLU()
        self.maxpool2 = nn.MaxPool2d(2, stride=2)
        self.fc1 = nn.Linear(64*16*16, 256)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, 101)

    def forward(self, x):
        # 64x64 input → 32x32 → 16x16 after pools
        x = self.maxpool1(self.relu1(self.conv1(x)))
        x = self.maxpool2(self.relu2(self.conv2(x)))
        x = torch.flatten(x, 1)                      # 64 * 16 * 16
        x = F.relu(self.fc1(x))                      # → 256
        x = self.dropout(x)
        x = self.fc2(x)                              # → 101
        return x

criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

net = Net().to(device)
# weight_decay: L2 regularization on weights (reduces overfitting)
optimizer = optim.SGD(
    net.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4
)   #Changed the learning rate from 0.001to 0.01 for second run. 
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)  #Added a scheduler to the optimizer on second run 

trainset = Food101(
    root="./data",
    split="train",
    download=True,
    transform=pil_to_tensor_train,
)
testset = Food101(
    root="./data",
    split="test",
    download=True,
    transform=pil_to_tensor_eval,
)

# Jetson Orin: batch 128 can exhaust unified memory; lower if you see NVML/allocator errors.
_batch = 32 if device.type == "cuda" else 128
_pin = device.type == "cuda"
trainloader = torch.utils.data.DataLoader(
    trainset, batch_size=_batch, shuffle=True, num_workers=0, pin_memory=_pin
)
testloader = torch.utils.data.DataLoader(
    testset, batch_size=_batch, shuffle=False, num_workers=0, pin_memory=_pin
)

num_epochs = 150
# Stop if validation does not improve for this many epochs (0 = disabled)
early_stop_patience = 5
train_losses = []
val_accuracies = []
best_val = -1.0
best_state = None
epochs_no_improve = 0

print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

for epoch in range(num_epochs):
    net.train()
    running_loss = 0.0
    num_batches = 0

    for inputs, labels in trainloader:
        inputs = inputs.to(device, non_blocking=_pin)
        labels = labels.to(device, non_blocking=_pin)

        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        num_batches += 1

    avg_loss = running_loss / num_batches
    train_losses.append(avg_loss)

    # Validation accuracy
    net.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in testloader:
            inputs = inputs.to(device, non_blocking=_pin)
            labels = labels.to(device, non_blocking=_pin)
            outputs = net(inputs)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100.0 * correct / total
    val_accuracies.append(accuracy)
    print(f'Epoch [{epoch+1}/{num_epochs}]  Loss: {avg_loss:.4f}  Val Accuracy: {accuracy:.2f}%')
    if accuracy > best_val:
        best_val = accuracy
        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        epochs_no_improve = 0
        print(f"  (new best val accuracy: {best_val:.2f}%)")
    else:
        epochs_no_improve += 1
    scheduler.step()
    if early_stop_patience > 0 and epochs_no_improve >= early_stop_patience:
        print(
            f"Early stopping: no val improvement for {early_stop_patience} epochs "
            f"(best {best_val:.2f}%)."
        )
        break

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(train_losses)
ax1.set_title('Training Loss')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax2.plot(val_accuracies)
ax2.set_title('Validation Accuracy')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
plt.tight_layout()
plt.savefig('training_curves.png')
plt.close()

# Save best validation weights so inference matches the generalizing checkpoint
if best_state is not None:
    torch.save(best_state, "food101_model.pth")
    print(f"model saved (best val accuracy: {best_val:.2f}%)")
else:
    torch.save(net.state_dict(), "food101_model.pth")
    print("model saved")
