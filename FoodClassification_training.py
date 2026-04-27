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
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt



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
        self.fc2 = nn.Linear(256, 101)

    def forward(self, x):
        x = self.maxpool1(self.relu1(self.conv1(x))) # → 32x14x14
        x = self.maxpool2(self.relu2(self.conv2(x))) # → 64x7x7
        x = torch.flatten(x, 1)                      # → 64*7*7=3136 -> then to 64*16*16 for third run
        x = F.relu(self.fc1(x))                      # → 256
        x = self.fc2(x)                              # → 101
        return x

criterion = nn.CrossEntropyLoss()


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
net = Net().to(device)
optimizer = optim.SGD(net.parameters(), lr=0.01, momentum=0.9)   #Changed the learning rate from 0.001to 0.01 for second run. 
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)  #Added a scheduler to the optimizer on second run 

transform_train = transforms.Compose([
    transforms.Resize((64, 64)), #changed from 28 to 64 for third run
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

transform_test = transforms.Compose([
    transforms.Resize((64, 64)), #changed from 28 to 64 for third run
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

trainset = torchvision.datasets.Food101(root='./data', split='train',
                                         download=True, transform=transform_train)
testset  = torchvision.datasets.Food101(root='./data', split='test',
                                         download=True, transform=transform_test)

trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True, num_workers=0)
testloader  = torch.utils.data.DataLoader(testset, batch_size=128, shuffle=False, num_workers=0)

num_epochs = 20
train_losses = []
val_accuracies = []

for epoch in range(num_epochs):
    net.train()
    running_loss = 0.0
    num_batches = 0

    for inputs, labels in trainloader:
        inputs, labels = inputs.to(device), labels.to(device)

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
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = net(inputs)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100.0 * correct / total
    val_accuracies.append(accuracy)
    print(f'Epoch [{epoch+1}/{num_epochs}]  Loss: {avg_loss:.4f}  Val Accuracy: {accuracy:.2f}%')
    scheduler.step()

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
plt.show()

# Save the model
torch.save(net.state_dict(), 'food101_model.pth')
print("model saved")
