import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt

# Set device (GPU if available, otherwise CPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Set random seed for reproducibility
torch.manual_seed(115)

# Define image transformations
# For training: data augmentation to improve model generalization
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),  # Resize images to 224x224 (VGG16 input size)
    transforms.RandomHorizontalFlip(p=0.5),  # Random horizontal flip
    transforms.RandomVerticalFlip(p=0.5),    # Random vertical flip
    transforms.ToTensor(),  # Convert PIL image to tensor
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet normalization
])

# For validation: only resize and normalize (no augmentation)
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Set data path and batch size
path = "D:/ml/rice-disease/train_images"
batch_size = 32

# Load the full dataset without transforms initially
base_dataset = datasets.ImageFolder(root=path)

# Split dataset into train and validation (80% train, 20% validation)
train_size = int(0.8 * len(base_dataset))
val_size = len(base_dataset) - train_size

train_indices, val_indices = torch.utils.data.random_split(
    range(len(base_dataset)), 
    [train_size, val_size],
    generator=torch.Generator().manual_seed(115)
)

# Create separate datasets with proper transforms
train_dataset = torch.utils.data.Subset(
    datasets.ImageFolder(root=path, transform=train_transform),
    train_indices.indices
)

val_dataset = torch.utils.data.Subset(
    datasets.ImageFolder(root=path, transform=val_transform), 
    val_indices.indices
)

# Create data loaders
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,  # Shuffle training data
    num_workers=2
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,  # Don't shuffle validation data
    num_workers=2
)

# Get class names
class_names = base_dataset.classes
num_classes = len(class_names)
print(f"Number of classes: {num_classes}")
print(f"Class names: {class_names}")


from collections import Counter
# Visualize dataset statistics
plt.figure(figsize=(15, 10))

# Plot 1: Class distribution in training dataset
plt.subplot(2, 3, 1)
train_targets = [base_dataset.targets[i] for i in train_indices.indices]
class_counts = Counter(train_targets)
class_labels = [class_names[i] for i in range(num_classes)]
counts = [class_counts[i] for i in range(num_classes)]

plt.bar(class_labels, counts)
plt.title('Training Dataset Class Distribution')
plt.xlabel('Classes')
plt.ylabel('Number of Images')
plt.xticks(rotation=45)

# Plot 2: Validation dataset class distribution
plt.subplot(2, 3, 2)
val_targets = [base_dataset.targets[i] for i in val_indices.indices]
val_class_counts = Counter(val_targets)
val_counts = [val_class_counts[i] for i in range(num_classes)]

plt.bar(class_labels, val_counts)
plt.title('Validation Dataset Class Distribution')
plt.xlabel('Classes')
plt.ylabel('Number of Images')
plt.xticks(rotation=45)

# Plot 3: Train vs Validation split
plt.subplot(2, 3, 3)
split_data = ['Training', 'Validation']
split_counts = [train_size, val_size]
colors = ['skyblue', 'lightcoral']

plt.pie(split_counts, labels=split_data, autopct='%1.1f%%', colors=colors)
plt.title('Dataset Split')

# Plot 4: Sample images from each class using predefined paths
images = [
    "d:/ml/rice-disease/train_images/hispa/106590.jpg",
    "d:/ml/rice-disease/train_images/tungro/109629.jpg",
    "d:/ml/rice-disease/train_images/bacterial_leaf_blight/109372.jpg",
    "d:/ml/rice-disease/train_images/downy_mildew/102350.jpg",
    "d:/ml/rice-disease/train_images/blast/110243.jpg",
    "d:/ml/rice-disease/train_images/bacterial_leaf_streak/101104.jpg",
    "d:/ml/rice-disease/train_images/normal/109760.jpg",
    "d:/ml/rice-disease/train_images/brown_spot/104675.jpg",
    "d:/ml/rice-disease/train_images/dead_heart/105159.jpg",
    "d:/ml/rice-disease/train_images/bacterial_panicle_blight/101351.jpg",
]

diseases = [
    "hispa",
    "tungro",
    "bacterial_leaf_blight",
    "downy_mildew",
    "blast",
    "bacterial_leaf_streak",
    "normal",
    "brown_spot",
    "dead_heart",
    "bacterial_panicle_blight",
]

fig, axes = plt.subplots(2, 5, figsize=(15, 6))
fig.suptitle('Sample Images from Each Class')

for idx, (image_path, disease_name) in enumerate(zip(images, diseases)):
    try:
        from PIL import Image
        image = Image.open(image_path)
        image = image.resize((224, 224))
        
        row = idx // 5
        col = idx % 5
        
        axes[row, col].imshow(image)
        axes[row, col].set_title(disease_name, fontsize=8)
        axes[row, col].axis('off')
    except Exception as e:
        print(f"Could not load image {image_path}: {e}")

plt.tight_layout()
plt.show()

# Load pre-trained VGG16 model
model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)

# Freeze all layers in the feature extractor
for param in model.features.parameters():
    param.requires_grad = False

# Replace the classifier with our custom classifier
# VGG16 classifier has 3 fully connected layers, we'll replace the last one
model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)

# Move model to device
model = model.to(device)

# Define loss function and optimizer
criterion = nn.CrossEntropyLoss()  # Standard loss for multi-class classification
optimizer = optim.Adam(model.parameters(), lr=0.001)  # Adam optimizer

# Learning rate scheduler - reduces learning rate when loss plateaus
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, 
    mode='min', 
    factor=0.2, 
    patience=3, 
    min_lr=0.00001
)

# Training function
def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()  # Set model to training mode
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    
    for batch_idx, (images, labels) in enumerate(train_loader):
        # Move data to device
        images, labels = images.to(device), labels.to(device)
        
        # Zero the gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total_samples += labels.size(0)
        correct_predictions += (predicted == labels).sum().item()
        
        # Print progress every 100 batches
        if batch_idx % 100 == 0:
            print(f'Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}')
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = correct_predictions / total_samples
    return epoch_loss, epoch_acc

# Validation function
def validate_epoch(model, val_loader, criterion, device):
    model.eval()  # Set model to evaluation mode
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    
    with torch.no_grad():  # Disable gradient computation for validation
        for images, labels in val_loader:
            # Move data to device
            images, labels = images.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_samples += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(val_loader)
    epoch_acc = correct_predictions / total_samples
    return epoch_loss, epoch_acc

# Training loop
num_epochs = 10
best_val_loss = float('inf')
patience = 5
patience_counter = 0

# Lists to store training history
train_losses = []
train_accuracies = []
val_losses = []
val_accuracies = []

print("Starting training...")
for epoch in range(num_epochs):
    print(f'\nEpoch {epoch+1}/{num_epochs}')
    print('-' * 20)
    
    # Train the model
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
    
    # Validate the model
    val_loss, val_acc = validate_epoch(model, val_loader, criterion, device)
    
    # Update learning rate scheduler
    scheduler.step(val_loss)
    
    # Store metrics
    train_losses.append(train_loss)
    train_accuracies.append(train_acc)
    val_losses.append(val_loss)
    val_accuracies.append(val_acc)
    
    print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}')
    print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}')
    
    # Early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        # Save the best model
        torch.save(model.state_dict(), 'best_model.pth')
        print("New best model saved!")
    else:
        patience_counter += 1
        print(f"No improvement. Patience: {patience_counter}/{patience}")
        
        if patience_counter >= patience:
            print("Early stopping triggered!")
            break

print("Training completed!")

# Save the final model
torch.save(model.state_dict(), 'paddy_model.pth')
print("Final model saved as 'paddy_model.pth'")

# Plot the training and validation loss and accuracy
plt.figure(figsize=(15, 5))

# Plot training and validation loss
plt.subplot(1, 2, 1)
epochs_range = range(1, len(train_losses) + 1)
plt.plot(epochs_range, train_losses, 'b-', label='Training Loss')
plt.plot(epochs_range, val_losses, 'r-', label='Validation Loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

# Plot training and validation accuracy
plt.subplot(1, 2, 2)
plt.plot(epochs_range, train_accuracies, 'b-', label='Training Accuracy')
plt.plot(epochs_range, val_accuracies, 'r-', label='Validation Accuracy')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
plt.show()

print("Training history plots saved as 'training_history.png'")