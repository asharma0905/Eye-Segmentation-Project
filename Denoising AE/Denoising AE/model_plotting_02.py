import os
import pandas as pd
import numpy as np
import cv2 
import matplotlib.pyplot as plt 
import shutil 
import random 
from tqdm import tqdm 
import torch 
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler
import torchvision.transforms as transforms 
import torch.nn as nn 
import torch.optim as optim 
import torch.nn.functional as F
from PIL import Image
from torchvision.utils import make_grid
import matplotlib.pyplot as plt
from tqdm import tqdm
from torchvision.transforms.functional import to_tensor
from piq import ssim
from torch.optim.lr_scheduler import StepLR
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import itertools
import numpy as np


cmn_pth = '/labs/kamaleswaranlab/HIV-study/comb/'
train_pth        = cmn_pth + "Dataset/train/"
test_pth        = cmn_pth + "Dataset/test/"
val_pth        = cmn_pth + "Dataset/validation/"


train_labels_pth = cmn_pth +"Dataset/train/images/"
train_images_pth = cmn_pth +"Dataset/train/noisy_images/"
test_images_pth  = cmn_pth +'Dataset/test/noisy_images/'
test_labels_pth  = cmn_pth +'Dataset/test/images/'
val_images_pth   = cmn_pth +'Dataset/validation/noisy_images/'
val_labels_pth   = cmn_pth +'Dataset/validation/images/' 

class ImageLabelPairDataset(Dataset): 
    def __init__(self, noisy_images_dir, labels_dir, transform=None): 
        self.noisy_images_dir = noisy_images_dir 
        self.labels_dir = labels_dir 
        self.transform = transform 
        
        # Get list of noisy image filenames 
        self.image_filenames = os.listdir(self.noisy_images_dir) 

    def __len__(self): 
        return len(self.image_filenames) 

    def __getitem__(self, idx): 
        # Get the filename of the noisy image 
        noisy_image_filename = self.image_filenames[idx] 
        
        # Extract the image name (without extension) 
        image_name_parts = noisy_image_filename.split('_', 3) 
        image_name = '_'.join(image_name_parts[:3])  
        
        # Construct paths for noisy image and corresponding label image 
        noisy_image_path = os.path.join(self.noisy_images_dir, noisy_image_filename) 
        label_image_path = os.path.join(self.labels_dir, f"{image_name}.png" ) 
        
        # Load noisy image and label image 
        noisy_image = Image.open(noisy_image_path).convert('RGB') 
        label_image = Image.open(label_image_path).convert('RGB') 
        
        # Apply transformations if provided 
        if self.transform: 
            noisy_image = self.transform(noisy_image) 
            label_image = self.transform(label_image) 
        
        return noisy_image, label_image
    
transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor()
            ])
# Create dataset
train_dataset = ImageLabelPairDataset(train_images_pth, train_labels_pth, transform=transform)
test_dataset = ImageLabelPairDataset(test_images_pth, test_labels_pth, transform=transform)
val_dataset = ImageLabelPairDataset(val_images_pth, val_labels_pth, transform=transform)


# Define the fraction of data you want to use
fraction = 0.2  # For example, use 50% of the data

# Calculate the number of samples to include in the subset
subset_size_train = int(len(train_dataset) * fraction)
subset_size_test = int(len(test_dataset) * fraction)
subset_size_val = int(len(val_dataset) * fraction)

# Create random indices to sample from the dataset
indices_train = torch.randperm(len(train_dataset))
indices_test = torch.randperm(len(test_dataset))
indices_val = torch.randperm(len(val_dataset))

# Create subset samplers for train, test, and validation datasets
train_sampler = SubsetRandomSampler(indices_train[:subset_size_train])
test_sampler = SubsetRandomSampler(indices_test[:subset_size_test])
val_sampler = SubsetRandomSampler(indices_val[:subset_size_val])

# Create data loaders using the subset samplers
train_dataloader = DataLoader(train_dataset, batch_size=4, sampler=train_sampler)
test_dataloader = DataLoader(test_dataset, batch_size=8, sampler=test_sampler)
val_dataloader = DataLoader(val_dataset, batch_size=32, sampler=val_sampler)
# # Create dataloader
# train_dataloader = DataLoader(train_dataset, batch_size=8, shuffle=True)
# test_dataloader = DataLoader(test_dataset, batch_size=8, shuffle=True)
# val_dataloader = DataLoader(val_dataset, batch_size=8, shuffle=True)


class CDAE_exp3(nn.Module):
    def __init__(self, dropout_prob=0.5, weight_decay=1e-5):
        super(CDAE_exp3, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_prob),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_prob),
            nn.MaxPool2d(2),
            nn.Conv2d(256, 512, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_prob),
            nn.MaxPool2d(2)
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 512, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(512, 256, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 3, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
            nn.Dropout2d(p=dropout_prob)  # Dropout in the decoder
        )

        # Apply L2 regularization to decoder parameters
        self.apply(self.init_weights)
        self.weight_decay = weight_decay

    def init_weights(self, m):
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        x = F.interpolate(x, size=(512, 512), mode='bilinear', align_corners=False)
        return x

    def l2_regularization_loss(self):
        l2_reg_loss = 0.0
        for param in self.decoder.parameters():
            l2_reg_loss += torch.norm(param)
        return self.weight_decay * l2_reg_loss


 
def train_model(train_dataloader, val_dataloader, model, num_epochs, criterion, optimizer, best_model_path, plot_save_pth):
    train_losses = []
    val_losses = []
    best_loss = float('inf')
    
    # Learning rate scheduler
    scheduler = StepLR(optimizer, step_size=3, gamma=0.1)
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        progress_bar = tqdm(train_dataloader, desc=f'Epoch {epoch+1}/{num_epochs}', leave=False)
        
        for inputs, targets in progress_bar:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            # Clip model outputs to ensure they are within the valid range
            outputs = torch.clamp(outputs, 0, 1)
            
            loss = criterion(outputs, targets)
            
            # Add L2 regularization loss
            l2_reg_loss = model.l2_regularization_loss()
            loss += l2_reg_loss
            
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
            
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)
            progress_bar.set_postfix({'Training Loss': running_loss / len(train_dataloader.dataset)})
        
        train_loss = running_loss / len(train_dataloader.dataset)
        val_loss = evaluate_model(model, val_dataloader, criterion)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
        
        scheduler.step()  # Step the learning rate scheduler
        
        # Save the best model
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
    
    # Plot training and validation loss
    plt.plot(range(1, num_epochs + 1), train_losses, label='Train Loss')
    plt.plot(range(1, num_epochs + 1), val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.savefig(plot_save_pth)
    plt.legend()
    plt.show()

def evaluate_model(model, dataloader, criterion):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        # Wrap the dataloader with tqdm to display a progress bar
        for inputs, targets in tqdm(dataloader, desc="Evaluating"):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            total_loss += loss.item() * inputs.size(0)
    return total_loss / len(dataloader)


# Load the saved model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def load_model(model_path, model):
    model.load_state_dict(torch.load(model_path))
    model.to(device)  # Move model to device (GPU if available)

# Load the saved models
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model3 = CDAE_exp3()
load_model("/home/riythas/Rishika/Results/best_model_exp_03_new.pth", model3)



# Define a grid of hyperparameter values
learning_rates = [0.001, 0.01]
dropout_probs = [0.3, 0.5]

def ssim_loss(outputs, targets):
    return 1 - ssim(outputs, targets, data_range=1.0, reduction='mean')

# Define combined loss function
def combined_loss(outputs, targets, alpha=0.5):
    mse_loss = F.mse_loss(outputs, targets)
    ssim_loss_val = ssim_loss(outputs, targets)
    return alpha * mse_loss + (1 - alpha) * ssim_loss_val    

# Create a grid of hyperparameter combinations
hyperparameter_combinations = list(itertools.product(learning_rates, dropout_probs))

# Initialize lists to store performance metrics
val_losses = []
num_epochs = 5
# Loop through each hyperparameter combination
for lr, dropout_prob in hyperparameter_combinations:
    # Create a new instance of the model with the specified hyperparameters
    model = CDAE_exp3(dropout_prob=dropout_prob)
    model.to(device)
    best_model_path = f'/home/riythas/Rishika/Results/result_02/lr_{lr}_dropout{dropout_prob}.pth'
    plot_save_pth   = f'/home/riythas/Rishika/Results/result_02/lr_{lr}_dropout{dropout_prob}.png'
    optimizer = optim.Adam(model.parameters(), lr=lr)
    # Train the model
    train_model(train_dataloader, val_dataloader, model, num_epochs, combined_loss, optimizer, best_model_path, plot_save_pth)

    def ssim_loss(outputs, targets):
        return 1 - ssim(outputs, targets, data_range=1.0, reduction='mean')

    # Define combined loss function
    def combined_loss(outputs, targets, alpha=0.5):
        mse_loss = F.mse_loss(outputs, targets)
        ssim_loss_val = ssim_loss(outputs, targets)
        return alpha * mse_loss + (1 - alpha) * ssim_loss_val 
        
    # Evaluate the model
    val_loss = evaluate_model(model, val_dataloader, combined_loss)
    val_losses.append(val_loss)

# Convert lists to numpy arrays for plotting
val_losses = np.array(val_losses)

# Reshape the val_losses array to match the grid shape
val_losses_grid = val_losses.reshape(len(learning_rates), len(dropout_probs))

# Plot the sensitivity plot
plt.figure(figsize=(8, 6))
for i, lr in enumerate(learning_rates):
    plt.plot(dropout_probs, val_losses_grid[i], label=f'LR={lr}')

plt.xlabel('Dropout Probability')
plt.ylabel('Validation Loss')
plt.title('Sensitivity Plot: Learning Rate vs Dropout Probability')
plt.savefig(f'{plot_save_dir}/Parameter_Sensitivity_Plot_2.png')
plt.legend()
plt.grid(True)
plt.show()





