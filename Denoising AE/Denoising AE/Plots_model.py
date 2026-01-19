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

cmn_pth = '/labs/kamaleswaranlab/HIV-study/comb/'
train_pth        = cmn_pth + "Dataset/train/"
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
fraction = 0.03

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
test_dataloader = DataLoader(test_dataset, batch_size=4, sampler=test_sampler)
val_dataloader = DataLoader(val_dataset, batch_size=4, sampler=val_sampler)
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
            progress_bar.set_postfix({'Training Loss': running_loss / len(train_dataloader)})
        
        train_loss = running_loss / len(train_dataloader)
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
    
    return train_losses, val_losses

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
    return total_loss / len(dataloader.dataset)


# Define SSIM loss function
def ssim_loss(outputs, targets):
    return 1 - ssim(outputs, targets, data_range=1.0, reduction='mean')

# Define combined loss function
def combined_loss(outputs, targets, alpha=0.5):
    mse_loss = F.mse_loss(outputs, targets)
    ssim_loss_val = ssim_loss(outputs, targets)
    return alpha * mse_loss + (1 - alpha) * ssim_loss_val    



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize the model
model = CDAE_exp3(dropout_prob=0.3).to(device)
num_epochs = 10

optimizer = optim.Adam(model.parameters(), lr=0.001)

# best_model_path = '/home/riythas/Rishika/Results/best_model_exp_03_new.pth'
# plot_save_pth   = '/home/riythas/Rishika/Results/Training_validation_losses_exp_03_new.png'
# train_model(train_dataloader,val_dataloader,model,num_epochs,combined_loss,optimizer,best_model_path,plot_save_pth)

# def plot_parameter_sensitivity_drop(model, train_dataloader, val_dataloader, num_epochs, criterion, optimizer_params, param_values, param_name, plot_save_dir):
#     train_losses_dict = {}
#     val_losses_dict = {}
    
#     for value in param_values:
#         # Modify the model architecture if needed based on the parameter being optimized
#         if param_name == 'dropout_prob':
#             model = CDAE_exp3(dropout_prob=value).to(device)
#         elif param_name == 'lr':
#             optimizer_params[param_name] = value
#         elif param_name == 'weight_decay':
#             optimizer_params[param_name] = value
        
#         optimizer = optim.Adam(model.parameters(), **optimizer_params)
#         model_path = f'/home/riythas/Rishika/Results/best_model_exp_03_new_{param_name}_{value}.pth'
#         plot_path = f'{plot_save_dir}/Training_validation_losses_exp_03_new_{param_name}_{value}.png'
        
#         train_losses, val_losses = train_model(train_dataloader, val_dataloader, model, num_epochs, criterion, optimizer, model_path, plot_path)
#         train_losses_dict[value] = train_losses
#         val_losses_dict[value] = val_losses
    
    # Plot Parameter Sensitivity Plot
    # plt.figure(figsize=(10, 6))
    # for value in param_values:
    #     plt.plot(range(1, num_epochs + 1), train_losses_dict[value], label=f'{param_name}={value}: Train Loss')
    #     plt.plot(range(1, num_epochs + 1), val_losses_dict[value], label=f'{param_name}={value}: Val Loss')
    # plt.xlabel('Epoch')
    # plt.ylabel('Loss')
    # plt.title('Parameter Sensitivity Plot')
    # plt.legend()
    # plt.savefig(f'{plot_save_dir}/Parameter_Sensitivity_Plot.png')
    # plt.show()

import numpy as np

# # Function to train model with different parameter values and plot losses
# def plot_parameter_sensitivity(model, train_dataloader, val_dataloader, num_epochs, criterion, optimizer_params, param_values, param_name, plot_save_dir):
#     train_losses_dict = {}
#     val_losses_dict = {}
    
#     for value in param_values:
#         optimizer = optim.Adam(model.parameters(), **{param_name: value, **optimizer_params})
#         model_path = f'/home/riythas/Rishika/Results/best_model_exp_03_new_{param_name}_{value}.pth'
#         plot_path = f'{plot_save_dir}/Training_validation_losses_exp_03_new_{param_name}_{value}.png'
        
#         train_losses, val_losses = train_model(train_dataloader, val_dataloader, model, num_epochs, criterion, optimizer, model_path, plot_path)
#         train_losses_dict[value] = train_losses
#         val_losses_dict[value] = val_losses
    
#     # Plot Parameter Sensitivity Plot
#     plt.figure(figsize=(10, 6))
#     for value in param_values:
#         plt.plot(range(1, num_epochs + 1), train_losses_dict[value], label=f'{param_name}={value}: Train Loss')
#         plt.plot(range(1, num_epochs + 1), val_losses_dict[value], label=f'{param_name}={value}: Val Loss')
#     plt.xlabel('Epoch')
#     plt.ylabel('Loss')
#     plt.title('Parameter Sensitivity Plot')
#     plt.legend()
#     plt.savefig(f'{plot_save_dir}/Parameter_Sensitivity_Plot.png')
#     plt.show()

# Function to evaluate model robustness
def evaluate_model_robustness(model, train_dataloader, val_dataloader, num_epochs, criterion, optimizer_params, noise_levels, plot_save_dir):
    val_losses_list = []
    
    for noise_level in noise_levels:
        # Add noise to the data
        noisy_train_dataloader = add_noise_to_data(train_dataloader, noise_level)
        
        # Train the model
        optimizer = optim.Adam(model.parameters(), **optimizer_params)
        model_path = f'/home/riythas/Rishika/Results/best_model_exp_03_new_noise_{noise_level}.pth'
        plot_path = f'{plot_save_dir}/Training_validation_losses_exp_03_new_noise_{noise_level}.png'
        train_losses, val_losses = train_model(noisy_train_dataloader, val_dataloader, model, num_epochs, criterion, optimizer, model_path, plot_path)
        
        val_losses_list.append(val_losses)
    
    # Plot Model Robustness Plot
    plt.figure(figsize=(10, 6))
    for i, noise_level in enumerate(noise_levels):
        plt.plot(range(1, num_epochs + 1), val_losses_list[i], label=f'Noise Level={noise_level}')
    plt.xlabel('Epoch')
    plt.ylabel('Validation Loss')
    plt.title('Model Robustness Plot')
    plt.legend()
    plt.savefig(f'{plot_save_dir}/Model_Robustness_Plot.png')
    plt.show()

from tqdm import tqdm

def add_noise_to_data(dataloader, noise_level):
    noisy_data = []
    total_batches = len(dataloader)
    with tqdm(total=total_batches, desc='Adding Noise') as pbar:
        for data, target in dataloader:
            # Add noise to the data
            noisy_data.append((data + noise_level * torch.randn_like(data), target))
            pbar.update(1)
    return noisy_data

# Define parameters for sensitivity analysis and model robustness evaluation
learning_rates = [0.0001, 0.001, 0.01]
dropout_probs = [0.3, 0.5, 0.7]
weight_decays = [1e-5, 1e-4, 1e-3]
noise_levels = [0.1, 0.2, 0.4, 0.5, 0.7, 1.0]

# Run sensitivity analysis for learning rate
# plot_parameter_sensitivity(model, train_dataloader, val_dataloader, num_epochs, combined_loss, {'lr': 0.0001}, learning_rates, 'lr', '/home/riythas/Rishika/Results')

# Run sensitivity analysis for dropout probability
# plot_parameter_sensitivity_drop(model, train_dataloader, val_dataloader, num_epochs, combined_loss, {}, dropout_probs, 'dropout_prob', '/home/riythas/Rishika/Results')

# Run sensitivity analysis for weight decay
# plot_parameter_sensitivity(model, train_dataloader, val_dataloader, num_epochs, combined_loss, {}, weight_decays, 'weight_decay', '/home/riythas/Rishika/Results')

# Evaluate model robustness with different noise levels
evaluate_model_robustness(model, train_dataloader, val_dataloader, num_epochs, combined_loss, {}, noise_levels, '/home/riythas/Rishika/Results')













