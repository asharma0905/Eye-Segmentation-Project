from pytorch_grad_cam import GradCAM, HiResCAM, ScoreCAM, GradCAMPlusPlus, AblationCAM, XGradCAM, EigenCAM, FullGrad
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from torchvision.models import resnet50
from skimage.transform import resize
from PIL import Image
import torch
from torchvision import transforms
from pytorch_grad_cam.utils.model_targets import SemanticSegmentationTarget
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import resnet101
import os
import numpy as np
from PIL import Image
import cv2
import matplotlib.pyplot as plt

class PyramidPoolingModule(nn.Module):
    def __init__(self, in_channels=2048, pool_sizes=(1, 2, 3, 6)):
        super(PyramidPoolingModule, self).__init__()
        out_channels = in_channels // len(pool_sizes)
        self.pools = nn.ModuleList([
            nn.AdaptiveAvgPool2d(output_size=(size, size)) for size in pool_sizes
        ])
        self.conv_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ) for _ in pool_sizes
        ])

    def forward(self, x):
        input_size = x.shape[2:]
        pooled_outputs = [pool(x) for pool in self.pools]
        pooled_outputs = [conv(pooled_output) for pooled_output, conv in zip(pooled_outputs, self.conv_layers)]
        upsampled_outputs = [nn.functional.interpolate(pooled_output, size=input_size, mode='bilinear', align_corners=False) for pooled_output in pooled_outputs]
        x = torch.cat([x] + upsampled_outputs, dim=1)
        return x


class PSPNet(nn.Module):
    def __init__(self, num_classes=2, pretrained_backbone=True):
        super(PSPNet, self).__init__()
        backbone = resnet101(pretrained=pretrained_backbone)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        self.ppm = PyramidPoolingModule()
        self.final_conv = nn.Conv2d(2048 + 512 * 4, num_classes, kernel_size=1)
        self.upsample = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=False)

    def forward(self, x):
        x = self.backbone(x)
        x = self.ppm(x)
        x = self.final_conv(x)
        x = self.upsample(x)
        return x
def preprocess_image(image):
    # Define the necessary transformations for your PSPNet model
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor()
        # Add any other transformations required by your PSPNet model
    ])
    return preprocess(image)

input_images = ['./8_S_6.png', './10_S_15.png', './72_S_23.png', './150_S_0.png', './71_S_57.png']

preprocessed_images = []
for image_path in input_images:
    image = Image.open(image_path)
    preprocessed_image = preprocess_image(image)
    preprocessed_images.append(preprocessed_image)

# Load the state dictionary with map_location
model = PSPNet()
torch.save(model.state_dict(), 'model_params.pth')
state_dict = torch.load('model_params.pth',map_location=torch.device('cpu'))
model.load_state_dict(state_dict)

target_layers = [model.final_conv]
input_tensor = torch.stack(preprocessed_images) # Create an input tensor image for your model..
# Note: input_tensor can be a batch tensor with several images!

# Construct the CAM object once, and then re-use it on many images:

with GradCAM(model=model, target_layers=target_layers) as cam:
    output_shape = cam.model(input_tensor).shape
    batch_size, _, height, width = output_shape

    # Create a binary mask tensor with all elements set to 1
    mask = torch.ones(batch_size, 1, height, width, dtype=torch.bool)

    mask_numpy = mask.numpy()

    target_class_indices = [0]  # Replace with the index of the class(es) you want to visualize

    # Create a custom target for semantic segmentation
    targets = [SemanticSegmentationTarget(target_class_indices, mask_numpy)]

    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)

    '''cam = GradCAM(model=model, target_layers=target_layers)'''
    #print("Model output shape:", cam.outputs.shape)

    # You can also use it within a with statement, to make sure it is freed,
    # In case you need to re-create it inside an outer loop:
    # with GradCAM(model=model, target_layers=target_layers) as cam:
    #   ...

    # We have to specify the target we want to generate
    # the Class Activation Maps for.
    # If targets is None, the highest scoring category
    # will be used for every image in the batch.
    # Here we use ClassifierOutputTarget, but you can define your own custom targets
    # That are, for example, combinations of categories, or specific outputs in a non standard model.

    # You can also pass aug_smooth=True and eigen_smooth=True, to apply smoothing.
    #grayscale_cam = cam(input_tensor=input_tensor, targets=targets)

    # In this example grayscale_cam has only one image in the batch:
    for i in range(batch_size):
        # Convert grayscale_cam to NumPy array
        grayscale_cam_numpy = grayscale_cam[i, :]

        # Normalize grayscale_cam_numpy between 0 and 1
        # Compute min and max values of the heatmap
        min_value = np.nanmin(grayscale_cam_numpy)
        max_value = np.nanmax(grayscale_cam_numpy)

        # Check if min_value and max_value are both finite
        if np.isfinite(min_value) and np.isfinite(max_value):
            # Normalize the heatmap between 0 and 1, avoiding division by zero
            epsilon = 1e-8  # Small epsilon value to avoid division by zero
            grayscale_cam_numpy = (grayscale_cam_numpy - min_value) / (max_value - min_value + epsilon)
        else:
            # Handle cases where min_value and/or max_value are not finite
            # For example, if the heatmap contains all NaN values
            grayscale_cam_numpy = np.zeros_like(grayscale_cam_numpy)

        # Convert input image to NumPy array
        input_image_numpy = np.array(Image.open(input_images[i]))

        input_image_numpy = input_image_numpy.astype(np.float32) / 255.0

        image_weight = 0

        # Resize heatmap to match the dimensions of the input image
        heatmap_resized = resize(grayscale_cam_numpy, input_image_numpy.shape[:2], mode='constant', anti_aliasing=True)

        # Combine heatmap and input image
        visualization = (1 - image_weight) * heatmap_resized + image_weight * input_image_numpy

        # Show CAM on image
        #visualization = show_cam_on_image(input_image_numpy, grayscale_cam_numpy, use_rgb=True)
        plt.imshow(visualization)
        plt.show()
    # You can also get the model outputs without having to re-inference
    model_outputs = cam.outputs