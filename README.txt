Project: DESEG – A Denoising Segmentation Pipeline for eye images

This project focuses on bulding a ML pipeline to denoise noisy eye images and generate reliable 
segmentation maps on the denoised eye images.

This work can help tackle issues of noisy eye images negatively impacting the output segmentation 
maps by creating a combined pipeline of denoising autoencoder and PSPNet architecture to generate
the prediction maps which would aid in precise medical intervention and decision making.

This folder contains all the codes used for building and training the models, generated results 
and saved best models after training for both the architectures of the ML pipeline, namely
Convolutional Denoising Autoencoder and PSPNet. It also contains the codes and generated results
for GradCAM which was used for model interpretation and visualisation of both the models. 
It also includes the GUI mock up video explaining the GUI we built for processing of input images
to generate final segementation output through the aforementioned DESEG pipeline. 

Project Authors: Dhanush Babu, Rishika Iytha Sridhar, Amartya Sharma   