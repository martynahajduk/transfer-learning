import warnings
from tqdm import TqdmWarning

warnings.filterwarnings('ignore', category=TqdmWarning)

import gradio as gr
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
class_names = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']

# model
print("Loading model...")
model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
model.classifier[6] = nn.Linear(4096, 6)
checkpoint = torch.load('saved_models/vgg16_baseline/best_model.pth', map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(device)
model.eval()
print("Model loaded!")

# preprocessing
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def denormalize(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return tensor * std + mean

def classify_with_gradcam(image):
    """
    Returns: predictions dict, grad-cam image
    """
    # transform
    img_tensor = transform(image).unsqueeze(0).to(device)

    # predict
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = F.softmax(output, dim=1)[0]
        predicted_idx = output.argmax(dim=1).item()

    # results dict
    results = {class_names[i]: float(probabilities[i]) for i in range(6)}

    # grad-cam
    target_layers = [model.features[-1]]
    cam = GradCAM(model=model, target_layers=target_layers)
    targets = [ClassifierOutputTarget(predicted_idx)]
    grayscale_cam = cam(input_tensor=img_tensor, targets=targets)[0]

    # prepare overlay
    img_denorm = denormalize(img_tensor[0].cpu())
    img_rgb = np.clip(img_denorm.permute(1, 2, 0).numpy(), 0, 1)
    cam_image = show_cam_on_image(img_rgb, grayscale_cam, use_rgb=True)

    return results, cam_image

# interface
demo = gr.Interface(
    fn=classify_with_gradcam,
    inputs=gr.Image(type="pil", label="Upload Image"),
    outputs=[
        gr.Label(num_top_classes=6, label="Predictions"),
        gr.Image(label="Grad-CAM (What the model sees)")
    ],
    title="Scene Classification + Grad-CAM",
    description="Upload an image to see the prediction and what the model focuses on"
)


if __name__ == "__main__":
    demo.launch(share=True)