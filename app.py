import torch
import torch.nn as nn
from torchvision import models, transforms
import gradio as gr
import numpy as np
from PIL import Image

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

labels = {
 0: 'bacterial_leaf_blight',
 1: 'bacterial_leaf_streak',
 2: 'bacterial_panicle_blight',
 3: 'blast',
 4: 'brown_spot',
 5: 'dead_heart',
 6: 'downy_mildew',
 7: 'hispa',
 8: 'normal',
 9: 'tungro'
 }
 
def inference_fn(model, image=None):  
    model.eval()
    image = image.to(device)  
    with torch.no_grad():
        output = model(image.unsqueeze(0))
    out = torch.nn.functional.softmax(output, dim=1).detach().cpu().numpy().flatten()   
    return out
    
    
def predict(image=None) -> dict:  
    # Convert numpy array to PIL Image if needed
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    
    # Define transforms for inference
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Apply transforms
    image = transform(image)
    
    # Load VGG16 model
    model = models.vgg16(weights=True)
    # Replace the classifier with our custom classifier
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, 10)
    model.load_state_dict(torch.load("paddy_model.pth", map_location=device))
    model.to(device)

    predicted = inference_fn(model, image)
  
    return {labels[i]: float(predicted[i]) for i in range(10)}
    

gr.Interface(
    fn=predict, 
    inputs=gr.Image(type="numpy"),
    outputs=gr.Label(num_top_classes=10),
    examples=["200005.jpg", "200006.jpg", "sheathark.jpg", "random.jpg"]
).launch(server_name="0.0.0.0", server_port=8000, share=False)
