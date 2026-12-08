import torch
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from models.species_classifier import SeedSpeciesClassifier, SPECIES_MAP

def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = SeedSpeciesClassifier(num_classes=len(SPECIES_MAP)).to(device)
    model.load_state_dict(torch.load("models/species_classifier.pt", map_location=device))
    model.eval()
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_dataset = datasets.ImageFolder(root='dataset/val', transform=transform)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    print(f"Validation Accuracy: {100 * correct / total:.2f}%")

if __name__ == "__main__":
    evaluate()
