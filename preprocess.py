import os
import torch
from torchvision import datasets, transforms

def create_tensor_dataset(data_dir, output_file):
    print(f"Loading images from {data_dir}...")
    
    # Define the exact same transforms you used in the original Pipeline
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((64, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0], std=[1])
    ])
    
    # We use ImageFolder just to do the initial heavy lifting of file reading
    temp_dataset = datasets.ImageFolder(root=data_dir, transform=transform)
    
    all_images = []
    all_labels = []
    
    print(f"Processing {len(temp_dataset)} images. This may take a few minutes")
    
    # Extract all images and labels into lists
    for img, label in temp_dataset:
        all_images.append(img)
        all_labels.append(torch.tensor(label))
        
    # Stack lists into a single continuous block of memory
    print("Stacking tensors...")
    X = torch.stack(all_images)
    y = torch.stack(all_labels)
    
    # Save the tensors, along with the class mapping so we don't lose the bird names
    dataset_dict = {
        'images': X,
        'labels': y,
        'classes': temp_dataset.classes
    }
    
    print(f"Saving to {output_file}...")
    torch.save(dataset_dict, output_file)
    
    file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
    print(f"Done! Created {output_file} ({file_size_mb:.2f} MB)")
    print(f"Tensor shape: {X.shape}")

if __name__ == "__main__":
    # Point this to your actual directory
    data_directory = 'cs-3780-5780-spring-2026-all-about-birds/All_about_Birds/All_about_Birds/train'
    output_filepath = 'bird_spectrograms_64x32.pt'
    
    create_tensor_dataset(data_directory, output_filepath)