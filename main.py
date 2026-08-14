'''
CS 3780: All About Birds Competition
Owen Karmel
AI Use: AI was used for model architecture (models.py) as well as the code
in main.py. Gemini 3.1 Pro was used for all functions/classes except for 
BirdCallCNN, where I gave Claude Sonnet 4.6 a try. This was the first time
I attempted a "vibe coding" approach on any particular assignment, and I wanted
to see how well this approach would do. To be honest, it was very sucessful on
the Pipeline class in main.py, it produced a ton of great functionality and helped
me run the models on cuda locally. It even found a few tweaks, such as putting 
the pytorch tensors in VRAM, that improved performance. However, I'm not sure that
it had a conseptual understanding of evaluating experiments and took the poor
test accuracy seriously. It kept making minor tweaks and boldly declaring it 
would obtain great accuracy. If I had another week or so to devote to this project,
I would find a sucsessful ML paper and "manually" implement the architecture used
there, rather than going with the basic CNN setup.
'''
import models
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, SubsetRandomSampler
from torchvision import datasets, transforms
from sklearn.model_selection import KFold
import numpy as np
import os
import copy
from sklearn.metrics import confusion_matrix, classification_report
import csv
from PIL import Image
from torch.utils.data import Dataset
import time
import torch.backends.cudnn as cudnn
cudnn.benchmark = True

class UnlabeledTestDataset(Dataset):
    """
    A custom dataset to load a folder of unlabeled .png files for inference.
    """
    def __init__(self, img_dir, transform):
        self.img_dir = img_dir
        # Grab all png files and sort them numerically (1.png, 2.png, 10.png, etc.)
        self.img_names = sorted(
            [f for f in os.listdir(img_dir) if f.endswith('.png')],
            key=lambda x: int(x.split('.')[0])
        )
        self.transform = transform

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.img_dir, img_name)
        
        # Load image and convert to grayscale
        image = Image.open(img_path).convert('L')
        
        # Apply the exact same transforms used on the training set
        if self.transform:
            image = self.transform(image)
            
        return image, img_name

@torch.no_grad() # We don't want PyTorch to track gradients for data augmentation
def apply_spec_augment(inputs, max_mask_pct=0.01, n_freq_masks=1, n_time_masks=1):
    """
    Applies Frequency and Time masking to a batch of spectrograms on the GPU.
    
    Args:
        inputs: Tensor of shape (Batch, Channels, Height, Width)
        max_mask_pct: Maximum percentage of the image to mask out (0.2 = 20%)
        n_freq_masks: Number of horizontal bars to black out
        n_time_masks: Number of vertical bars to black out
    """
    B, C, H, W = inputs.shape
    
    # Clone the batch so we don't accidentally modify the original dataset in memory
    augmented_inputs = inputs.clone()
    
    for i in range(B):
        # 1. Frequency Masking (Horizontal)
        for _ in range(n_freq_masks):
            # Calculate a random thickness for the mask
            f_thickness = torch.randint(0, int(H * max_mask_pct) + 1, (1,)).item()
            if f_thickness > 0:
                # Choose a random starting y-coordinate
                f0 = torch.randint(0, H - f_thickness + 1, (1,)).item()
                augmented_inputs[i, :, f0:f0 + f_thickness, :] = 0.0

        # 2. Time Masking (Vertical)
        for _ in range(n_time_masks):
            # Calculate a random thickness for the mask
            t_thickness = torch.randint(0, int(W * max_mask_pct) + 1, (1,)).item()
            if t_thickness > 0:
                # Choose a random starting x-coordinate
                t0 = torch.randint(0, W - t_thickness + 1, (1,)).item()
                augmented_inputs[i, :, :, t0:t0 + t_thickness] = 0.0
                
    return augmented_inputs


class Pipeline:
    def __init__(self, tensor_file, k_folds=5, batch_size=32, epochs=10, learning_rate=1e-3,weight_classes=False):
        self.tensor_file = tensor_file
        self.k_folds = k_folds
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Pipeline initialized using device: {self.device}")
        

        if weight_classes == True:
            # We now unpack the dataset, classes, AND the calculated class weights
            self.dataset, self.classes, class_weights = self.load_dataset_with_weights()
        
            # Pass the weights into the loss function
            self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            self.dataset, self.classes = self.load_dataset()
            self.criterion = nn.CrossEntropyLoss()
    
    def load_dataset(self):
        print(f"Loading pre-processed data from {self.tensor_file}...")
        data_dict = torch.load(self.tensor_file)
        
        # MOVE TO GPU IMMEDIATELY!
        X = data_dict['images'].to(self.device)
        y = data_dict['labels'].to(self.device)
        classes = data_dict['classes']
        
        # Now the TensorDataset lives entirely in VRAM
        dataset = torch.utils.data.TensorDataset(X, y)
        
        print(f"Loaded {len(dataset)} images across {len(classes)} classes directly into VRAM.")
        return dataset, classes
    

    def load_dataset_with_weights(self):
        print(f"Loading pre-processed data from {self.tensor_file}...")
        data_dict = torch.load(self.tensor_file)
        
        X = data_dict['images'].to(self.device)
        y = data_dict['labels'].to(self.device)
        classes = data_dict['classes']
        
        dataset = torch.utils.data.TensorDataset(X, y)
        
        num_classes = len(classes)
        total_samples = len(y)
        
        # Count the frequency of each class in the dataset
        class_counts = torch.bincount(y)
        
        # Apply the balanced weighting formula
        # We add a tiny epsilon (1e-8) to prevent division by zero just in case a class is entirely missing
        class_weights_tensor = total_samples / (num_classes * class_counts.float() + 1e-8)
        
        print(f"Loaded {len(dataset)} images across {num_classes} classes directly into VRAM.")
        return dataset, classes, class_weights_tensor
    
    def train_epoch(self, model, dataloader, optimizer):

        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in dataloader:
            inputs, labels = inputs.to(self.device), labels.to(self.device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        epoch_loss = running_loss / total
        epoch_acc = correct / total
        return epoch_loss, epoch_acc

    def train_epoch_spec_augment(self, model, dataloader, optimizer, max_mask_pct=0.01, n_freq_masks=1, n_time_masks=1):
        """
        Handles the training loop for a single epoch.
        """
        model.train()
        running_loss = torch.tensor(0.0, device=self.device)
        correct = torch.tensor(0, device=self.device)
        total = 0

        for inputs, labels in dataloader:
            
            # --- Apply SpecAugment to the training batch ---
            inputs = apply_spec_augment(inputs, max_mask_pct=max_mask_pct, n_freq_masks=n_freq_masks, n_time_masks=n_time_masks)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum()

        epoch_loss = running_loss.item() / total
        epoch_acc = correct.item() / total
        return epoch_loss, epoch_acc

    def validate_epoch(self, model, dataloader):
        """
        Handles the validation/evaluation loop for a single epoch.
        """
        model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, labels in dataloader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = model(inputs)
                loss = self.criterion(outputs, labels)

                running_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        epoch_loss = running_loss / total
        epoch_acc = correct / total
        return epoch_loss, epoch_acc

    def run_k_fold_cv(self, model_class, early_stop_patience=None, lr_patience=None, spec_augment=None):
        """
        Executes K-Fold Cross Validation.
        Allows optional Early Stopping, Learning Rate Scheduling, and SpecAugment via arguments.
        """
        kfold = KFold(n_splits=self.k_folds, shuffle=True, random_state=42)
        fold_results = {}
        
        for fold, (train_ids, val_ids) in enumerate(kfold.split(self.dataset)):
            print(f"\n--- Starting Fold {fold + 1} of {self.k_folds} ---")

            train_subsampler = SubsetRandomSampler(train_ids)
            val_subsampler = SubsetRandomSampler(val_ids)

            trainloader = DataLoader(self.dataset, batch_size=self.batch_size, sampler=train_subsampler, num_workers=0)
            valloader = DataLoader(self.dataset, batch_size=self.batch_size, sampler=val_subsampler, num_workers=0)

            num_classes = len(self.classes)
            model = model_class(num_classes=num_classes).to(self.device)
            
            optimizer = optim.Adam(model.parameters(), lr=self.learning_rate, weight_decay=1e-4)

            # --- Optional: Initialize the Scheduler ---
            scheduler = None
            if lr_patience is not None:
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, 
                    mode='min', 
                    factor=0.5, 
                    patience=lr_patience
                )

            # --- Optional: Early Stopping Setup ---
            best_val_loss = float('inf')
            epochs_no_improve = 0
            best_model_weights = None

            for epoch in range(self.epochs):
                start_time = time.perf_counter()

                current_lr = optimizer.param_groups[0]['lr']

                # --- Conditional Training Pass ---
                if spec_augment is not None:
                    max_mask_pct,n_freq_masks,n_time_masks= spec_augment
                    train_loss, train_acc = self.train_epoch_spec_augment(model, trainloader, optimizer,max_mask_pct,n_freq_masks,n_time_masks)
                else:
                    train_loss, train_acc = self.train_epoch(model, trainloader, optimizer)
                    
                val_loss, val_acc = self.validate_epoch(model, valloader)
                
                # --- Optional: Step the Scheduler ---
                if scheduler is not None:
                    scheduler.step(val_loss)
                
                
                
                print(f"Fold {fold+1} | Epoch {epoch+1}/{self.epochs} | LR: {current_lr:.6f} | "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Time: {time.perf_counter() - start_time}")

                # --- Optional: Early Stopping Logic ---
                if early_stop_patience is not None:
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        epochs_no_improve = 0
                        best_model_weights = copy.deepcopy(model.state_dict())
                    else:
                        epochs_no_improve += 1
                        
                        if epochs_no_improve >= early_stop_patience:
                            print(f"\n[!] Early stopping triggered for Fold {fold+1}!")
                            print(f"[!] Restoring model to the best weights (from {epochs_no_improve} epochs ago).")
                            model.load_state_dict(best_model_weights)
                            break 
            
            # Run the full diagnostic on the best model for this fold
            self.evaluate_and_print_matrix(model, valloader)
            
            final_val_loss, final_val_acc = self.validate_epoch(model, valloader)
            fold_results[fold] = final_val_acc
            print(f"Final Validation Accuracy for Fold {fold+1}: {final_val_acc * 100:.2f}%\n")
        
        print(f"\n--- K-Fold Cross Validation Results ---")
        sum_acc = 0.0
        for key, value in fold_results.items():
            print(f"Fold {key+1}: {value * 100:.2f} %")
            sum_acc += value
        print(f"Average Accuracy: {(sum_acc/self.k_folds) * 100:.2f} %")

    def evaluate_and_print_matrix(self, model, dataloader):
        """
        Evaluates the model and prints a Confusion Matrix and Classification Report.
        """
        model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for inputs, labels in dataloader:
                # Note: inputs and labels are already on self.device
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                
                # Move results back to CPU to use with Scikit-Learn
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        print("\n" + "="*50)
        print(" FINAL FOLD EVALUATION")
        print("="*50)
        
        print("\n--- Classification Report ---")
        # target_names maps the raw integers back to your actual bird species names
        report = classification_report(all_labels, all_preds, target_names=self.classes, zero_division=0)
        print(report)
        
        print("\n--- Confusion Matrix ---")
        cm = confusion_matrix(all_labels, all_preds)
        print(cm)
        print("="*50 + "\n")

    def generate_submission(self, model_class, test_dir, output_file='submission.csv', early_stop_patience=None, lr_patience=None, spec_augment=None):
        """
        Trains a model on the dataset, predicts on the unlabeled test set, and saves a CSV.
        Includes optional Early Stopping, LR Scheduling, and SpecAugment.
        """
        print("\n" + "="*50)
        print(" INITIATING FINAL FULL-DATASET TRAINING")
        print("="*50)

        num_classes = len(self.classes)
        model = model_class(num_classes=num_classes).to(self.device)
        optimizer = optim.Adam(model.parameters(), lr=self.learning_rate, weight_decay=1e-4)

        # --- Handle Validation Requirement ---
        use_validation = (early_stop_patience is not None) or (lr_patience is not None)
        
        if use_validation:
            print("[INFO] Creating a 90/10 train/val split for Early Stopping / LR Scheduling.")
            val_size = int(0.10 * len(self.dataset))
            train_size = len(self.dataset) - val_size
            # Randomly split the dataset
            train_ds, val_ds = torch.utils.data.random_split(self.dataset, [train_size, val_size])
            
            trainloader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, num_workers=0)
            valloader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False, num_workers=0)
        else:
            print("[INFO] Training on 100% of the dataset.")
            trainloader = DataLoader(self.dataset, batch_size=self.batch_size, shuffle=True, num_workers=0)
            valloader = None

        # --- Optional: Initialize the Scheduler ---
        scheduler = None
        if lr_patience is not None:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=lr_patience
            )

        # --- Optional: Early Stopping Setup ---
        best_val_loss = float('inf')
        epochs_no_improve = 0
        best_model_weights = None

        for epoch in range(self.epochs):
            current_lr = optimizer.param_groups[0]['lr']

            # --- Conditional Training Pass ---
            if spec_augment is not None:
                max_mask_pct, n_freq_masks, n_time_masks = spec_augment
                train_loss, train_acc = self.train_epoch_spec_augment(model, trainloader, optimizer, max_mask_pct, n_freq_masks, n_time_masks)
            else:
                train_loss, train_acc = self.train_epoch(model, trainloader, optimizer)

            # --- Conditional Validation Pass ---
            if use_validation:
                val_loss, val_acc = self.validate_epoch(model, valloader)
                
                if scheduler is not None:
                    scheduler.step(val_loss)

                print(f"Full Train | Epoch {epoch+1}/{self.epochs} | LR: {current_lr:.6f} | "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

                # Early Stopping Logic
                if early_stop_patience is not None:
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        epochs_no_improve = 0
                        best_model_weights = copy.deepcopy(model.state_dict())
                    else:
                        epochs_no_improve += 1
                        
                        if epochs_no_improve >= early_stop_patience:
                            print(f"\n[!] Early stopping triggered!")
                            print(f"[!] Restoring model to the best weights (from {epochs_no_improve} epochs ago).")
                            model.load_state_dict(best_model_weights)
                            break
            else:
                # If no validation set, just print training metrics
                print(f"Full Train | Epoch {epoch+1}/{self.epochs} | LR: {current_lr:.6f} | "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")

        # Ensure we load the best weights even if the loop finished without triggering the 'break'
        if use_validation and best_model_weights is not None:
            print("\n[INFO] Loading the best model weights for final test inference...")
            model.load_state_dict(best_model_weights)
            
        print("\nTraining Complete. Starting Inference on Test Set...")

        # --- Setup the Test Dataset and DataLoader ---
        test_transform = transforms.Compose([
            transforms.Resize((64,32)), 
            transforms.ToTensor(),
            transforms.Normalize(mean=[0], std=[1])
        ])
        
        test_dataset = UnlabeledTestDataset(img_dir=test_dir, transform=test_transform)
        testloader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=0)

        # --- Run Inference ---
        model.eval()
        predictions = []

        with torch.no_grad():
            for images, filenames in testloader:
                images = images.to(self.device)
                outputs = model(images)
                
                _, predicted_idx = outputs.max(1)
                
                for i in range(len(filenames)):
                    bird_name = self.classes[predicted_idx[i].item()]
                    predictions.append([filenames[i], bird_name])

        # --- Write to CSV ---
        print(f"\nWriting {len(predictions)} predictions to {output_file}...")
        with open(output_file, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['file_name', 'label'])
            writer.writerows(predictions)

        print("Done! Good luck on the leaderboard!")

def calculate_random_baselines(data_dir):
    """
    Counts image files per class and calculates theoretical baseline accuracies.
    """
    class_counts = {}
    total_examples = 0
    
    # Iterate through the train directory
    for class_name in os.listdir(data_dir):
        class_dir = os.path.join(data_dir, class_name)
        
        # Ensure we are only looking at directories
        if os.path.isdir(class_dir):
            # Count the number of files in the directory
            num_files = len([f for f in os.listdir(class_dir) if os.path.isfile(os.path.join(class_dir, f))])
            class_counts[class_name] = num_files
            total_examples += num_files
            
    num_classes = len(class_counts)
    
    if total_examples == 0:
        print("No files found. Please check the directory path.")
        return

    # --- Print Dataset Statistics ---
    print(f"Total examples: {total_examples}")
    print(f"Number of classes: {num_classes}\n")
    
    print("--- Class Distribution ---")
    for cls, count in class_counts.items():
        proportion = count / total_examples
        print(f"{cls:<25} {count} files ({proportion * 100:.2f}%)")
        
    
    #  Stratified Random (Sum of squared probabilities)
    stratified_acc = sum((count / total_examples) ** 2 for count in class_counts.values())
    
    # 3. Majority Class (Always predicting the most frequent class)
    majority_class = max(class_counts, key=class_counts.get)
    majority_acc = class_counts[majority_class] / total_examples
    
    print("\n--- Theoretical Expected Accuracies ---")
    print(f"Stratified Random Guessing: {stratified_acc * 100:.2f}%")
    print(f"Majority Class Classifier:  {majority_acc * 100:.2f}% (Always guessing '{majority_class}')")

    
    


if __name__ == '__main__':
    # Define the path based on your file tree
    tensor_file = 'bird_spectrograms_64x32.pt'
    data_directory=r'C:\Users\iamco\Desktop\CS 3780 Kaggle\cs-3780-5780-spring-2026-all-about-birds\All_about_Birds\All_about_Birds\train'
    test_directory = 'cs-3780-5780-spring-2026-all-about-birds/All_about_Birds/All_about_Birds/test'

    
    #calculate_random_baselines(data_dir=data_directory) # 23.56% (Always guessing 'Flycatcher')

    #pipeline = Pipeline(tensor_file=tensor_file, k_folds=5, batch_size=128, epochs=10, learning_rate= 1e-3)
    #pipeline.run_k_fold_cv(models.SimplePerceptron) Average Accuracy: 29.05 %

    #pipeline = Pipeline(tensor_file=tensor_file, k_folds=5, batch_size=128, epochs=50, learning_rate= 2e-3)
    #pipeline.run_k_fold_cv(models.myCNN) # Average Accuracy: 36.77 %

    #pipeline = Pipeline(tensor_file=tensor_file, k_folds=5, batch_size=128, epochs=50, learning_rate= 2e-3)
    #pipeline.run_k_fold_cv_with_patience(models.myCNN,patience=5) # Average Accuracy: 40.33 %

    #pipeline = Pipeline(tensor_file=tensor_file, k_folds=5, batch_size=128, epochs=50, learning_rate= 2e-3)
    #pipeline.run_k_fold_cv_with_patience(models.myCNN2,patience=5) Average Accuracy: 38.46 %

    #pipeline = Pipeline(tensor_file=tensor_file, k_folds=5, batch_size=128, epochs=100, learning_rate= 2e-3)
    #pipeline.run_k_fold_cv_lr_scheduler(models.myCNN, early_stop_patience=10, lr_patience=5) # Average Accuracy: 40.44 %

    #pipeline = Pipeline(tensor_file=tensor_file, k_folds=5, batch_size=128, epochs=200, learning_rate= 2e-3)
    #pipeline.run_k_fold_cv_lr_scheduler(models.myResNet, early_stop_patience=20, lr_patience=5) # Average Accuracy: 43.51 %

    # Implemented Class weighting, also merged different k_fold_cv methods
    #pipeline = Pipeline(tensor_file=tensor_file, k_folds=5, batch_size=128, epochs=100, learning_rate= 2e-3,weight_classes=True)
    #pipeline.run_k_fold_cv(models.myCNN, early_stop_patience=10, lr_patience=5) # Average Accuracy: 40.44 % -> 32.78%
    
    #pipeline = Pipeline(tensor_file=tensor_file, k_folds=5, batch_size=128, epochs=100, learning_rate= 2e-3,weight_classes=True)
    #pipeline.run_k_fold_cv(models.myCNN, early_stop_patience=10, lr_patience=5, spec_augment=(.01,1,1)) # Accuracy: 33.67 %
    
    
    #pipeline = Pipeline(tensor_file=tensor_file, k_folds=5, batch_size=128, epochs=400, learning_rate= 2e-3,weight_classes=True)
    #pipeline.run_k_fold_cv(models.myResNet, early_stop_patience=30, lr_patience=5, spec_augment=(.01,1,1)) # Accuracy: 39.42%
    
    #pipeline = Pipeline(tensor_file=tensor_file, k_folds=5, batch_size=128, epochs=30, learning_rate= 1e-3,weight_classes=True)
    #pipeline.run_k_fold_cv(models.myCNN, early_stop_patience=15, lr_patience=5, spec_augment=(0.15, 1, 1)) # 3 s / epoch
    #pipeline.generate_submission(models.myCNN, test_dir=test_directory, spec_augment=(.01,1,1)) # Submission Accuracy: 32.2 %

    #pipeline = Pipeline(tensor_file=tensor_file, k_folds=5, batch_size=128, epochs=30, learning_rate= 1e-3,weight_classes=True)
    #pipeline.run_k_fold_cv(models.myResNet, early_stop_patience=15, lr_patience=5, spec_augment=(0.15, 1, 1)) # 23 s/ epoch
    #pipeline.generate_submission(models.myResNet, test_dir=test_directory, spec_augment=(.01,1,1)) # Submission Accuracy: 38%
    
    #pipeline = Pipeline(tensor_file=tensor_file, k_folds=5, batch_size=128, epochs=50, learning_rate=1e-3)
    #pipeline.run_k_fold_cv(models.myResNet2, early_stop_patience=15, lr_patience=5, spec_augment=(0.15, 1, 1)) # 66 s/epoch
    #pipeline.generate_submission(models.myResNet, test_dir=test_directory, spec_augment=(.15,1,1)) # Submission Accuracy: 43 %

    #pipeline = Pipeline(tensor_file=tensor_file, k_folds=5, batch_size=64, epochs=50, learning_rate=1e-3)
    #pipeline.run_k_fold_cv(models.myCNN, early_stop_patience=15, lr_patience=5, spec_augment=(0.15, 1, 1)) # 66 s/epoch

    pipeline = Pipeline(tensor_file=tensor_file, k_folds=5, batch_size=64, epochs=30, learning_rate=1e-3)
    pipeline.generate_submission(models.BirdCallCNN, test_dir=test_directory, spec_augment=(.15,1,1)) # 

