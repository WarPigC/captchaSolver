import os
import string
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm

# Configuration
IMAGE_DIR = "dataset/images"
BATCH_SIZE = 128
EPOCHS = 10
LEARNING_RATE = 0.001
HEIGHT = 40

# Character mappings
CHAR_SET = string.ascii_uppercase + string.ascii_lowercase + string.digits
IDX_TO_CHAR = {i+1: c for i, c in enumerate(CHAR_SET)}
CHAR_TO_IDX = {c: i+1 for i, c in enumerate(CHAR_SET)}
NUM_CLASSES = len(CHAR_SET) + 1 # +1 for CTC blank (index 0)

# Model Definition
class CRNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # Input: (1, 40, W)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # -> (32, 20, W/2)
            
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # -> (64, 10, W/4)
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # -> (128, 5, W/8)
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d((5, 1), (5, 1)) # -> (256, 1, W/8)
        )
        
        self.rnn = nn.GRU(256, 128, bidirectional=True, num_layers=2, batch_first=False)
        self.fc = nn.Linear(256, num_classes)
        
    def forward(self, x):
        # x: (B, 1, 40, W)
        conv = self.cnn(x) # (B, 256, 1, W_out)
        conv = conv.squeeze(2) # (B, 256, W_out)
        conv = conv.permute(2, 0, 1) # (W_out, B, 256)
        
        rnn_out, _ = self.rnn(conv) # (W_out, B, 256)
        output = self.fc(rnn_out) # (W_out, B, num_classes)
        return output

# Dataset & DataLoader
class CaptchaDataset(Dataset):
    def __init__(self, image_dir):
        self.image_dir = image_dir
        self.image_files = [f for f in os.listdir(image_dir) if f.endswith('.png')]
        
    def __len__(self):
        return len(self.image_files)
        
    def __getitem__(self, idx):
        filename = self.image_files[idx]
        label = filename.split('_')[0]
        
        img = Image.open(os.path.join(self.image_dir, filename)).convert('L')
        # Normalize to 0-1
        img_array = np.array(img, dtype=np.float32) / 255.0
        # Normalizing around 0.5 can help training
        img_array = (img_array - 0.5) / 0.5 
        img_tensor = torch.from_numpy(img_array).unsqueeze(0)
        
        target = [CHAR_TO_IDX[c] for c in label]
        return img_tensor, target

def collate_fn(batch):
    images, targets = zip(*batch)
    max_w = max(img.shape[2] for img in images)
    
    padded_images = []
    input_lengths = []
    for img in images:
        c, h, w = img.shape
        pad_w = max_w - w
        # Pad with background color (normalized 1.0 -> (1-0.5)/0.5 = 1.0)
        padded = F.pad(img, (0, pad_w, 0, 0), value=1.0)
        padded_images.append(padded)
        input_lengths.append(w // 8)
        
    padded_images = torch.stack(padded_images)
    target_lengths = [len(t) for t in targets]
    targets = torch.tensor([c for t in targets for c in t], dtype=torch.long)
    input_lengths = torch.tensor(input_lengths, dtype=torch.long)
    target_lengths = torch.tensor(target_lengths, dtype=torch.long)
    
    return padded_images, targets, input_lengths, target_lengths

# Training Loop
def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    dataset = CaptchaDataset(IMAGE_DIR)
    
    # 90/10 Split
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                              collate_fn=collate_fn, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                            collate_fn=collate_fn, num_workers=4, pin_memory=True)
    
    model = CRNN(NUM_CLASSES).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    
    best_val_loss = float('inf')
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for images, targets, input_lengths, target_lengths in pbar:
            images = images.to(device)
            targets = targets.to(device)
            input_lengths = input_lengths.to(device)
            target_lengths = target_lengths.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            
            log_probs = F.log_softmax(outputs, dim=2)
            
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for images, targets, input_lengths, target_lengths in val_loader:
                images = images.to(device)
                targets = targets.to(device)
                input_lengths = input_lengths.to(device)
                target_lengths = target_lengths.to(device)
                
                outputs = model(images)
                log_probs = F.log_softmax(outputs, dim=2)
                loss = criterion(log_probs, targets, input_lengths, target_lengths)
                val_loss += loss.item()
                
        val_loss /= len(val_loader)
        print(f"Epoch {epoch+1} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "best_model.pt")
            print("Saved new best model.")
            
    print("Training complete.")

if __name__ == '__main__':
    train()
