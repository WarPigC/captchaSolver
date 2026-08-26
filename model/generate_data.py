import os
import random
import string
import urllib.request
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

# Configuration
NUM_IMAGES = 50000
OUTPUT_DIR = "dataset/images"
HEIGHT = 40
MIN_CHARS = 4
MAX_CHARS = 6
CHAR_SET = string.ascii_uppercase + string.ascii_lowercase + string.digits

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Download a standard font if we don't have one
FONT_NAME = "Roboto-Regular.ttf"
FONT_URL = "https://raw.githubusercontent.com/googlefonts/roboto/main/src/hinted/Roboto-Regular.ttf"

if not os.path.exists(FONT_NAME):
    print("Downloading font...")
    urllib.request.urlretrieve(FONT_URL, FONT_NAME)

try:
    font = ImageFont.truetype(FONT_NAME, 28)
except IOError:
    print("Warning: Could not load TTF font. Using default.")
    font = ImageFont.load_default()

def generate_captcha(text):
    char_images = []
    for c in text:
        # Create a small image for the character
        c_img = Image.new('L', (30, 40), color=255)
        d = ImageDraw.Draw(c_img)
        # For standard text, we can just use textbbox to center or place it
        bbox = d.textbbox((0, 0), c, font=font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        
        # Place roughly centered
        d.text(((30-w)//2, (40-h)//2 - bbox[1]), c, font=font, fill=random.randint(0, 50))
        
        # Apply random rotation (-15 to 15 degrees)
        angle = random.uniform(-15, 15)
        c_img = c_img.rotate(angle, resample=Image.BILINEAR, expand=1, fillcolor=255)
        
        # Crop the character tightly
        bbox = c_img.getbbox()
        if bbox:
            c_img = c_img.crop(bbox)
        
        char_images.append(c_img)
    
    # Calculate total width required
    total_width = sum(img.width for img in char_images) + (len(text) + 1) * 2
    # Add random padding
    padding_x = random.randint(10, 20)
    total_width += padding_x
    
    # Create final image with light gray background
    bg_color = random.randint(220, 250)
    img = Image.new('L', (total_width, HEIGHT), color=bg_color)
    
    # Paste characters with minor baseline shifts
    x_offset = random.randint(5, padding_x)
    for c_img in char_images:
        y_max = HEIGHT - c_img.height
        y_offset = random.randint(0, max(1, y_max))
        img.paste(c_img, (x_offset, y_offset))
        x_offset += c_img.width + random.randint(0, 3)
    
    # Add speckle noise
    img_array = np.array(img)
    noise_prob = 0.04
    noise_mask = np.random.rand(*img_array.shape) < noise_prob
    # Black/dark gray speckles
    img_array[noise_mask] = np.random.randint(0, 100, size=np.count_nonzero(noise_mask))
    
    return Image.fromarray(img_array)

if __name__ == "__main__":
    print(f"Generating {NUM_IMAGES} synthetic CAPTCHAs in {OUTPUT_DIR}...")
    for i in tqdm(range(NUM_IMAGES)):
        length = random.randint(MIN_CHARS, MAX_CHARS)
        text = ''.join(random.choices(CHAR_SET, k=length))
        img = generate_captcha(text)
        filename = f"{text}_{i}.png"
        img.save(os.path.join(OUTPUT_DIR, filename))
    print("Data generation complete.")
