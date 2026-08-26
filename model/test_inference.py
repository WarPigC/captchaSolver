import os
import random
import numpy as np
from PIL import Image
import onnxruntime as ort
from train_model import IDX_TO_CHAR

def ctc_decode(predictions):
    """Greedy CTC decode logic"""
    # predictions shape: (W, 1, num_classes)
    pred_indices = np.argmax(predictions, axis=2) # (W, 1)
    pred_indices = pred_indices.flatten() # (W,)
    
    char_list = []
    prev_idx = -1
    for idx in pred_indices:
        if idx != prev_idx and idx != 0: # 0 is CTC blank
            char_list.append(IDX_TO_CHAR[idx])
        prev_idx = idx
        
    return "".join(char_list)

def test_inference():
    model_path = "model_quantized.onnx"
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        return
        
    # Start Inference Session
    session = ort.InferenceSession(model_path)
    input_name = session.get_inputs()[0].name
    
    # Pick a random sample image from dataset
    image_dir = "dataset/images"
    sample_files = [f for f in os.listdir(image_dir) if f.endswith('.png')]
    if not sample_files:
        print("No sample images found.")
        return
        
    # Test on a few samples
    print(f"Testing inference on 5 random samples...")
    for _ in range(5):
        sample_file = random.choice(sample_files)
        true_label = sample_file.split('_')[0]
        
        # Preprocessing (matches JS implementation logic)
        img = Image.open(os.path.join(image_dir, sample_file)).convert('L')
        
        # Convert to Float32 array and normalize
        img_array = np.array(img, dtype=np.float32) / 255.0
        img_array = (img_array - 0.5) / 0.5
        
        # Add batch and channel dimensions -> (1, 1, H, W)
        input_tensor = np.expand_dims(np.expand_dims(img_array, axis=0), axis=0)
        
        # Run Inference
        outputs = session.run(None, {input_name: input_tensor})
        predictions = outputs[0]
        
        # Decode
        pred_text = ctc_decode(predictions)
        
        match = "PASS" if pred_text == true_label else "FAIL"
        print(f"[{match}] True: {true_label} -> Pred: {pred_text}")

if __name__ == "__main__":
    test_inference()
