import torch
import torch.onnx
from train_model import CRNN, NUM_CLASSES, HEIGHT
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType

def export_and_quantize():
    model_path = "best_model.pt"
    onnx_path = "model.onnx"
    quant_path = "model_quantized.onnx"
    
    device = torch.device('cpu')
    model = CRNN(NUM_CLASSES)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # Dummy input (batch_size=1, channels=1, height=40, width=160)
    # The width will be dynamic
    dummy_input = torch.randn(1, 1, HEIGHT, 160)
    
    # Dynamic axes for batch size and sequence length (width)
    dynamic_axes = {
        'input': {0: 'batch_size', 3: 'width'},
        'output': {0: 'width_out', 1: 'batch_size'}
    }
    
    print(f"Exporting PyTorch model to {onnx_path}...")
    torch.onnx.export(
        model, 
        dummy_input, 
        onnx_path, 
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes=dynamic_axes,
        dynamo=False
    )
    print("ONNX export complete.")
    
    print(f"Applying INT8 Dynamic Quantization to {quant_path}...")
    # Apply dynamic quantization to shrink model size < 5MB
    quantize_dynamic(
        model_input=onnx_path,
        model_output=quant_path,
        weight_type=QuantType.QUInt8
    )
    print("Quantization complete.")

if __name__ == "__main__":
    export_and_quantize()
