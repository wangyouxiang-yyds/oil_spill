import torch
import numpy as np
import rasterio
from pathlib import Path

class DeepLabMadosPredictor:
    """
    DeepLabV3+ MADOS 預測器包裝器
    支援 2 類模式：0=oil, 1=others
    """
    def __init__(self, model, device, num_classes=2):
        self.model = model
        self.device = device
        self.num_classes = num_classes
        self.model.eval()
    
    def predict(self, source, verbose=False, imgsz=640):
        """
        模仿 YOLO 介面的預測方法
        返回 Results 物件列表
        """
        import cv2
        import rasterio
        from torchvision import transforms
        
        # 載入圖像
        if isinstance(source, str):
            # 使用 rasterio 讀取 TIFF 圖像以避免 32 位問題
            try:
                with rasterio.open(source) as src:
                    image_data = src.read()  # Shape: (bands, height, width)
                    
                    # 轉換為 (height, width, bands)
                    if image_data.ndim == 3:
                        image = np.transpose(image_data, (1, 2, 0))
                    else:
                        image = image_data
                    
                    # 處理數據類型
                    if image.dtype == np.float32 or image.dtype == np.float64:
                        # 假設數據已標準化，轉換到 0-255
                        image = np.clip(image * 255, 0, 255).astype(np.uint8)
                    elif image.dtype == np.uint16:
                        # 16位轉8位
                        image = (image / 256).astype(np.uint8)
                    
                    # 確保是 11 通道格式用於模型輸入 (Sentinel-2)
                    if image.ndim == 3:
                        # 如果圖像有11個波段，保持原樣
                        if image.shape[2] == 11:
                            pass  # 已經是正確格式
                        elif image.shape[2] > 11:
                            # 如果超過11個波段，取前11個
                            image = image[:, :, :11]
                        elif image.shape[2] < 11:
                            # 如果少於11個波段，補齊到11（重複最後一個波段）
                            padding_channels = 11 - image.shape[2]
                            last_channel = image[:, :, -1:] 
                            padding = np.repeat(last_channel, padding_channels, axis=2)
                            image = np.concatenate([image, padding], axis=2)
                    elif image.ndim == 2:
                        # 灰度圖像重複為11個通道
                        image = np.stack([image] * 11, axis=2)
                    
                    # 最終確保是 11 通道
                    if image.shape[2] != 11:
                        raise ValueError(f"無法將圖像轉換為11通道，當前：{image.shape[2]}")
                    
            except Exception as e:
                print(f"Rasterio 讀取失敗: {e}, 嘗試 OpenCV")
                image = cv2.imread(source)
                if image is None:
                    return []
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image = source
            
        original_h, original_w = image.shape[:2]
        
        # 前處理 - 針對 11 通道 Sentinel-2
        transform = transforms.Compose([
            transforms.ToPILImage() if image.shape[2] <= 4 else transforms.Lambda(lambda x: x),  # PIL只支援<=4通道
            transforms.Resize((imgsz, imgsz)) if image.shape[2] <= 4 else transforms.Lambda(lambda x: x),
            transforms.ToTensor() if image.shape[2] <= 4 else transforms.Lambda(lambda x: x),
        ])
        
        if image.shape[2] > 4:
            # 直接處理11通道圖像，不經過PIL
            # 調整尺寸
            if original_h != imgsz or original_w != imgsz:
                import cv2
                image = cv2.resize(image.astype(np.float32), (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
            
            # 轉為 tensor 並正規化
            image = image.astype(np.float32) / 255.0  # 歸一化到 [0,1]
            input_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)  # (H,W,C) -> (1,C,H,W)
            
            # 11通道的正規化 - 使用每個通道的標準值或簡單正規化
            # 這裡使用簡單正規化，也可以根據 Sentinel-2 標準值調整
            mean_11ch = torch.tensor([0.5] * 11).view(1, -1, 1, 1)
            std_11ch = torch.tensor([0.2] * 11).view(1, -1, 1, 1)
            input_tensor = (input_tensor - mean_11ch) / std_11ch
        else:
            # 4通道以下使用正常處理流程
            input_tensor = transform(image).unsqueeze(0)
            # 使用標準 ImageNet 正規化
            normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406, 0.5], std=[0.229, 0.224, 0.225, 0.2])
            input_tensor = normalize(input_tensor)
        
        input_tensor = input_tensor.to(self.device)
        
        # 推理
        with torch.no_grad():
            outputs = self.model(input_tensor)
            
            if isinstance(outputs, dict):
                logits = outputs['out']
            else:
                logits = outputs
                
            # Softmax + Argmax
            probs = torch.softmax(logits, dim=1)
            pred_mask = torch.argmax(probs, dim=1).squeeze(0).cpu().numpy()
            
        # 恢復原始尺寸
        pred_mask_resized = cv2.resize(
            pred_mask.astype(np.float32), 
            (original_w, original_h), 
            interpolation=cv2.INTER_NEAREST
        ).astype(np.uint8)
        
        # 建立結果物件
        result = DeepLabResult(
            pred_mask=pred_mask_resized,
            orig_shape=(original_h, original_w),
            device=self.device
        )
        
        return [result]

class DeepLabResult:
    """
    模仿 YOLO Results 的結果類別
    """
    def __init__(self, pred_mask, orig_shape, device):
        self.pred_mask_np = pred_mask  # (H, W) numpy array
        self.orig_shape = orig_shape   # (height, width)
        self.device = device
    
    def __bool__(self):
        return True

def create_model(model_path, num_classes=2, device='cuda:0'):
    """
    創建並載入 DeepLabV3+ MADOS 模型
    """
    try:
        # 載入 checkpoint
        checkpoint = torch.load(model_path, map_location='cpu')
        
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
        
        # 創建 DeepLabV3+ 模型
        from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights
        import torchvision.models.segmentation as segmentation_models
        
        # 建立模型
        model = segmentation_models.deeplabv3_resnet50(
            weights=None,
            num_classes=num_classes
        )
        
        # 修改輸入層以支援 11 通道 (如果需要)
        if 'backbone.conv1.weight' in state_dict:
            conv1_weight = state_dict['backbone.conv1.weight']
            if conv1_weight.shape[1] == 11:  # 11 通道輸入
                # 修改模型的第一層
                model.backbone.conv1 = torch.nn.Conv2d(
                    11, 64, kernel_size=7, stride=2, padding=3, bias=False
                )
        
        # 載入權重
        model.load_state_dict(state_dict, strict=False)
        model.to(device)
        
        print(f"[INFO] DeepLabV3+ model loaded successfully")
        print(f"[INFO] Model device: {next(model.parameters()).device}")
        print(f"[INFO] Number of classes: {num_classes}")
        
        # 包裝成預測器
        predictor = DeepLabMadosPredictor(model, device, num_classes)
        return predictor
        
    except Exception as e:
        print(f"[ERROR] Failed to load model: {str(e)}")
        import traceback
        traceback.print_exc()
        return None