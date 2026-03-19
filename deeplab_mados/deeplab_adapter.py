# ======================================================================================
# ===        deeplab_adapter.py (終極融合版：SUN 動態架構 + 高速 TTA 關閉 + 評估解耦)    ===
# ======================================================================================
import torch
import torch.nn as nn
import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from pathlib import Path
import yaml
from timm.utils import ModelEma

cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

class FocalLoss(nn.Module):
    def __init__(self, weight=None, ignore_index=255, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.ce = nn.CrossEntropyLoss(weight=weight, ignore_index=ignore_index, reduction='none')
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = self.ce(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma * ce_loss)
        valid_mask = (targets != self.ce.ignore_index)
        return focal_loss[valid_mask].mean() if valid_mask.sum() > 0 else focal_loss.sum()

class SegmentationDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transforms=None, architecture_cfg=None):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.architecture_cfg = architecture_cfg or {}
        
        self.in_channels = self.architecture_cfg.get('in_channels', 11)
        self.num_classes = self.architecture_cfg.get('num_classes', 3)
        self.pixel_mapping = self.architecture_cfg.get('pixel_mapping', None)
        
        self.image_files = sorted([
            f for f in self.image_dir.iterdir() 
            if f.suffix.lower() in ['.png', '.jpg', '.jpeg', '.tif', '.tiff', '.npy']
        ])
        self.transforms = transforms

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        
        # 尋找對應的 Mask
        if img_path.suffix.lower() in ['.tif', '.tiff']:
            mask_path = self.mask_dir / (img_path.stem + '.tif')
            if not mask_path.exists(): mask_path = self.mask_dir / (img_path.stem + '.tiff')
        else:
            mask_path = self.mask_dir / (img_path.stem + '.png')
            
        if not mask_path.exists():
            for ext in ['.png', '.tif']:
                if (self.mask_dir / (img_path.stem + ext)).exists():
                    mask_path = self.mask_dir / (img_path.stem + ext); break
        
        # 讀取 11 波段 Float32 影像
        if img_path.suffix.lower() == '.npy':
            image = np.load(str(img_path))
            if image.ndim == 3 and image.shape[0] < image.shape[2]: image = image.transpose(1, 2, 0)
            image = image.astype(np.float32)
        elif img_path.suffix.lower() in ['.tif', '.tiff']:
            try: import tifffile; image = tifffile.imread(str(img_path))
            except: image = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            if image is not None:
                if image.ndim == 3 and image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]:
                     image = image.transpose(1, 2, 0)
                if image.ndim == 2: image = np.expand_dims(image, axis=-1)
                image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            image = cv2.imread(str(img_path))
            if image is not None: image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 讀取 Mask
        if mask_path.suffix.lower() in ['.tif', '.tiff']:
            try: import tifffile; mask = tifffile.imread(str(mask_path))
            except: mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        else:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            
        if mask is None: mask = np.zeros(image.shape[:2], dtype=np.uint8)

        # ⭐ 核心魔法：優先使用 YAML mapping，若無則退回我們專屬的 3 類邏輯
        mask = mask.astype(np.int64)
        if self.pixel_mapping:
            new_mask = np.full_like(mask, 255) # 預設全部設為 ignore_index
            for orig_val, new_val in self.pixel_mapping.items():
                new_mask[mask == int(orig_val)] = int(new_val)
            mask = new_mask
        elif self.num_classes == 3:
            # 我們專屬的背景保留 3 類邏輯
            new_mask = np.zeros_like(mask)    # 預設 0 = Background
            new_mask[mask == 128] = 1         # 128 = Oil (Class 1)
            new_mask[mask == 255] = 2         # 255 = Others (Class 2)
            mask = new_mask
        
        if self.transforms:
            transformed = self.transforms(image=image, mask=mask)
            image, mask = transformed['image'], transformed['mask']
            
        if mask.ndim == 3: mask = mask.squeeze(-1)
        return image, mask.long()

class DeepLabPredictionResult:
    def __init__(self, original_image, pred_mask, target_class_index=1):
        self.target_class_index = target_class_index
        self.original_image = original_image
        self.pred_mask_np = pred_mask
        target_mask = (pred_mask == target_class_index)
        self.masks = torch.from_numpy(target_mask).unsqueeze(0) if target_mask.sum() > 0 else None
        self.boxes = self._get_boxes_from_mask()
        self.names = {0: 'oil'} 
        self.orig_shape = original_image.shape[:2] 

    def _get_boxes_from_mask(self):
        binary_mask = (self.pred_mask_np == self.target_class_index).astype(np.uint8)
        if binary_mask.sum() == 0: return None
        contours, _ = cv2.findContours(binary_mask * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        class BoxContainer:
            def __init__(self, xyxy, conf):
                self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
                self.conf = torch.tensor(conf, dtype=torch.float32)
                cls_tensor = torch.zeros(self.conf.shape[0], 1)
                self.data = torch.cat((self.xyxy, self.conf.unsqueeze(1), cls_tensor), dim=1)

        boxes_xyxy, scores = [], []
        for contour in contours:
            if cv2.contourArea(contour) < 1: continue
            x, y, w, h = cv2.boundingRect(contour)
            boxes_xyxy.append([x, y, x + w, y + h])
            scores.append(0.95)
        return BoxContainer(boxes_xyxy, scores) if boxes_xyxy else None

    def plot(self):
        img_to_plot = self.original_image
        # 修正：抽出 Red (3), Green (2), Blue (1) 給肉眼看
        if img_to_plot.ndim == 3 and img_to_plot.shape[2] > 3:
            img_to_plot = img_to_plot[:, :, [3, 2, 1]]
            
        if img_to_plot.dtype != np.uint8:
            img_to_plot = img_to_plot.astype(np.float32)
            img_to_plot = (img_to_plot - img_to_plot.min()) / (img_to_plot.max() - img_to_plot.min() + 1e-8) * 255.0
            img_to_plot = img_to_plot.astype(np.uint8)
        if img_to_plot.ndim == 2 or img_to_plot.shape[2] == 1:
             img_to_plot = cv2.cvtColor(img_to_plot, cv2.COLOR_GRAY2BGR)

        img_with_overlay = img_to_plot.copy()
        color = (0, 255, 255) # 黃色
        if self.masks is not None:
            overlay = np.zeros_like(img_with_overlay)
            overlay[self.pred_mask_np == self.target_class_index] = color
            img_with_overlay = cv2.addWeighted(img_with_overlay, 1.0, overlay, 0.5, 0)
            
        if self.boxes:
            for box, conf in zip(self.boxes.xyxy, self.boxes.conf):
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(img_with_overlay, (x1, y1), (x2, y2), color, 2)
                cv2.putText(img_with_overlay, f"oil {conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return img_with_overlay

class DeepLabAdapter(nn.Module):
    def __init__(self, model_path=None, architecture_cfg=None):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.architecture_cfg = architecture_cfg or {}
        
        self.in_channels = self.architecture_cfg.get('in_channels', 11)
        self.num_classes = self.architecture_cfg.get('num_classes', 3)
        self.target_class_index = self.architecture_cfg.get('target_class_index', 1)
        
        if self.target_class_index >= self.num_classes:
            self.target_class_index = 0

        # 動態抓取名稱，若無則預設 3 類
        self.class_names = self.architecture_cfg.get('names', {0: 'Background', 1: 'Oil', 2: 'Others'})
        
        # ★ 修復：啟用預設權重，避免 KeyError 並加速收斂 ★
        torchvision_model_name = self.architecture_cfg.get('torchvision_model', 'deeplabv3_resnet50')
        weights_name = self.architecture_cfg.get('torchvision_weights', 'DEFAULT')
        weights = "DEFAULT" if weights_name in [None, 'None', 'null', ''] else weights_name

        if torchvision_model_name == 'deeplabv3_resnet101':
            from torchvision.models.segmentation import deeplabv3_resnet101
            self.model = deeplabv3_resnet101(weights=weights)
        else:
            from torchvision.models.segmentation import deeplabv3_resnet50
            self.model = deeplabv3_resnet50(weights=weights)

        if self.in_channels != 3:
            old_conv = self.model.backbone.conv1
            self.model.backbone.conv1 = nn.Conv2d(self.in_channels, old_conv.out_channels, kernel_size=old_conv.kernel_size, stride=old_conv.stride, padding=old_conv.padding, bias=old_conv.bias is not None)

        self.model.classifier[4] = nn.Conv2d(self.model.classifier[4].in_channels, self.num_classes, kernel_size=1)
        if hasattr(self.model, 'aux_classifier') and self.model.aux_classifier:
            self.model.aux_classifier[4] = nn.Conv2d(self.model.aux_classifier[4].in_channels, self.num_classes, kernel_size=1)

        self.model.to(self.device)
        if model_path and Path(model_path).exists():
            state_dict = torch.load(model_path, map_location=self.device)
            model_dict = self.model.state_dict()
            pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
            model_dict.update(pretrained_dict)
            self.model.load_state_dict(model_dict)

    def _auto_calculate_stats(self, image_dir):
        """如果 YAML 沒提供，則自動計算 Mean/Std"""
        print(f"\n⏳ [自動計算] YAML 未提供 Mean/Std，正在掃描影像 (最多抽樣 500 張)...")
        image_files = [f for f in Path(image_dir).glob('*.*') if f.suffix.lower() in ['.png', '.jpg', '.tif', '.tiff', '.npy']]
        if not image_files: return (0.5,) * self.in_channels, (0.5,) * self.in_channels
        
        import random
        samples = random.sample(image_files, min(len(image_files), 500))
        sum_pixels, sum_sq_pixels, total_pixels = np.zeros(self.in_channels), np.zeros(self.in_channels), 0
        
        for f in tqdm(samples, desc="計算中"):
            if f.suffix.lower() == '.npy': img = np.load(str(f))
            elif f.suffix.lower() in ['.tif', '.tiff']:
                try: import tifffile; img = tifffile.imread(str(f))
                except: img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            else: img = cv2.imread(str(f)); img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else None
            
            if img is None: continue
            if img.ndim == 3 and img.shape[0] < img.shape[2]: img = img.transpose(1, 2, 0)
            if img.ndim == 2: img = np.expand_dims(img, axis=-1)
            
            img = img.astype(np.float32) / (img.max() + 1e-8)
            img = img.reshape(-1, self.in_channels)
            sum_pixels += img.sum(axis=0)
            sum_sq_pixels += (img ** 2).sum(axis=0)
            total_pixels += img.shape[0]
            
        mean = (sum_pixels / total_pixels).tolist()
        std = (np.sqrt(sum_sq_pixels / total_pixels - np.array(mean) ** 2)).tolist()
        print(f"✅ 計算完成！建議將數值貼回 YAML: \n  mean: {mean}\n  std: {std}\n")
        return mean, std

    def train(self, data, epochs, imgsz, batch, project, name, **kwargs):
        with open(data, 'r') as f: data_config = yaml.safe_load(f)
        dataset_path = Path(data_config.get('path', ''))
        if not dataset_path.is_absolute(): dataset_path = Path.cwd() / dataset_path.lstrip('./')
        
        train_img_dir = dataset_path / data_config.get('train', 'images/train')
        train_mask_dir = train_img_dir.parent.parent / 'labels' / train_img_dir.name
        val_img_dir = dataset_path / data_config.get('val', 'images/val')
        val_mask_dir = val_img_dir.parent.parent / 'labels' / val_img_dir.name

        # ★ DV5 油汙資料集預設常態化數值
        default_mean = [0.0915, 0.0694, 0.0556, 0.0530, 0.0652, 0.0654, 0.0671, 0.0486, 0.0667, 0.0490, 0.0419]
        default_std  = [0.1017, 0.0333, 0.0323, 0.0341, 0.0767, 0.0767, 0.0775, 0.0324, 0.0772, 0.0487, 0.0451]

        mean = self.architecture_cfg.get('mean')
        std = self.architecture_cfg.get('std')
        if not mean or not std:
            if self.in_channels == 11:
                mean, std = default_mean, default_std
            else:
                mean, std = self._auto_calculate_stats(train_img_dir)

        # 高效資料增強
        transforms_train = A.Compose([
            A.RandomResizedCrop(size=(int(imgsz), int(imgsz)), scale=(0.7, 1.0), p=0.8),
            A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.8),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=45, p=0.5, border_mode=cv2.BORDER_REFLECT_101),
            A.CoarseDropout(max_holes=8, max_height=int(imgsz*0.15), max_width=int(imgsz*0.15), min_holes=3, fill_value=0, p=0.6),
            A.Normalize(mean=mean, std=std, max_pixel_value=1.0),
            ToTensorV2(),
        ])
        transforms_val = A.Compose([
            A.Resize(int(imgsz), int(imgsz)),
            A.Normalize(mean=mean, std=std, max_pixel_value=1.0),
            ToTensorV2(),
        ])

        train_dataset = SegmentationDataset(train_img_dir, train_mask_dir, transforms_train, self.architecture_cfg)
        val_dataset = SegmentationDataset(val_img_dir, val_mask_dir, transforms_val, self.architecture_cfg)
        
        workers = int(kwargs.get('workers', 4))
        train_loader = DataLoader(train_dataset, batch_size=int(batch), shuffle=True, num_workers=workers, pin_memory=True, persistent_workers=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=int(batch), shuffle=False, num_workers=workers, pin_memory=True, persistent_workers=True, drop_last=True)

        raw_cw = kwargs.get('class_weights', None)
        ignore_idx = 255
        if raw_cw is not None:
            cw_tensor = torch.tensor([float(w) for w in raw_cw], dtype=torch.float32).to(self.device)
            ce_loss_fn = FocalLoss(weight=cw_tensor, ignore_index=ignore_idx, gamma=2.0)
            print(f"  [Loss] 使用 FocalLoss, class_weights: {list(raw_cw)}")
        else:
            ce_loss_fn = FocalLoss(ignore_index=ignore_idx, gamma=2.0)
            print(f"  [Loss] 使用無權重 FocalLoss")

        lr0 = float(kwargs.get('lr0', 1e-4))
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr0, weight_decay=float(kwargs.get('weight_decay', 1e-4)))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(epochs), eta_min=lr0*0.01)
        model_ema = ModelEma(self.model, decay=0.999, device=self.device)

        best_val_miou = -1.0; patience_counter = 0; patience = int(kwargs.get('patience', 100))
        results_path = Path(project) / name
        weights_path = results_path / "weights"; weights_path.mkdir(parents=True, exist_ok=True)
        best_model_path = weights_path / "best.pt"
        log_file = results_path / 'results.csv'
        with open(log_file, 'w') as f: f.write('epoch,train_loss,val_loss,train_miou,val_miou,val_oil_iou\n')

        for epoch in range(int(epochs)):
            self.model.train()
            total_train_loss = 0
            train_int, train_uni = torch.zeros(self.num_classes, device=self.device), torch.zeros(self.num_classes, device=self.device)

            for i, (images, masks) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")):
                images, masks = images.to(self.device), masks.to(self.device)
                outputs = self.model(images)
                loss = ce_loss_fn(outputs['out'], masks)
                loss.backward()
                
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                # Warmup
                if epoch < int(kwargs.get('warmup_epochs', 5)):
                    warmup_factor = min(1.0, (epoch * len(train_loader) + i + 1) / (int(kwargs.get('warmup_epochs', 5)) * len(train_loader)))
                    for param_group in optimizer.param_groups: param_group['lr'] = lr0 * warmup_factor
                
                optimizer.step(); optimizer.zero_grad(set_to_none=True)
                model_ema.update(self.model)
                total_train_loss += loss.item()

                with torch.no_grad():
                    preds = torch.argmax(outputs['out'], dim=1)
                    v_m = (masks != 255)
                    for c in range(self.num_classes):
                        train_int[c] += ((preds[v_m] == c) & (masks[v_m] == c)).sum()
                        train_uni[c] += ((preds[v_m] == c) | (masks[v_m] == c)).sum()

            scheduler.step()
            train_miou = (train_int / (train_uni + 1e-6)).mean().item()

            # --- Validation 階段 (已關閉 TTA，極致加速) ---
            model_ema.ema.eval()
            total_val_loss = 0
            val_int, val_uni = torch.zeros(self.num_classes, device=self.device), torch.zeros(self.num_classes, device=self.device)
            
            with torch.no_grad():
                for images, masks in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val (EMA)]"):
                    images, masks = images.to(self.device), masks.to(self.device)
                    outputs = model_ema.ema(images)
                    total_val_loss += ce_loss_fn(outputs['out'], masks).item()
                    
                    preds = torch.argmax(outputs['out'], dim=1)
                    v_m = (masks != 255)
                    for c in range(self.num_classes):
                        val_int[c] += ((preds[v_m] == c) & (masks[v_m] == c)).sum()
                        val_uni[c] += ((preds[v_m] == c) | (masks[v_m] == c)).sum()

            val_ious = val_int / (val_uni + 1e-6)
            val_miou, val_oil_iou = val_ious.mean().item(), val_ious[self.target_class_index].item()

            print(f"Epoch {epoch+1}: T-Loss {total_train_loss/len(train_loader):.4f}, V-Loss {total_val_loss/len(val_loader):.4f}")
            
            # 安全取得類別名稱
            target_name = self.class_names.get(self.target_class_index, f"Class {self.target_class_index}")
            print(f"  V-mIoU: {val_miou:.4f} | Target({target_name}): {val_oil_iou:.4f}")
            
            with open(log_file, 'a') as f: f.write(f"{epoch+1},{total_train_loss/len(train_loader):.6f},{total_val_loss/len(val_loader):.6f},{train_miou:.6f},{val_miou:.6f},{val_oil_iou:.6f}\n")

            if val_miou > best_val_miou:
                best_val_miou = val_miou; patience_counter = 0
                torch.save(model_ema.ema.state_dict(), best_model_path)
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\n[EarlyStopping] 連續 {patience} 個 Epoch 未改善。")
                    break
        return {'best_model_path': str(best_model_path)}

    def predict(self, source, imgsz, conf=0.25, verbose=False, **kwargs):
        # ... (維持與舊版相同的推論邏輯) ...
        if isinstance(source, (str, Path)):
            path_obj = Path(source)
            if path_obj.suffix.lower() == '.npy':
                original_image = np.load(str(path_obj))
                if original_image.ndim == 3 and original_image.shape[0] < original_image.shape[2]: original_image = original_image.transpose(1, 2, 0)
                original_image = original_image.astype(np.float32)
            elif path_obj.suffix.lower() in ['.tif', '.tiff']:
                try: import tifffile; original_image = tifffile.imread(str(path_obj))
                except: original_image = cv2.imread(str(path_obj), cv2.IMREAD_UNCHANGED)
                if original_image is not None:
                    if original_image.ndim == 3 and original_image.shape[0] < original_image.shape[1] and original_image.shape[0] < original_image.shape[2]:
                        original_image = original_image.transpose(1, 2, 0)
                    if original_image.ndim == 2: original_image = np.expand_dims(original_image, axis=-1)
            else:
                original_image = cv2.imread(str(source))
                if original_image is not None: original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
        elif isinstance(source, np.ndarray): original_image = source
        else: return [None]
            
        if original_image is None: return [None]
        original_h, original_w = original_image.shape[:2]
        
        mean = self.architecture_cfg.get('mean', (0.5,) * self.in_channels)
        std = self.architecture_cfg.get('std', (0.5,) * self.in_channels)
        if self.in_channels == 11 and 'mean' not in self.architecture_cfg:
            mean = [0.0915, 0.0694, 0.0556, 0.0530, 0.0652, 0.0654, 0.0671, 0.0486, 0.0667, 0.0490, 0.0419]
            std  = [0.1017, 0.0333, 0.0323, 0.0341, 0.0767, 0.0767, 0.0775, 0.0324, 0.0772, 0.0487, 0.0451]

        transforms = A.Compose([A.Resize(int(imgsz), int(imgsz)), A.Normalize(mean=mean, std=std, max_pixel_value=1.0), ToTensorV2()])
        image_tensor = transforms(image=original_image)['image'].unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            self.model.eval()
            output = self.model(image_tensor)
            pred_mask = torch.argmax(output['out'], dim=1).cpu().numpy().squeeze()
        
        pred_mask_resized = cv2.resize(pred_mask.astype(np.uint8), (original_w, original_h), interpolation=cv2.INTER_NEAREST)
        if pred_mask_resized.ndim == 3: pred_mask_resized = pred_mask_resized.squeeze()
        return [DeepLabPredictionResult(original_image, pred_mask_resized, target_class_index=self.target_class_index)]
    
    def val(self, data, split='test', imgsz=240, **kwargs):
        """ ★ 高速測試與解耦評估版 ★ """
        print(f"--- Running DeepLabV3+ Evaluation on {split} Set ---")
        
        with open(data, 'r') as f: data_config = yaml.safe_load(f)
        dataset_path = Path(data_config.get('path', ''))
        if not dataset_path.is_absolute(): dataset_path = Path.cwd() / dataset_path.lstrip('./')
        
        target_img_dir = dataset_path / data_config.get(split, f'images/{split}')
        target_mask_dir = target_img_dir.parent.parent / 'labels' / target_img_dir.name
        
        mean = self.architecture_cfg.get('mean', (0.5,) * self.in_channels)
        std = self.architecture_cfg.get('std', (0.5,) * self.in_channels)
        if self.in_channels == 11 and 'mean' not in self.architecture_cfg:
            mean = [0.0915, 0.0694, 0.0556, 0.0530, 0.0652, 0.0654, 0.0671, 0.0486, 0.0667, 0.0490, 0.0419]
            std  = [0.1017, 0.0333, 0.0323, 0.0341, 0.0767, 0.0767, 0.0775, 0.0324, 0.0772, 0.0487, 0.0451]

        transforms = A.Compose([
            A.Resize(int(imgsz), int(imgsz)),
            A.Normalize(mean=mean, std=std, max_pixel_value=1.0),
            ToTensorV2(),
        ])

        test_dataset = SegmentationDataset(target_img_dir, target_mask_dir, transforms, self.architecture_cfg)
        test_loader = DataLoader(test_dataset, batch_size=int(kwargs.get('batch', 16)), shuffle=False, num_workers=4, pin_memory=True)

        self.model.eval()
        num_c = self.num_classes
        conf_matrix = np.zeros((num_c, num_c), dtype=np.int64)

        with torch.no_grad():
            for images, masks in tqdm(test_loader, desc=f"Testing ({split})"):
                images, masks = images.to(self.device), masks.to(self.device)
                
                # ★ 關閉 TTA 以達到極致加速 ★
                outputs = self.model(images)['out']
                preds = torch.argmax(outputs, dim=1)
                
                # 安全過濾：如果有被標記為 255 的像素不計入
                valid_mask = (masks != 255)
                preds_valid = preds[valid_mask].cpu().numpy()
                masks_valid = masks[valid_mask].cpu().numpy()
                
                if len(masks_valid) > 0:
                    counts = np.bincount(num_c * masks_valid + preds_valid, minlength=num_c**2)
                    conf_matrix += counts.reshape(num_c, num_c)
        
        # 取得類別名稱列表
        if isinstance(self.class_names, dict):
            name_list = [self.class_names.get(i, f"Class {i}") for i in range(self.num_classes)]
        else:
            name_list = self.class_names

        # ★ 單純回傳混淆矩陣，將算分職責完美交棒給 evaluation_module.py ★
        return {
            "conf_matrix": conf_matrix,
            "target_class_index": self.target_class_index,
            "class_names": name_list,
            "num_classes": self.num_classes
        }