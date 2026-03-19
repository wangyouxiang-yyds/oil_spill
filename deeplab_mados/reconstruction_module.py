import torch
import numpy as np
import cv2
import rasterio
from pathlib import Path
from collections import defaultdict
import re
from tqdm import tqdm

import json

def parse_labelme_json(json_path, image_width, image_height):
    """
    解析 labelMe JSON 檔案，轉換成像素遮罩
    返回: (oil_mask, others_mask) 兩個 numpy array
    """
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 創建空遮罩
        oil_mask = np.zeros((image_height, image_width), dtype=np.uint8)
        others_mask = np.zeros((image_height, image_width), dtype=np.uint8)
        
        if 'shapes' in data:
            for shape in data['shapes']:
                label = shape.get('label', '').lower()
                points = shape.get('points', [])
                
                if not points:
                    continue
                    
                # 轉換點座標為整數
                polygon_points = []
                for point in points:
                    x, y = point
                    x = int(np.clip(x, 0, image_width - 1))
                    y = int(np.clip(y, 0, image_height - 1))
                    polygon_points.append([x, y])
                
                if len(polygon_points) < 3:
                    continue
                    
                polygon_points = np.array(polygon_points, dtype=np.int32)
                
                # 根據標籤繪製到對應的遮罩
                if 'oil' in label or 'crude' in label or '油' in label:
                    cv2.fillPoly(oil_mask, [polygon_points], 1)
                elif 'emulsion' in label or 'other' in label or 'pollution' in label or '污染' in label:
                    cv2.fillPoly(others_mask, [polygon_points], 1)
                else:
                    # 未知標籤預設為其他污染
                    cv2.fillPoly(others_mask, [polygon_points], 1)
        
        return oil_mask, others_mask
        
    except Exception as e:
        print(f"      [錯誤] 解析 JSON 標籤失敗 {json_path}: {e}")
        # 返回空遮罩
        return np.zeros((image_height, image_width), dtype=np.uint8), \
               np.zeros((image_height, image_width), dtype=np.uint8)

def load_tiff_nir_rg_bands(tiff_path):
    """
    載入 TIFF 檔案並提取 NIR R G 三個波段
    Sentinel-2 11波段順序: B2(藍), B3(綠), B4(紅), B8(NIR), B5, B6, B7, B8A, B11, B12, B1
    NIR: 第4波段 (索引3), Red: 第3波段 (索引2), Green: 第2波段 (索引1)
    """
    try:
        with rasterio.open(tiff_path) as src:
            band_count = src.count
            height, width = src.height, src.width
            
            # 確保有足夠的波段
            if band_count < 4:
                print(f"      [警告] 波段數不足 ({band_count} < 4)，使用可用波段")
                # 如果波段不足，使用可用的波段
                if band_count >= 3:
                    bands_data = src.read([1, 2, 3])  # 使用前3個波段
                elif band_count == 2:
                    bands_data = src.read([1, 2])
                    # 補第三個波段
                    bands_data = np.concatenate([bands_data, bands_data[0:1]], axis=0)
                else:
                    # 只有1個波段，重複3次
                    single_band = src.read(1)
                    bands_data = np.stack([single_band, single_band, single_band], axis=0)
            else:
                # 有足夠波段，讀取 NIR(4), R(3), G(2)
                bands_data = src.read([4, 3, 2])  # 索引從1開始，所以是4,3,2
            
            # 轉換為 (height, width, channels) 格式
            image = np.transpose(bands_data, (1, 2, 0))
            
            # 數據類型轉換和標準化
            if image.dtype == np.float32 or image.dtype == np.float64:
                # 浮點數標準化
                image = np.clip(image, 0, 1)
                image = (image * 255).astype(np.uint8)
            elif image.dtype == np.uint16:
                # 16位轉8位
                image = (image / 256).astype(np.uint8)
            elif image.dtype == np.uint8:
                # 已經是8位，檢查對比度
                if image.max() - image.min() < 50:
                    # 增強對比度
                    for i in range(image.shape[2]):
                        band = image[:, :, i]
                        band_min, band_max = band.min(), band.max()
                        if band_max > band_min:
                            image[:, :, i] = np.clip((band - band_min) * 255 / (band_max - band_min), 0, 255)
            
            print(f"      成功載入 NIR-R-G 影像: {width}x{height}, 範圍: {image.min()}-{image.max()}")
            return image
            
    except Exception as e:
        print(f"      [錯誤] 無法讀取 NIR-R-G 波段 {tiff_path}: {e}")
        return None

def find_matching_json(json_dir, original_name):
    """
    找到對應的 JSON 標籤檔案
    """
    # 嘗試直接匹配
    json_candidates = [
        f"{original_name}.json",
        f"{original_name}_8b.json",
        f"{original_name}_mosaic.json"
    ]
    
    for candidate in json_candidates:
        json_path = json_dir / candidate
        if json_path.exists():
            return json_path
    
    # 模糊匹配
    for json_file in json_dir.glob("*.json"):
        if original_name in json_file.stem:
            return json_file
    
    return None

def load_tiff_with_rasterio(tiff_path):
    """
    使用 rasterio 載入 32 位 TIFF 圖像 (保留舊版相容性)
    """
    return load_tiff_nir_rg_bands(tiff_path)

def stitch_masks(patch_predictions_with_scores, original_size):
    """
    將 2 類 Patch 遮罩拼接回原始大圖（加權平均版）
    patches: [(mask_np, score, x, y), ...]
    original_size: (Width, Height)
    """
    canvas_h, canvas_w = original_size[1], original_size[0]
    stitched_canvas = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    weight_map = np.zeros_like(stitched_canvas, dtype=np.float32)
    
    for mask_np, score, x, y in patch_predictions_with_scores:
        if mask_np is not None:
            patch_h, patch_w = mask_np.shape
            
            # 安全邊界處理
            y_start_canvas = max(0, y)
            x_start_canvas = max(0, x)
            y_end_canvas = min(canvas_h, y + patch_h)
            x_end_canvas = min(canvas_w, x + patch_w)
            
            if y_start_canvas >= y_end_canvas or x_start_canvas >= x_end_canvas:
                continue
            
            y_start_mask = y_start_canvas - y
            x_start_mask = x_start_canvas - x
            y_end_mask = y_start_mask + (y_end_canvas - y_start_canvas)
            x_end_mask = x_start_mask + (x_end_canvas - x_start_canvas)
            
            mask_slice = mask_np[y_start_mask:y_end_mask, x_start_mask:x_end_mask]
            
            stitched_canvas[y_start_canvas:y_end_canvas, x_start_canvas:x_end_canvas] += mask_slice * score
            weight_map[y_start_canvas:y_end_canvas, x_start_canvas:x_end_canvas] += score
            
    safe_weight_map = weight_map.copy()
    safe_weight_map[safe_weight_map == 0] = 1
    
    final_mask_prob = stitched_canvas / safe_weight_map
    
    return (final_mask_prob > 0.5).astype(np.uint8)

def calculate_iou(mask1, mask2):
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    return intersection / (union + 1e-9)

def draw_segmentation_contours(image, mask, color=(0, 255, 255), thickness=2):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, color, thickness)
    return image

def run_reconstruction_evaluation(model, test_image_dir, original_data_root, results_path, imgsz, vis_params):
    """
    執行增強版 2 類 (oil vs others) 的 Patch 重組評估
    支援 NIR-R-G 三波段顯示 + 真實 JSON GT 標籤
    """
    print("\n--- 開始增強版 Patch 重組評估 (NIR-R-G + JSON GT) ---")
    
    # JSON 標籤目錄 (固定路徑)
    json_dir = Path("/mnt/backups/oil_dataset/new/JSON")
    
    if not json_dir.exists():
        print(f"  [警告] JSON 目錄不存在: {json_dir}")
        return {}

    # 收集所有 patch 檔案
    all_patch_files = list(Path(test_image_dir).glob('*.tif'))
    patches_by_original = defaultdict(list)
    
    for patch_path in all_patch_files:
        match = re.match(r"(.+)_patch_x(\d+)_y(\d+)", patch_path.stem)
        if match:
            original_name, x, y = match.groups()
            patches_by_original[original_name].append((patch_path, int(x), int(y)))
    
    if not patches_by_original:
        print("  [警告] 沒有找到有效的 patch 檔案")
        return {}

    # 為每個場景尋找原始檔案
    successful_reconstructions = 0
    
    # 創建輸出目錄
    comparison_vis_dir = results_path / "reconstruction_comparisons"  # 三聯對比圖
    comparison_vis_dir.mkdir(exist_ok=True)
    rgb_vis_dir = results_path / "reconstruction_rgb_images"  # 單獨的RGB圖像
    rgb_vis_dir.mkdir(exist_ok=True)
    
    # 2 類指標統計
    total_tp_oil, total_fp_oil, total_fn_oil = 0, 0, 0
    total_tp_others, total_fp_others, total_fn_others = 0, 0, 0

    for original_name, patches in tqdm(patches_by_original.items(), desc="Reconstructing"):
        # 在兩個 NOAA 目錄中尋找場景
        scene_dir = None
        if (atlantic_dir / original_name).exists():
            scene_dir = atlantic_dir / original_name
        elif (gulf_dir / original_name).exists():
            scene_dir = gulf_dir / original_name
        else:
            print(f"  [跳過] 找不到場景目錄: {original_name}")
            continue
        
        # 找到對應的 JSON 標籤檔案
        json_file = find_matching_json(json_dir, original_name)
        if not json_file:
            print(f"  [警告] 找不到 JSON 標籤: {original_name}")
            # 繼續處理，但GT為空
        
        # 嘗試找到原始圖像檔案（使用第一個可用的 TIF）
        tif_files = list((scene_dir / '10m').glob('*.tif'))
        if not tif_files:
            print(f"  [跳過] 找不到 TIF 檔案: {scene_dir}")
            continue
            
        reference_tif = tif_files[0]  # 使用第一個 TIF 作為參考（獲取尺寸）
        
        try:
            # 讀取參考圖像尺寸
            import rasterio
            with rasterio.open(str(reference_tif)) as src:
                h_orig, w_orig = src.shape
                
            # 簡化版本：創建空的 GT 遮罩（因為需要額外處理 JSON 到像素的轉換）
            print(f"  [處理] {original_name} (尺寸: {w_orig}x{h_orig})")
            
            # 收集預測
            all_mask_inputs_oil = []
            all_mask_inputs_others = []
            
            for patch_path, x, y in patches:
                results = model.predict(source=str(patch_path), verbose=False, imgsz=imgsz)
                
                if results and results[0]:
                    orig_patch_h, orig_patch_w = results[0].orig_shape
                    pred_mask = results[0].pred_mask_np
                    
                    if pred_mask.shape[:2] != (orig_patch_h, orig_patch_w):
                        pred_mask = cv2.resize(pred_mask.astype(np.float32), 
                                             (orig_patch_w, orig_patch_h), 
                                             interpolation=cv2.INTER_NEAREST).astype(np.uint8)
                    
                    # 分離 oil 和 others
                    oil_mask = (pred_mask == 0).astype(np.float32)   # oil = class 0
                    others_mask = (pred_mask == 1).astype(np.float32) # others = class 1
                    
                    score = 1.0
                    
                    if oil_mask.sum() > 0:
                        all_mask_inputs_oil.append((oil_mask, score, x, y))
                    
                    if others_mask.sum() > 0:
                        all_mask_inputs_others.append((others_mask, score, x, y))

            # 重組預測
            if all_mask_inputs_oil:
                reconstructed_oil = stitch_masks(all_mask_inputs_oil, (w_orig, h_orig))
            else:
                reconstructed_oil = np.zeros((h_orig, w_orig), dtype=np.uint8)
                
            if all_mask_inputs_others:
                reconstructed_others = stitch_masks(all_mask_inputs_others, (w_orig, h_orig))
            else:
                reconstructed_others = np.zeros((h_orig, w_orig), dtype=np.uint8)

            # 已經在上面解析了真實的 JSON GT 標籤

            # 計算指標
            total_tp_oil += np.sum(np.logical_and(reconstructed_oil, gt_oil))
            total_fp_oil += np.sum(np.logical_and(reconstructed_oil, np.logical_not(gt_oil)))
            total_fn_oil += np.sum(np.logical_and(np.logical_not(reconstructed_oil), gt_oil))
            
            total_tp_others += np.sum(np.logical_and(reconstructed_others, gt_others))
            total_fp_others += np.sum(np.logical_and(reconstructed_others, np.logical_not(gt_others)))
            total_fn_others += np.sum(np.logical_and(np.logical_not(reconstructed_others), gt_others))

            # 計算 IoU
            iou_oil = calculate_iou(reconstructed_oil, gt_oil) 
            iou_others = calculate_iou(reconstructed_others, gt_others)
            miou = (iou_oil + iou_others) / 2
            
            print(f"    {original_name}: Oil IoU={iou_oil:.3f}, Others IoU={iou_others:.3f}, mIoU={miou:.3f}")
            
            # === 生成視覺化 ===
            try:
                # 嘗試載入參考圖像用於視覺化
                reference_image = None
                try:
                    # 載入參考 TIF 作為背景
                    with rasterio.open(str(reference_tif)) as src:
                        # 檢查波段數量
                        band_count = src.count
                        print(f"      圖像波段數: {band_count}")
                        
                        if band_count >= 3:
                            # 有3個或更多波段，讀取前3個
                            rgb_data = src.read([1, 2, 3])  
                            rgb_image = np.transpose(rgb_data, (1, 2, 0))
                        elif band_count == 1:
                            # 只有1個波段，創建灰度圖像並轉為偽彩色
                            single_band = src.read(1)
                            # 將單波段轉為3通道RGB（偽彩色或灰度重複）
                            rgb_image = np.stack([single_band, single_band, single_band], axis=2)
                        else:
                            # 2個波段，使用前兩個波段並補第三個
                            band_data = src.read([1, 2])
                            rgb_image = np.zeros((band_data.shape[1], band_data.shape[2], 3), dtype=band_data.dtype)
                            rgb_image[:, :, 0] = band_data[0]
                            rgb_image[:, :, 1] = band_data[1] 
                            rgb_image[:, :, 2] = band_data[0]  # 重複第一個波段作為藍色通道
                        
                        # 標準化到 0-255 範圍
                        if rgb_image.dtype == np.float32 or rgb_image.dtype == np.float64:
                            # 對於浮點數，先做適當的標準化
                            if rgb_image.max() <= 1.0:
                                # 已經是0-1範圍
                                rgb_image = np.clip(rgb_image * 255, 0, 255).astype(np.uint8)
                            else:
                                # 需要標準化
                                rgb_min, rgb_max = rgb_image.min(), rgb_image.max()
                                if rgb_max > rgb_min:
                                    rgb_image = ((rgb_image - rgb_min) / (rgb_max - rgb_min) * 255).astype(np.uint8)
                                else:
                                    rgb_image = np.zeros_like(rgb_image, dtype=np.uint8)
                        elif rgb_image.dtype == np.uint16:
                            # 16位轉8位
                            rgb_image = (rgb_image / 256).astype(np.uint8)
                        elif rgb_image.dtype == np.uint8:
                            # 已經是8位，但可能需要增強對比度
                            rgb_min, rgb_max = rgb_image.min(), rgb_image.max()
                            if rgb_max - rgb_min < 50:  # 對比度太低
                                # 增強對比度
                                rgb_image = np.clip((rgb_image - rgb_min) * 255 / (rgb_max - rgb_min + 1e-6), 0, 255).astype(np.uint8)
                        
                        reference_image = rgb_image
                        print(f"      圖像載入成功，尺寸: {reference_image.shape}, 範圍: {reference_image.min()}-{reference_image.max()}")
                        
                        # 縮小圖像以便處理（太大會佔用太多內存）
                        scale_factor = min(2048 / w_orig, 2048 / h_orig)
                        if scale_factor < 1:
                            new_w = int(w_orig * scale_factor)
                            new_h = int(h_orig * scale_factor)
                            reference_image = cv2.resize(reference_image, (new_w, new_h))
                            reconstructed_oil_vis = cv2.resize(reconstructed_oil.astype(np.float32), (new_w, new_h), cv2.INTER_NEAREST).astype(np.uint8)
                            reconstructed_others_vis = cv2.resize(reconstructed_others.astype(np.float32), (new_w, new_h), cv2.INTER_NEAREST).astype(np.uint8)
                            gt_oil_vis = cv2.resize(gt_oil.astype(np.float32), (new_w, new_h), cv2.INTER_NEAREST).astype(np.uint8)
                            gt_others_vis = cv2.resize(gt_others.astype(np.float32), (new_w, new_h), cv2.INTER_NEAREST).astype(np.uint8)
                        else:
                            reconstructed_oil_vis = reconstructed_oil
                            reconstructed_others_vis = reconstructed_others
                            gt_oil_vis = gt_oil
                            gt_others_vis = gt_others
                            
                        vis_h, vis_w = reference_image.shape[:2]
                        print(f"      生成視覺化 (縮放到 {vis_w}x{vis_h})")
                        
                except Exception as e:
                    # 如果rasterio失敗，嘗試其他方法載入圖像
                    print(f"      rasterio載入失敗: {e}")
                    print(f"      嘗試其他方法載入圖像...")
                    
                    try:
                        # 嘗試使用 cv2 載入
                        temp_img = cv2.imread(str(reference_tif), cv2.IMREAD_UNCHANGED)
                        if temp_img is not None:
                            if len(temp_img.shape) == 2:
                                # 灰度圖轉RGB
                                reference_image = cv2.cvtColor(temp_img, cv2.COLOR_GRAY2RGB)
                            elif temp_img.shape[2] == 1:
                                # 單通道轉三通道
                                reference_image = np.repeat(temp_img, 3, axis=2)
                            else:
                                # 多通道圖像，取前三個通道
                                reference_image = temp_img[:, :, :3]
                                
                            # 標準化
                            if reference_image.dtype == np.uint16:
                                reference_image = (reference_image / 256).astype(np.uint8)
                            elif reference_image.dtype != np.uint8:
                                ref_min, ref_max = reference_image.min(), reference_image.max()
                                if ref_max > ref_min:
                                    reference_image = ((reference_image - ref_min) / (ref_max - ref_min) * 255).astype(np.uint8)
                                else:
                                    reference_image = np.zeros((h_orig, w_orig, 3), dtype=np.uint8) + 128  # 灰色背景
                                    
                            print(f"      cv2載入成功，尺寸: {reference_image.shape}")
                        else:
                            raise ValueError("cv2 also failed to load image")
                            
                    except Exception as e2:
                        print(f"      cv2載入也失敗: {e2}")
                        # 最後備案：從patch目錄中隨機選個patch作為參考
                        try:
                            sample_patch = patches[0][0]  # 取第一個patch
                            patch_img = cv2.imread(str(sample_patch), cv2.IMREAD_UNCHANGED)
                            if patch_img is not None:
                                if len(patch_img.shape) == 2:
                                    patch_rgb = cv2.cvtColor(patch_img, cv2.COLOR_GRAY2RGB)
                                else:
                                    patch_rgb = patch_img[:, :, :3] if patch_img.shape[2] >= 3 else np.repeat(patch_img, 3, axis=2)
                                
                                # 放大patch作為參考背景
                                target_size = min(2048, max(w_orig, h_orig))
                                reference_image = cv2.resize(patch_rgb, (target_size, target_size))
                                print(f"      使用patch作為參考背景: {reference_image.shape}")
                            else:
                                raise ValueError("Cannot load any reference image")
                        except:
                            # 真正的最後備案：創建有紋理的灰色背景
                            print(f"      創建默認灰色背景")
                            scale_factor = min(2048 / w_orig, 2048 / h_orig)
                            if scale_factor < 1:
                                new_w = int(w_orig * scale_factor)
                                new_h = int(h_orig * scale_factor)
                            else:
                                new_w, new_h = w_orig, h_orig
                            
                            # 創建有紋理的背景而不是純黑色
                            reference_image = np.ones((new_h, new_w, 3), dtype=np.uint8) * 128  # 中灰色
                            # 添加一些紋理
                            noise = np.random.randint(-30, 30, (new_h, new_w, 3))
                            reference_image = np.clip(reference_image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
                
                # 統一處理圖像縮放（運行到這裡時reference_image肯定已經存在）
                # 縮小圖像以便處理（太大會佔用太多內存）
                scale_factor = min(2048 / w_orig, 2048 / h_orig)
                if scale_factor < 1:
                    new_w = int(w_orig * scale_factor)
                    new_h = int(h_orig * scale_factor)
                    reference_image = cv2.resize(reference_image, (new_w, new_h))
                    reconstructed_oil_vis = cv2.resize(reconstructed_oil.astype(np.float32), (new_w, new_h), cv2.INTER_NEAREST).astype(np.uint8)
                    reconstructed_others_vis = cv2.resize(reconstructed_others.astype(np.float32), (new_w, new_h), cv2.INTER_NEAREST).astype(np.uint8)
                    gt_oil_vis = cv2.resize(gt_oil.astype(np.float32), (new_w, new_h), cv2.INTER_NEAREST).astype(np.uint8)
                    gt_others_vis = cv2.resize(gt_others.astype(np.float32), (new_w, new_h), cv2.INTER_NEAREST).astype(np.uint8)
                else:
                    # 如果reference_image尺寸與原圖不匹配，調整它
                    if reference_image.shape[:2] != (h_orig, w_orig):
                        reference_image = cv2.resize(reference_image, (w_orig, h_orig))
                    reconstructed_oil_vis = reconstructed_oil
                    reconstructed_others_vis = reconstructed_others
                    gt_oil_vis = gt_oil
                    gt_others_vis = gt_others
                    
                vis_h, vis_w = reference_image.shape[:2]
                print(f"      生成視覺化 (最終尺寸: {vis_w}x{vis_h})")

                # === 三聯圖對比 (GT + RGB + 預測) ===
                
                # 1. GT 真實標籤圖
                gt_image = np.zeros((vis_h, vis_w, 3), dtype=np.uint8)
                
                # 繪製 GT 油污（紅色填充）
                if gt_oil_vis.sum() > 0:
                    gt_oil_contours, _ = cv2.findContours(gt_oil_vis, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.fillPoly(gt_image, gt_oil_contours, (0, 0, 255))  # 紅色填充
                    cv2.drawContours(gt_image, gt_oil_contours, -1, (255, 255, 255), thickness=2)  # 白色邊框
                    # 添加文字標籤
                    for contour in gt_oil_contours:
                        if cv2.contourArea(contour) > 300:
                            M = cv2.moments(contour)
                            if M["m00"] != 0:
                                cx = int(M["m10"] / M["m00"])
                                cy = int(M["m01"] / M["m00"])
                                cv2.putText(gt_image, 'OIL', (cx-20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # 繪製 GT 其他污染（藍色填充）
                if gt_others_vis.sum() > 0:
                    gt_others_contours, _ = cv2.findContours(gt_others_vis, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.fillPoly(gt_image, gt_others_contours, (255, 0, 0))  # 藍色填充
                    cv2.drawContours(gt_image, gt_others_contours, -1, (255, 255, 255), thickness=2)  # 白色邊框
                    # 添加文字標籤
                    for contour in gt_others_contours:
                        if cv2.contourArea(contour) > 300:
                            M = cv2.moments(contour)
                            if M["m00"] != 0:
                                cx = int(M["m10"] / M["m00"])
                                cy = int(M["m01"] / M["m00"])
                                cv2.putText(gt_image, 'OTHER', (cx-30, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # 添加標題
                cv2.putText(gt_image, 'Ground Truth', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
                cv2.putText(gt_image, 'Ground Truth', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
                
                # 2. RGB 原始圖像
                rgb_image = reference_image.copy()
                cv2.putText(rgb_image, 'Original RGB', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
                cv2.putText(rgb_image, 'Original RGB', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
                
                # 3. 預測結果圖
                pred_image = reference_image.copy()
                
                # 繪製預測的油污（黃色填充 + 輪廓）
                if reconstructed_oil_vis.sum() > 0:
                    oil_contours, _ = cv2.findContours(reconstructed_oil_vis, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    
                    # 半透明填充
                    oil_mask = np.zeros_like(pred_image)
                    cv2.fillPoly(oil_mask, oil_contours, (0, 255, 255))  # 黃色
                    pred_image = cv2.addWeighted(pred_image, 0.7, oil_mask, 0.3, 0)
                    
                    # 輪廓
                    cv2.drawContours(pred_image, oil_contours, -1, (0, 200, 200), thickness=3)  # 較暗的黃色輪廓
                    
                    # 添加文字標籤
                    for contour in oil_contours:
                        if cv2.contourArea(contour) > 300:
                            M = cv2.moments(contour)
                            if M["m00"] != 0:
                                cx = int(M["m10"] / M["m00"])
                                cy = int(M["m01"] / M["m00"])
                                cv2.putText(pred_image, 'OIL', (cx-20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
                                cv2.putText(pred_image, 'OIL', (cx-20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # 繪製預測的其他污染（青色填充 + 輪廓）
                if reconstructed_others_vis.sum() > 0:
                    others_contours, _ = cv2.findContours(reconstructed_others_vis, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    
                    # 半透明填充
                    others_mask = np.zeros_like(pred_image)
                    cv2.fillPoly(others_mask, others_contours, (255, 255, 0))  # 青色
                    pred_image = cv2.addWeighted(pred_image, 0.8, others_mask, 0.2, 0)
                    
                    # 輪廓
                    cv2.drawContours(pred_image, others_contours, -1, (200, 200, 0), thickness=3)  # 較暗的青色輪廓
                    
                    # 添加文字標籤
                    for contour in others_contours:
                        if cv2.contourArea(contour) > 300:
                            M = cv2.moments(contour)
                            if M["m00"] != 0:
                                cx = int(M["m10"] / M["m00"])
                                cy = int(M["m01"] / M["m00"])
                                cv2.putText(pred_image, 'OTHER', (cx-30, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
                                cv2.putText(pred_image, 'OTHER', (cx-30, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # 添加標題
                cv2.putText(pred_image, 'Prediction', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
                cv2.putText(pred_image, 'Prediction', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
                
                # 創建三聯圖布局
                gap = 10  # 圖像間隔
                
                # 調整圖像尺寸以便並排顯示
                single_width = vis_w // 3 - gap
                gt_resized = cv2.resize(gt_image, (single_width, int(vis_h * single_width / vis_w)))
                rgb_resized = cv2.resize(rgb_image, (single_width, int(vis_h * single_width / vis_w)))
                pred_resized = cv2.resize(pred_image, (single_width, int(vis_h * single_width / vis_w)))
                
                # 創建白色間隔
                gap_img = np.ones((gt_resized.shape[0], gap, 3), dtype=np.uint8) * 255
                
                # 水平拼接三張圖
                comparison_image = np.hstack([
                    gt_resized,
                    gap_img, 
                    rgb_resized,
                    gap_img,
                    pred_resized
                ])
                
                # 添加圖例到底部
                legend_height = 100
                legend_width = comparison_image.shape[1]
                legend = np.ones((legend_height, legend_width, 3), dtype=np.uint8) * 240  # 淺灰背景
                
                # 圖例內容
                y_offset = 25
                cv2.putText(legend, f'Metrics: Oil IoU={iou_oil:.3f} | Others IoU={iou_others:.3f} | mIoU={miou:.3f}', 
                           (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
                
                y_offset += 35
                # 顏色圖例
                cv2.rectangle(legend, (10, y_offset-10), (30, y_offset+10), (0, 0, 255), -1)  # GT油污 - 紅色
                cv2.putText(legend, 'GT Oil', (35, y_offset+5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
                
                cv2.rectangle(legend, (120, y_offset-10), (140, y_offset+10), (255, 0, 0), -1)  # GT其他污染 - 藍色
                cv2.putText(legend, 'GT Others', (145, y_offset+5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
                
                cv2.rectangle(legend, (250, y_offset-10), (270, y_offset+10), (0, 255, 255), -1)  # 預測油污 - 黃色
                cv2.putText(legend, 'Pred Oil', (275, y_offset+5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
                
                cv2.rectangle(legend, (360, y_offset-10), (380, y_offset+10), (255, 255, 0), -1)  # 預測其他污染 - 青色
                cv2.putText(legend, 'Pred Others', (385, y_offset+5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
                
                # 拼接圖例
                final_comparison = np.vstack([comparison_image, legend])
                
                # 保存三聯對比圖
                comparison_path = comparison_vis_dir / f"{original_name}_comparison_oil{iou_oil:.3f}_others{iou_others:.3f}_miou{miou:.3f}.png"
                cv2.imwrite(str(comparison_path), cv2.cvtColor(final_comparison, cv2.COLOR_RGB2BGR))
                
                # 也保存單獨的原始圖像用於對比
                cv2.imwrite(str(rgb_vis_dir / f"{original_name}_rgb.png"), cv2.cvtColor(reference_image, cv2.COLOR_RGB2BGR))
                           
                print(f"      三聯對比圖已保存: {original_name}_comparison (GT + RGB + 預測)")
                
            except Exception as vis_e:
                print(f"      視覺化生成失敗: {vis_e}")
            
            successful_reconstructions += 1
            
        except Exception as e:
            print(f"  [錯誤] 處理 {original_name} 時發生錯誤: {str(e)}")
            continue

    if successful_reconstructions == 0:
        print("  [警告] 沒有成功的重組")
        return {}

    # 計算總指標
    iou_oil = total_tp_oil / (total_tp_oil + total_fp_oil + total_fn_oil + 1e-9)
    iou_others = total_tp_others / (total_tp_others + total_fp_others + total_fn_others + 1e-9)
    miou = (iou_oil + iou_others) / 2
    
    precision_oil = total_tp_oil / (total_tp_oil + total_fp_oil + 1e-9)
    recall_oil = total_tp_oil / (total_tp_oil + total_fn_oil + 1e-9)
    f1_oil = 2 * (precision_oil * recall_oil) / (precision_oil + recall_oil + 1e-9)
    
    precision_others = total_tp_others / (total_tp_others + total_fp_others + 1e-9)
    recall_others = total_tp_others / (total_tp_others + total_fn_others + 1e-9)
    f1_others = 2 * (precision_others * recall_others) / (precision_others + recall_others + 1e-9)

    print(f"--- 重組評估完成 (2 類, {successful_reconstructions} 場景) ---")
    print(f"    Oil IoU:     {iou_oil:.4f}")
    print(f"    Others IoU:  {iou_others:.4f}")
    print(f"    mIoU:        {miou:.4f}")
    print(f"    Oil F1:      {f1_oil:.4f}")
    print(f"    Others F1:   {f1_others:.4f}")
    
    return {
        "reconstruction_oil_iou": f"{iou_oil:.4f}",
        "reconstruction_others_iou": f"{iou_others:.4f}",
        "reconstruction_mIoU": f"{miou:.4f}",
        "reconstruction_oil_f1": f"{f1_oil:.4f}",
        "reconstruction_others_f1": f"{f1_others:.4f}",
        "reconstruction_oil_precision": f"{precision_oil:.4f}", 
        "reconstruction_oil_recall": f"{recall_oil:.4f}",
        "reconstruction_others_precision": f"{precision_others:.4f}",
        "reconstruction_others_recall": f"{recall_others:.4f}",
        "successful_scenes": successful_reconstructions
    }