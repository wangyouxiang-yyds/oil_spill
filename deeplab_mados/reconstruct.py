import torch
import torch.nn.functional as F
import numpy as np
import cv2
import rasterio
import json
from pathlib import Path
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2

from deeplab_adapter import DeepLabAdapter 

# 定義波段與解析度的對應關係 (與你 patch 程式一模一樣)
BAND_WAVELENGTHS = {
    '443': 60, '442': 60, '444': 60,  
    '492': 10, '489': 10,              
    '560': 10, '559': 10, '561': 10,   
    '665': 10, '667': 10,              
    '704': 20, '707': 20,              
    '740': 20, '739': 20, '741': 20,   
    '783': 20, '780': 20, '785': 20,   
    '833': 10, '835': 10,              
    '865': 20, '864': 20, '866': 20,   
    '1614': 20, '1610': 20, '1612': 20,
    '2202': 20, '2186': 20, '2191': 20 
}

def load_11bands_from_group(band_files):
    """將散落的 11 個波段讀取、對齊解析度，並疊加成 (H, W, 11)"""
    sorted_wavelengths = sorted(band_files.keys(), key=lambda w: int(w))
    bands_data = []
    
    # 尋找 10m 波段作為標準畫布大小
    ref_shape = None
    for w in sorted_wavelengths:
        if BAND_WAVELENGTHS[w] == 10:
            with rasterio.open(band_files[w]) as src:
                ref_shape = src.shape # (H, W)
            break
            
    if not ref_shape: return None
        
    for w in sorted_wavelengths:
        with rasterio.open(band_files[w]) as src:
            data = src.read(1).astype(np.float32)
            # 過濾異常值
            data = np.where((data > 10.0) | (data < 0), 0.0, data)
            # 將 20m 和 60m 的波段放大到與 10m 相同尺寸
            if data.shape != ref_shape:
                data = cv2.resize(data, (ref_shape[1], ref_shape[0]), interpolation=cv2.INTER_LINEAR)
            bands_data.append(data)
            
    return np.stack(bands_data, axis=-1)



def get_bgr_image(band_files, target_shape):
    def get_band(keys):
        for k in keys:
            if k in band_files:
                with rasterio.open(band_files[k]) as src:
                    data = src.read(1).astype(np.float32)
                    return cv2.resize(data, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR)
        return np.zeros(target_shape, dtype=np.float32)

    # 提取藍、綠、紅波段
    b = get_band(['492', '489'])
    g = get_band(['560', '559', '561'])
    r = get_band(['665', '667'])

    # OpenCV 使用 BGR 順序
    bgr = np.stack([b, g, r], axis=-1)
    
    # 動態亮度調整 (防呆：處理 0~1 或 0~10000 兩種不同尺度的資料)
    if bgr.max() > 10.0:
        bgr = bgr / 10000.0
    
    # 乘上 3.5 倍亮度，讓暗沉的海水與油汙在人眼中更清晰
    bgr = np.clip(bgr * 3.5 * 255, 0, 255).astype(np.uint8)
    return bgr


def get_crop_groups(scene_dir):
    """在 10m/20m/60m 資料夾中，自動將 _crop0, _crop1 等相同後綴的 11 波段分組"""
    scene_dir = Path(scene_dir)
    crop_groups = {} 
    
    for res_dir in ['10m', '20m', '60m']:
        res_path = scene_dir / res_dir
        if not res_path.exists(): continue
        for tif_file in res_path.glob('*.tif'):
            stem = tif_file.stem
            suffix = ""
            if "_crop" in stem:
                parts = stem.split("_crop")
                suffix = "_crop" + parts[-1]
                wavelength = parts[0].split('_')[-1]
            else:
                wavelength = stem.split('_')[-1]
                
            if wavelength in BAND_WAVELENGTHS:
                if suffix not in crop_groups: crop_groups[suffix] = {}
                crop_groups[suffix][wavelength] = tif_file
                
    # 只保留成功集齊 11 個波段的群組
    return {s: b for s, b in crop_groups.items() if len(b) >= 11}

def predict_large_image(model, large_image, patch_size=256, overlap=128, num_classes=2, device='cuda'):
    """使用疊好的 11 波段大圖進行滑動視窗預測"""
    model.model.eval()
    
    img_h, img_w, _ = large_image.shape
    prob_map = np.zeros((img_h, img_w, num_classes), dtype=np.float32)
    count_map = np.zeros((img_h, img_w, 1), dtype=np.float32)
    
    mean = [0.0915, 0.0694, 0.0556, 0.0530, 0.0652, 0.0654, 0.0671, 0.0486, 0.0667, 0.0490, 0.0419]
    std  = [0.1017, 0.0333, 0.0323, 0.0341, 0.0767, 0.0767, 0.0775, 0.0324, 0.0772, 0.0487, 0.0451]
    transforms = A.Compose([A.Normalize(mean=mean, std=std, max_pixel_value=1.0), ToTensorV2()])

    stride = patch_size - overlap
    
    y_coords = list(range(0, img_h - patch_size + 1, stride))
    if y_coords[-1] + patch_size < img_h: y_coords.append(img_h - patch_size)
        
    x_coords = list(range(0, img_w - patch_size + 1, stride))
    if x_coords[-1] + patch_size < img_w: x_coords.append(img_w - patch_size)

    boxes = [(y, x) for y in y_coords for x in x_coords]
    
    with torch.no_grad():
        for y, x in tqdm(boxes, desc="滑動預測中", leave=False):
            patch = large_image[y:y+patch_size, x:x+patch_size, :]
            tensor = transforms(image=patch)['image'].unsqueeze(0).to(device)
            logits = model.model(tensor)['out']
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy().transpose(1, 2, 0) 
            prob_map[y:y+patch_size, x:x+patch_size, :] += probs
            count_map[y:y+patch_size, x:x+patch_size, 0] += 1

    avg_prob_map = prob_map / np.maximum(count_map, 1.0)
    return np.argmax(avg_prob_map, axis=-1).astype(np.uint8)

def run_reconstruction_from_yaml(recon_cfg, exp_config):
    device = torch.device(recon_cfg.get('device', 'cuda:0') if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"=== 啟動大圖重組 (Reconstruction) ===")
    print(f"使用的模型路徑: {recon_cfg['model_path']}")
    
    arch_cfg = exp_config.get('architecture_cfg', {})
    model = DeepLabAdapter(model_path=recon_cfg['model_path'], architecture_cfg=arch_cfg)
    model.to(device)
    
    test_image_dir = Path(recon_cfg['test_image_dir'])
    original_data_root = Path(recon_cfg['original_data_root'])
    num_classes = recon_cfg.get('num_classes', 2)
    target_idx = arch_cfg.get('target_class_index', 1)
    
    # 1. 蒐集測試集的所有檔名
    print(f"正在分析測試集場景...")
    test_patch_files = list(test_image_dir.rglob('*.tif')) + list(test_image_dir.rglob('*.npy'))
    test_stems = [f.stem for f in test_patch_files]
    
    print(f"正在 {original_data_root} 尋找對應的 11 波段原始檔案...")
    
    # 2. 尋找所有包含 '10m' 的場景資料夾
    scene_dirs = [p.parent for p in original_data_root.rglob('10m') if p.is_dir()]
    
    tasks = []
    for s_dir in scene_dirs:
        scene_name = s_dir.name # 例如: 20190530_S2
        crop_groups = get_crop_groups(s_dir)
        
        for suffix, band_files in crop_groups.items():
            # 檢查這組大圖是不是屬於測試集 (Patch檔名必定包含 場景名稱+crop後綴)
            search_key = f"{scene_name}{suffix}"
            is_in_test = any(search_key in stem for stem in test_stems)
            
            if is_in_test:
                tasks.append((scene_name, suffix, band_files, s_dir))
                
    print(f"✅ 過濾後，找到 {len(tasks)} 組測試集大圖準備重組。")

    output_dir = Path(recon_cfg['model_path']).parent.parent / "reconstruction_output"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 3. 開始逐張載入、合併 11 波段、並預測
    for i, (scene_name, suffix, band_files, s_dir) in enumerate(tasks):
        img_name = f"{scene_name}{suffix}"
        print(f"\n[{i+1}/{len(tasks)}] 正在合併波段與重組: {img_name}")
        
        # 1. 大圖預測
        large_image = load_11bands_from_group(band_files)
        if large_image is None: continue
        final_mask = predict_large_image(model, large_image, patch_size=recon_cfg.get('image_size', 256), overlap=128, num_classes=num_classes, device=device)
        h, w = final_mask.shape
        
        #  2. 產出人眼可見的原圖 (RGB)
        bgr_image = get_bgr_image(band_files, (h, w))

        # 3. 建立 Prediction 彩色圖
        vis_color = np.zeros((h, w, 3), dtype=np.uint8)
        if num_classes == 2:
            vis_color[final_mask == target_idx] = [0, 255, 255] # 黃色 (油汙)
        elif num_classes == 3:
            vis_color[final_mask == target_idx] = [0, 255, 255] # 黃色 (油汙)
            others_idx = 2 if target_idx == 1 else 1
            vis_color[final_mask == others_idx] = [0, 0, 255]   # 紅色 (其他)
            
        # 4. 尋找對應的 JSON 並建立 GT 彩色圖
        gt_color = np.zeros((h, w, 3), dtype=np.uint8)
        scene_root = s_dir 
        json_path = None
        # 取得該資料夾下所有的 JSON 檔
        all_jsons = list(scene_root.glob("*.json"))
        
        # ★ 修正 2：更聰明的防呆尋找邏輯
        if len(all_jsons) == 1:
            # 如果這個資料夾裡只有 1 個 JSON，不用懷疑，絕對是它！
            json_path = all_jsons[0]
        elif len(all_jsons) > 1:
            # 如果有多個 JSON (例如有 crop0 也有 crop1)
            if suffix: # 如果有 crop 後綴 (例如 _crop0)
                candidates = list(scene_root.glob(f"*{suffix}.json"))
                if candidates: json_path = candidates[0]
            else: # 如果沒有 crop 後綴，就找最原始的 json
                candidates = list(scene_root.glob("*.json"))
                candidates = [c for c in candidates if "_crop" not in c.name]
                if candidates: json_path = candidates[0]
            
        if json_path and json_path.exists():
            print(f"  👉 找到 JSON: {json_path.name}")
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            x_offset, y_offset = 0, 0
            is_full_json = "_crop" not in json_path.name
            if is_full_json and suffix:
                if suffix == "_crop1": x_offset = 5490
                elif suffix == "_crop2": y_offset = 5490
                elif suffix == "_crop3": x_offset, y_offset = 5490, 5490

            drawn_polygons = 0
            for shape in data.get('shapes', []):
                label = shape.get('label', '').lower()
                points = np.array(shape['points'], dtype=np.float32)
                
                if is_full_json and suffix:
                    points[:, 0] -= x_offset
                    points[:, 1] -= y_offset
                    
                points = np.int32(points)
                if label == 'oil':
                    cv2.fillPoly(gt_color, [points], color=[0, 255, 255]) 
                    drawn_polygons += 1
                elif label == 'others' and num_classes == 3: 
                    cv2.fillPoly(gt_color, [points], color=[0, 0, 255])
                    drawn_polygons += 1
            print(f"  🎨 實際畫出了 {drawn_polygons} 個目標多邊形。")
        else:
            print(f"  ⚠️ 找不到對應的 JSON，GT 區域將保持空白。")
            
        # 5. 拼接對比圖 (左 GT, 右 Pred) 並加上分隔白線
        separator = np.full((h, 10, 3), 255, dtype=np.uint8) 
        comparison_img = cv2.hconcat([bgr_image, separator, gt_color, separator, vis_color])
        
        # 加上文字標籤 (調整了座標位置以符合 3 張圖的寬度)
        font, font_scale = cv2.FONT_HERSHEY_SIMPLEX, max(h / 1500.0, 1.0)
        thickness = max(int(font_scale * 2), 2)
        cv2.putText(comparison_img, "RGB Image", (50, int(h/20)), font, font_scale, (255,255,255), thickness, cv2.LINE_AA)
        cv2.putText(comparison_img, "Ground Truth", (w + 10 + 50, int(h/20)), font, font_scale, (255,255,255), thickness, cv2.LINE_AA)
        cv2.putText(comparison_img, "Prediction", (w*2 + 20 + 50, int(h/20)), font, font_scale, (255,255,255), thickness, cv2.LINE_AA)
        
        out_path = output_dir / f"{img_name}_comparison.jpg"
        cv2.imwrite(str(out_path), comparison_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        print(f"✅ 三拼對比圖儲存成功: {out_path}")
        
    print(f"\n=== 重組任務完成！ ===")
    print(f"{'='*60}")