import sys
from pathlib import Path
# ★ 將 main/ 加入 sys.path 尾端，讓本地 deeplab_mados/ 模組優先被 import
_MAIN_DIR = Path(__file__).resolve().parent.parent
if str(_MAIN_DIR) not in sys.path:
    sys.path.append(str(_MAIN_DIR))

import time
import torch
import psutil
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO
from utils import create_temp_data_yaml
from deeplab_adapter import DeepLabAdapter
# SegformerAdapter 只在需要時才 import（避免 transformers 未安裝時整個模組載入失敗）
import yaml

def calculate_accumulation_steps(physical_batch_size, nominal_batch_size):
    """
    計算梯度累積步數。
    如果顯存只能跑 batch=4 (physical)，但我們希望模擬 batch=64 (nominal) 的效果，
    則 accumulation_steps = 64 / 4 = 16。
    """
    if physical_batch_size >= nominal_batch_size:
        return 1
    return max(round(nominal_batch_size / physical_batch_size), 1)

def plot_custom_metrics(results_path, exp_name):
    """
    為非 YOLO 模型繪製訓練過程圖表 (Loss & IoU 並排)。
    讀取 Adapter 產生的 results.csv。
    """
    csv_path = results_path / 'results.csv'
    if not csv_path.exists():
        return

    try:
        df = pd.read_csv(csv_path)
        # 清除欄位名稱前後的空白
        df.columns = [c.strip() for c in df.columns]
        
        plt.figure(figsize=(14, 6))
        
        # --- 左圖：Loss 曲線 ---
        plt.subplot(1, 2, 1)
        if 'train_loss' in df.columns:
            plt.plot(df['epoch'], df['train_loss'], label='Train Loss', linewidth=2)
        if 'val_loss' in df.columns:
            plt.plot(df['epoch'], df['val_loss'], label='Val Loss', linewidth=2)
        plt.title('Loss Curve')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # --- 右圖：IoU 與 Metrics 曲線 ---
        plt.subplot(1, 2, 2)
        
        # 繪製 Oil IoU
        if 'train_oil_iou' in df.columns: 
            plt.plot(df['epoch'], df['train_oil_iou'], label='Train Oil IoU', color='blue', alpha=0.6, linestyle='--')
        if 'val_oil_iou' in df.columns: 
            plt.plot(df['epoch'], df['val_oil_iou'], label='Val Oil IoU', color='blue', linewidth=2)
            
        # 繪製 mIoU
        if 'train_miou' in df.columns: 
            plt.plot(df['epoch'], df['train_miou'], label='Train mIoU', color='green', alpha=0.6, linestyle='--')
        if 'val_miou' in df.columns: 
            plt.plot(df['epoch'], df['val_miou'], label='Val mIoU', color='green', linewidth=2)
        
        # 相容舊版欄位名稱 (若有的話)
        if 'train_iou' in df.columns and 'train_oil_iou' not in df.columns:
             plt.plot(df['epoch'], df['train_iou'], label='Train IoU', color='gray', alpha=0.6)
        if 'val_iou' in df.columns and 'val_oil_iou' not in df.columns:
             plt.plot(df['epoch'], df['val_iou'], label='Val IoU', color='black', linewidth=2)
        
        plt.title('IoU Metrics Curve')
        plt.xlabel('Epochs')
        plt.ylabel('Score')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = results_path / 'custom_metrics_plot.png'
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"  [資訊] 自訂訓練圖表已儲存至: {save_path}")
        
    except Exception as e:
        print(f"  [警告] 繪製圖表時發生錯誤: {e}")

def train_model(config, results_path):
    exp_name = config['experiment_name']
    print(f"\n{'='*20} 開始訓練: {exp_name} {'='*20}")
    print(f"結果將儲存於: {results_path}")

    try:
        # --- 1. 準備資料設定 ---
        dataset_config = config.get('dataset', {})
        if not dataset_config:
            print("  [錯誤] 訓練任務未定義 'dataset'。")
            return None
        
        # 設定預設值
        for key, val in [('train', 'images/train'), ('val', 'images/val'), ('test', 'images/test'), ('nc', 1), ('names', ['oil'])]:
            dataset_config.setdefault(key, val)
        
        temp_yaml_path = create_temp_data_yaml(dataset_config, results_path)

        # --- 2. 初始化模型 ---
        arch = config.get('architecture', 'yolo') # 預設為 yolo
        
        # 確保 architecture_cfg 存在並包含 in_channels
        architecture_cfg = config.get('architecture_cfg', {})
        if 'in_channels' in config:
            architecture_cfg['in_channels'] = config['in_channels']
        # 如果 config 中沒有設定，預設為 3
        architecture_cfg.setdefault('in_channels', 3)
        
        if arch == 'deeplabv3+':
            print(f"  [模型] 載入 DeepLabV3+ Adapter (Input Channels: {architecture_cfg['in_channels']})")
            model = DeepLabAdapter(config.get('base_model'), architecture_cfg=architecture_cfg)
            is_custom_model = True
        elif arch == 'segformer':
            print(f"  [模型] 載入 SegFormer Adapter")
            from segformer_adapter import SegformerAdapter  # lazy import
            model = SegformerAdapter(config) 
            is_custom_model = True
        elif arch == 'yolo':
            print(f"  [模型] 載入 YOLOv8")
            model = YOLO(config['base_model'])
            is_custom_model = False
        else:
            print(f"  [錯誤] 不支援的模型架構: {arch}")
            return None


        # --- 3. 準備訓練參數 (參數解耦) ---
        # 這些是 YOLO 和 Adapter 都通用的基礎參數
        batch_size = config.get('batch_size', 16)
        imgsz = config.get('imgsz', 640)
        epochs = config.get('epochs', 100)
        
        train_args = {
            'data': str(temp_yaml_path),
            'epochs': epochs,
            'imgsz': imgsz,
            'batch': batch_size,
            'patience': config.get('patience', 100),
            'project': str(results_path.parent),
            'name': results_path.name,
            'exist_ok': True,
            'lr0': config.get('lr0', 1e-4),
            'workers': config.get('workers', 4),
            # YOLO 特有參數 (Adapter 若沒用到會自動忽略或需在 Adapter 的 **kwargs 處理)
            'conf': config.get('eval_conf', 0.25),
            'iou': config.get('eval_iou', 0.6),
            'cls': config.get('cls_weight', 0.5),
            'mixup': config.get('mixup', 0.0),
        }
        # 選配: class_weights (若 YAML 有設定則傳入 adapter)
        if 'class_weights' in config:
            train_args['class_weights'] = config['class_weights']

        # --- 4. 處理梯度累積 (Gradient Accumulation) ---
        # 對於非 YOLO 模型，我們手動計算並傳入 accumulation_steps
        # YOLO 內部其實也有類似機制 (nbs)，但這裡我們針對 Custom Model 強制設定
        if is_custom_model:
            # 如果 YAML 沒寫，預設與 physical batch_size 一致 (不累積)
            target_batch_size = config.get('nominal_batch_size', batch_size) 
            acc_steps = calculate_accumulation_steps(batch_size, target_batch_size)
            train_args['accumulation_steps'] = acc_steps
            
            # 只有當真的有發生累積時，才印出提示，避免混淆
            if acc_steps > 1:
                print(f"  [策略] 啟動梯度累積: Physical Batch={batch_size}, Steps={acc_steps}, Equivalent Batch={batch_size * acc_steps}")
            else:
                print(f"  [策略] 無梯度累積: Batch={batch_size}")

        # ⭐⭐⭐ 新增功能：儲存 args.yaml (確保實驗可追溯) ⭐⭐⭐ 
        # 為了防止 yaml dump 報錯 (因為 config 內可能有 Path 物件)，先做簡單清洗
        args_save_path = results_path / 'args.yaml'
        config_to_save = {}
        for k, v in config.items():
            if isinstance(v, Path):
                config_to_save[k] = str(v)
            elif isinstance(v, list):
                # 處理 list 內的 Path 物件
                config_to_save[k] = [str(item) if isinstance(item, Path) else item for item in v]
            else:
                config_to_save[k] = v
                
        # 額外加入計算出的 accumulation_steps，方便日後查閱
        if is_custom_model and 'accumulation_steps' in train_args:
            config_to_save['calculated_accumulation_steps'] = train_args['accumulation_steps']

        with open(args_save_path, 'w', encoding='utf-8') as f:
            yaml.dump(config_to_save, f, allow_unicode=True, sort_keys=False)
            
        print(f"  [紀錄] 訓練配置檔已儲存至: {args_save_path}")


        # --- 5. 開始訓練 (統一呼叫點) ---
        start_time = time.time()
        process = psutil.Process()
        initial_ram = process.memory_info().rss
        
        # ⭐⭐⭐ 這裡就是您想要的「漂亮」寫法：只有一個進入點 ⭐⭐⭐
        training_output = model.train(**train_args)

        training_time = time.time() - start_time
        final_ram = process.memory_info().rss

        # --- 6. 處理結果與繪圖 ---
        # 取得最佳模型路徑 (相容 YOLO result 物件與 Adapter 回傳的 dict)
        if isinstance(training_output, dict):
            best_model_path_str = training_output.get('best_model_path')
        else:
            # YOLO 回傳的物件通常包含 save_dir
            best_model_path_str = str(results_path / 'weights' / 'best.pt')

        best_model_path = Path(best_model_path_str) if best_model_path_str else None

        # 如果是自訂模型，執行額外的繪圖
        if is_custom_model:
            plot_custom_metrics(results_path, exp_name)

        if not best_model_path or not best_model_path.exists():
            print("  [錯誤] 訓練結束，但找不到 best.pt 檔案。")
            return None
            
        training_results = {
            'training_time_minutes': f"{training_time / 60:.2f}",
            'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
            'Ram_GB': f"{(final_ram - initial_ram) / (1024 ** 3):.2f}",
            'best_model_path': str(best_model_path)
        }
        
        print(f"訓練完成！耗時: {training_results['training_time_minutes']} 分鐘")
        return training_results
        
    except Exception as e:
        print(f"訓練過程中發生嚴重錯誤: {e}")
        import traceback; traceback.print_exc()
        return None