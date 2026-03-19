# ==============================================================================
# ===              evaluation_module.py (負責所有指標計算與報表輸出)           ===
# ==============================================================================
import numpy as np
import pandas as pd
from ultralytics import YOLO
from deeplab_adapter import DeepLabAdapter

def evaluate_and_visualize(exp_config, data_yaml_path, model_path, results_path):
    exp_name = exp_config.get('test_name') or exp_config['experiment_name']
    print(f"\n{'='*100}")
    print(f"=== 開始執行語意分割標準評估: {exp_name} ===")
    print(f"{'='*100}")
    
    arch = exp_config.get('architecture', 'yolo')
    imgsz = exp_config.get('imgsz', 240)
    
    if arch == 'deeplabv3+':
        arch_cfg = exp_config.get('architecture_cfg', {})
        arch_cfg.setdefault('in_channels', exp_config.get('in_channels', 11))
        model = DeepLabAdapter(model_path, architecture_cfg=arch_cfg)
        
        # 取得模型推論的混淆矩陣
        raw_results = model.val(data=str(data_yaml_path), split='test', imgsz=imgsz)
        
        # 呼叫獨立的評估計算函式
        eval_results = calculate_and_print_metrics(raw_results)
        return eval_results

    else:
        # YOLO 原生評估
        model = YOLO(model_path)
        eval_results = model.val(data=str(data_yaml_path), split='test', imgsz=imgsz)
        return dict(eval_results)


def calculate_and_print_metrics(raw_results):
    """
    接收混淆矩陣，計算 IoU, Precision, Recall, F1，並印出排版報表。
    解決了測試集中缺少某類別時的 NaN 計算陷阱。
    """
    conf_matrix = raw_results["conf_matrix"]
    oil_idx = raw_results["target_class_index"]
    CLASS_NAMES = raw_results["class_names"]
    num_c = raw_results["num_classes"]

    intersection = np.diag(conf_matrix)
    gt_totals = conf_matrix.sum(axis=1)
    pred_totals = conf_matrix.sum(axis=0)

    # 避免除以零：當 gt_totals 為 0 時，使用 np.nan 標記，避免拉低 mIoU
    with np.errstate(divide='ignore', invalid='ignore'):
        recall = np.where(gt_totals > 0, intersection / gt_totals, np.nan)
        precision = np.where(pred_totals > 0, intersection / pred_totals, np.nan)
        
        iou_denom = gt_totals + pred_totals - intersection
        iou = np.where(iou_denom > 0, intersection / iou_denom, np.nan)
        
        f1_denom = precision + recall
        f1 = np.where(f1_denom > 0, 2 * precision * recall / f1_denom, np.nan)

    accuracy = intersection.sum() / (conf_matrix.sum() + 1e-9)
    # 使用 nanmean 計算平均，忽略掉沒有出現的類別
    miou = np.nanmean(iou)
    f1_macro = np.nanmean(f1)

    # === 輸出詳細指標報表 ===
    print(f"\n=== 詳細指標統計 ===")
    for idx, name in enumerate(CLASS_NAMES):
        print(f"[{name}] (class {idx}):")
        print(f"  IoU:       {iou[idx]:.4f}" if not np.isnan(iou[idx]) else "  IoU:       N/A (測試集無此類)")
        print(f"  Precision: {precision[idx]:.4f}" if not np.isnan(precision[idx]) else "  Precision: N/A")
        print(f"  Recall:    {recall[idx]:.4f}" if not np.isnan(recall[idx]) else "  Recall:    N/A")
        print(f"  F1:        {f1[idx]:.4f}" if not np.isnan(f1[idx]) else "  F1:        N/A")

    print(f"\n總體指標:")
    print(f"  mIoU:     {miou:.4f}")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  F1-macro: {f1_macro:.4f}")
    print("="*30)

    # === 使用 Pandas 渲染 Table 5 混淆矩陣 ===
    conf_matrix_pct = np.zeros_like(conf_matrix, dtype=float)
    np.divide(conf_matrix * 100, gt_totals[:, None], out=conf_matrix_pct, where=gt_totals[:, None]!=0)
    
    df = pd.DataFrame(conf_matrix_pct, index=CLASS_NAMES, columns=CLASS_NAMES)
    df = df.map(lambda x: f"{x:.1f}")
    df['# of pixels'] = gt_totals.astype(str)
    
    # 填入 NaN 時顯示 N/A
    df['Recall (%)'] = [f"{x:.1f}" if not np.isnan(x) else "N/A" for x in (recall * 100)]
    df.loc['IoU (%)'] = [f"{x:.1f}" if not np.isnan(x) else "N/A" for x in (iou * 100)] + ['mIoU:', f"{miou * 100:.1f}"]
    df.loc['Precision (%)'] = [f"{x:.1f}" if not np.isnan(x) else "N/A" for x in (precision * 100)] + ['Accuracy:', f"{accuracy * 100:.1f}"]
    df.loc['F1-score (%)'] = [f"{x:.1f}" if not np.isnan(x) else "N/A" for x in (f1 * 100)] + ['F1-macro:', f"{f1_macro * 100:.1f}"]

    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    print("\n" + "="*100)
    print("評估混淆矩陣與綜合指標 (行: 真實標籤, 列: 預測標籤)")
    print("="*100)
    print(df)
    print("="*100)

    # === 準備回傳給主程式 (寫入 Excel) 的資料字典 ===
    # 這裡的 Key 已經完美還原你原本的設計，確保 Excel 欄位不會跑掉
    
    oil_idx = raw_results["target_class_index"]
    
    eval_results = {
        'mIoU': float(f"{miou:.4f}"),
        'Accuracy': float(f"{accuracy:.4f}"),
        'F1-macro': float(f"{f1_macro:.4f}"),
        'IoU(Oil)': float(f"{iou[oil_idx]:.4f}") if not np.isnan(iou[oil_idx]) else 0.0,
        'Precision(Oil)': float(f"{precision[oil_idx]:.4f}") if not np.isnan(precision[oil_idx]) else 0.0,
        'Recall(Oil)': float(f"{recall[oil_idx]:.4f}") if not np.isnan(recall[oil_idx]) else 0.0,
        'F1(Oil)': float(f"{f1[oil_idx]:.4f}") if not np.isnan(f1[oil_idx]) else 0.0,
    }
    
    # 對於 2 類模式，添加 Others 類別的指標
    if num_c == 2:
        other_idx = 1 - oil_idx
        other_name = CLASS_NAMES[other_idx]
        eval_results.update({
            f'IoU({other_name})': float(f"{iou[other_idx]:.4f}") if not np.isnan(iou[other_idx]) else 0.0,
            f'Precision({other_name})': float(f"{precision[other_idx]:.4f}") if not np.isnan(precision[other_idx]) else 0.0,
            f'Recall({other_name})': float(f"{recall[other_idx]:.4f}") if not np.isnan(recall[other_idx]) else 0.0,
            f'F1({other_name})': float(f"{f1[other_idx]:.4f}") if not np.isnan(f1[other_idx]) else 0.0,
        })
    
    # 對於 3 類模式，添加 Background 和 Others 類別的指標
    elif num_c == 3:
        bg_idx = 0
        others_idx = 2 if oil_idx == 1 else 1
        eval_results.update({
            'IoU(Background)': float(f"{iou[bg_idx]:.4f}") if not np.isnan(iou[bg_idx]) else 0.0,
            'Precision(Background)': float(f"{precision[bg_idx]:.4f}") if not np.isnan(precision[bg_idx]) else 0.0,
            'Recall(Background)': float(f"{recall[bg_idx]:.4f}") if not np.isnan(recall[bg_idx]) else 0.0,
            'F1(Background)': float(f"{f1[bg_idx]:.4f}") if not np.isnan(f1[bg_idx]) else 0.0,
            
            'IoU(Others)': float(f"{iou[others_idx]:.4f}") if not np.isnan(iou[others_idx]) else 0.0,
            'Precision(Others)': float(f"{precision[others_idx]:.4f}") if not np.isnan(precision[others_idx]) else 0.0,
            'Recall(Others)': float(f"{recall[others_idx]:.4f}") if not np.isnan(recall[others_idx]) else 0.0,
            'F1(Others)': float(f"{f1[others_idx]:.4f}") if not np.isnan(f1[others_idx]) else 0.0,
        })

    # (為了避免 YOLO 底層框架呼叫時報錯，偷偷補上兩個原生 YOLO 會用到的 key)
    eval_results['metrics/mAP50-95(M)'] = float(f"{miou:.4f}")
    eval_results['metrics/mIoU'] = float(f"{miou:.4f}")

    # 建立包裝器以防止 YOLO 生態系的呼叫報錯
    class OutputWrapper(dict):
        def __init__(self, d):
            super().__init__(d)
            self.box = type('B', (), {'map': 0, 'map50': 0, 'mp':0, 'mr':0})()
            self.seg = type('S', (), {'map': 0, 'map50': 0, 'mp':0, 'mr':0})()
    
    return OutputWrapper(eval_results)