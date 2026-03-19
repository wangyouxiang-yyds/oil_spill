#!/usr/bin/env python3
"""
三聯對比圖查看器 - 方便地查看GT vs RGB vs 預測結果
"""

import os
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from pathlib import Path
import numpy as np
from tkinter import filedialog, messagebox
import tkinter as tk
from tkinter import ttk

def show_comparison_images(results_dir):
    """
    顯示所有三聯對比圖的縮略圖網格
    """
    comparison_dir = Path(results_dir) / "reconstruction_comparisons"
    
    if not comparison_dir.exists():
        print(f"三聯對比圖目錄不存在: {comparison_dir}")
        return
    
    # 獲取所有對比圖
    comparison_files = list(comparison_dir.glob("*_comparison_*.png"))
    comparison_files = sorted(comparison_files)
    
    if not comparison_files:
        print("未找到三聯對比圖")
        return
    
    print(f"找到 {len(comparison_files)} 個三聯對比圖")
    
    # 計算網格大小
    n_images = len(comparison_files)
    cols = min(3, n_images)  # 最多3列
    rows = (n_images + cols - 1) // cols
    
    # 創建圖形
    fig = plt.figure(figsize=(20, 6*rows))
    fig.suptitle('三聯對比圖總覽 (GT + RGB + 預測)', fontsize=16, fontweight='bold')
    
    for i, img_path in enumerate(comparison_files, 1):
        try:
            # 讀取圖像
            img = mpimg.imread(img_path)
            
            # 提取場景名稱和指標
            filename = img_path.stem
            scene_name = filename.split('_comparison')[0]
            
            # 提取IoU信息
            parts = filename.split('_')
            oil_iou = "N/A"
            others_iou = "N/A"
            miou = "N/A"
            
            for part in parts:
                if part.startswith('oil'):
                    oil_iou = part[3:]
                elif part.startswith('others'):
                    others_iou = part[6:]
                elif part.startswith('miou'):
                    miou = part[4:]
            
            # 顯示圖像
            ax = fig.add_subplot(rows, cols, i)
            ax.imshow(img)
            ax.set_title(f'{scene_name}\nOil IoU: {oil_iou} | Others IoU: {others_iou} | mIoU: {miou}', 
                        fontsize=10, pad=10)
            ax.axis('off')
            
        except Exception as e:
            print(f"無法載入圖像 {img_path}: {e}")
            continue
    
    plt.tight_layout()
    plt.show()
    
    return comparison_files

def show_single_comparison(image_path):
    """
    顯示單個三聯對比圖的詳細視圖
    """
    try:
        img = mpimg.imread(image_path)
        
        # 提取場景名稱和指標
        filename = Path(image_path).stem
        scene_name = filename.split('_comparison')[0]
        
        # 提取IoU信息
        parts = filename.split('_')
        metrics = {}
        for part in parts:
            if part.startswith('oil'):
                metrics['Oil IoU'] = part[3:]
            elif part.startswith('others'):
                metrics['Others IoU'] = part[6:]
            elif part.startswith('miou'):
                metrics['mIoU'] = part[4:]
        
        # 創建圖形    
        fig, ax = plt.subplots(1, 1, figsize=(20, 10))
        
        ax.imshow(img)
        title = f'{scene_name} - 三聯對比 (GT + RGB + 預測)\n'
        title += ' | '.join([f'{k}: {v}' for k, v in metrics.items()])
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        ax.axis('off')
        
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"無法顯示圖像 {image_path}: {e}")

def interactive_viewer():
    """
    交互式圖像查看器
    """
    # 預設結果目錄
    default_results = "/mnt/backups/alanyh/oil_IR_0113/main/deeplab_mados/reconstruction_results"
    
    print("=== DeepLab MADOS 三聯對比圖查看器 ===")
    print()
    
    # 列出可用的實驗結果
    if Path(default_results).exists():
        experiment_dirs = [d for d in Path(default_results).iterdir() if d.is_dir()]
        if experiment_dirs:
            print("可用的實驗結果:")
            for i, exp_dir in enumerate(experiment_dirs, 1):
                print(f"  {i}. {exp_dir.name}")
            print()
            
            while True:
                try:
                    choice = input("選擇實驗編號 (或按 Enter 使用最新結果): ").strip()
                    
                    if choice == "":
                        # 使用最新的實驗目錄
                        selected_dir = max(experiment_dirs, key=lambda d: d.stat().st_mtime)
                        break
                    else:
                        choice_num = int(choice)
                        if 1 <= choice_num <= len(experiment_dirs):
                            selected_dir = experiment_dirs[choice_num - 1]
                            break
                        else:
                            print("無效選擇，請重新輸入")
                            
                except ValueError:
                    print("請輸入有效數字")
        else:
            print("未找到任何實驗結果")
            return
    else:
        print(f"結果目錄不存在: {default_results}")
        return
    
    print(f"載入實驗: {selected_dir.name}")
    print()
    
    # 顯示選項
    while True:
        print("請選擇操作：")
        print("  1. 顯示所有三聯對比圖總覽")
        print("  2. 選擇特定圖像詳細查看")
        print("  3. 列出所有可用圖像")
        print("  0. 退出")
        print()
        
        choice = input("輸入選項: ").strip()
        
        if choice == "1":
            print("正在載入所有三聯對比圖...")
            comparison_files = show_comparison_images(selected_dir)
            
        elif choice == "2":
            # 列出可用圖像
            comparison_dir = selected_dir / "reconstruction_comparisons"
            if comparison_dir.exists():
                comparison_files = sorted(list(comparison_dir.glob("*_comparison_*.png")))
                if comparison_files:
                    print("\n可用圖像:")
                    for i, img_path in enumerate(comparison_files, 1):
                        scene_name = img_path.stem.split('_comparison')[0]
                        print(f"  {i}. {scene_name}")
                    
                    try:
                        img_choice = int(input("\n選擇圖像編號: ")) - 1
                        if 0 <= img_choice < len(comparison_files):
                            print(f"顯示圖像: {comparison_files[img_choice].name}")
                            show_single_comparison(comparison_files[img_choice])
                        else:
                            print("無效選擇")
                    except ValueError:
                        print("請輸入有效數字")
                else:
                    print("未找到三聯對比圖")
            else:
                print("三聯對比圖目錄不存在")
                
        elif choice == "3":
            # 列出圖像文件
            comparison_dir = selected_dir / "reconstruction_comparisons"
            if comparison_dir.exists():
                comparison_files = sorted(list(comparison_dir.glob("*_comparison_*.png")))
                if comparison_files:
                    print("\n三聯對比圖列表:")
                    for img_path in comparison_files:
                        filename = img_path.stem
                        scene_name = filename.split('_comparison')[0]
                        
                        # 提取IoU信息
                        parts = filename.split('_')
                        oil_iou = "N/A"
                        others_iou = "N/A"
                        miou = "N/A"
                        
                        for part in parts:
                            if part.startswith('oil'):
                                oil_iou = part[3:]
                            elif part.startswith('others'):
                                others_iou = part[6:]
                            elif part.startswith('miou'):
                                miou = part[4:]
                        
                        print(f"  {scene_name}: Oil IoU={oil_iou}, Others IoU={others_iou}, mIoU={miou}")
                else:
                    print("未找到三聯對比圖")
            else:
                print("三聯對比圖目錄不存在")
                
        elif choice == "0":
            print("退出查看器")
            break
            
        else:
            print("無效選擇，請重新輸入")
            
        print()

def main():
    """
    主函數 - 支持命令行參數或交互模式
    """
    import sys
    
    if len(sys.argv) > 1:
        # 命令行模式
        results_dir = sys.argv[1]
        if Path(results_dir).exists():
            print(f"顯示結果: {results_dir}")
            show_comparison_images(results_dir)
        else:
            print(f"目錄不存在: {results_dir}")
    else:
        # 交互模式
        interactive_viewer()

if __name__ == "__main__":
    main()