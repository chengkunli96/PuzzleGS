"""
生成棋盘格图像

用法:
    python make_chessboard.py --resolution 512 --num-cells 8 --output chessboard.png
    python make_chessboard.py -r 1024 -n 16 -o chessboard_1024.png
    
参数:
    --resolution, -r: 图像分辨率（正方形，默认 512）
    --num-cells, -n: 每条边上的格子数（默认 8）
    --output, -o: 输出文件路径（默认 chessboard.png）
    --color1: 第一种颜色（默认白色 "#FFFFFF"）
    --color2: 第二种颜色（默认黑色 "#000000"）
"""

import argparse
import numpy as np
from PIL import Image


def hex_to_rgb(hex_color):
    """将十六进制颜色转换为 RGB 元组"""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))


def make_chessboard(resolution, num_cells, color1=(255, 255, 255), color2=(0, 0, 0)):
    """
    生成棋盘格图像
    
    Args:
        resolution: 图像分辨率（正方形）
        num_cells: 每条边上的格子数
        color1: 第一种颜色 (R, G, B)
        color2: 第二种颜色 (R, G, B)
    
    Returns:
        PIL.Image: 棋盘格图像
    """
    # 创建图像数组
    img = np.zeros((resolution, resolution, 3), dtype=np.uint8)
    
    # 每个格子的大小
    cell_size = resolution / num_cells
    
    for i in range(resolution):
        for j in range(resolution):
            # 计算当前像素所在的格子索引
            cell_i = int(i / cell_size)
            cell_j = int(j / cell_size)
            
            # 棋盘格模式：(i + j) % 2 决定颜色
            if (cell_i + cell_j) % 2 == 0:
                img[i, j] = color1
            else:
                img[i, j] = color2
    
    return Image.fromarray(img)


def make_chessboard_fast(resolution, num_cells, color1=(255, 255, 255), color2=(0, 0, 0)):
    """
    快速生成棋盘格图像（向量化实现）
    
    Args:
        resolution: 图像分辨率（正方形）
        num_cells: 每条边上的格子数
        color1: 第一种颜色 (R, G, B)
        color2: 第二种颜色 (R, G, B)
    
    Returns:
        PIL.Image: 棋盘格图像
    """
    # 每个格子的大小
    cell_size = resolution / num_cells
    
    # 创建坐标网格
    y = np.arange(resolution)
    x = np.arange(resolution)
    xx, yy = np.meshgrid(x, y)
    
    # 计算每个像素所在的格子索引
    cell_x = (xx / cell_size).astype(int)
    cell_y = (yy / cell_size).astype(int)
    
    # 棋盘格模式
    pattern = (cell_x + cell_y) % 2
    
    # 创建 RGB 图像
    img = np.zeros((resolution, resolution, 3), dtype=np.uint8)
    
    # 填充颜色
    for c in range(3):
        img[:, :, c] = np.where(pattern == 0, color1[c], color2[c])
    
    return Image.fromarray(img)


def parse_args():
    parser = argparse.ArgumentParser(description="生成棋盘格图像")
    parser.add_argument('--resolution', '-r', type=int, default=512,
                        help='图像分辨率（正方形，默认 512）')
    parser.add_argument('--num-cells', '-n', type=int, default=8,
                        help='每条边上的格子数（默认 8）')
    parser.add_argument('--output', '-o', type=str, default='chessboard.png',
                        help='输出文件路径（默认 chessboard.png）')
    parser.add_argument('--color1', type=str, default='#FFFFFF',
                        help='第一种颜色（十六进制，默认白色 #FFFFFF）')
    parser.add_argument('--color2', type=str, default='#000000',
                        help='第二种颜色（十六进制，默认黑色 #000000）')
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    # 解析颜色
    color1 = hex_to_rgb(args.color1)
    color2 = hex_to_rgb(args.color2)
    
    print(f"生成棋盘格图像:")
    print(f"  分辨率: {args.resolution}x{args.resolution}")
    print(f"  格子数: {args.num_cells}x{args.num_cells}")
    print(f"  颜色1: {args.color1} -> RGB{color1}")
    print(f"  颜色2: {args.color2} -> RGB{color2}")
    print(f"  输出: {args.output}")
    
    # 生成棋盘格
    img = make_chessboard_fast(args.resolution, args.num_cells, color1, color2)
    
    # 保存
    img.save(args.output)
    print(f"已保存到: {args.output}")
