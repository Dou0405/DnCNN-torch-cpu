import cv2
import os
import argparse
import glob
import numpy as np
import torch
from models import DnCNN

parser = argparse.ArgumentParser(description="DnCNN_Inference_Custom")
parser.add_argument("--num_of_layers", type=int, default=20, help="Number of total layers")
parser.add_argument("--logdir", type=str, default="logs/DnCNN-B", help='path of log files (pre-trained weights)')
parser.add_argument("--test_data", type=str, default='test', help='folder name under data/')
parser.add_argument("--out_dir", type=str, default='result', help='folder to save denoised images')
opt = parser.parse_args()

def normalize(data):
    return data / 255.

def main():
    print('Loading model from: {} ...\n'.format(opt.logdir))
    model = DnCNN(channels=1, num_of_layers=opt.num_of_layers)
    
    # 强制在 CPU 读取权重
    state_dict = torch.load(os.path.join(opt.logdir, 'net.pth'), map_location=torch.device('cpu'))
    
    # 兼容原版带有 module. 前缀的权重
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v
        
    model.load_state_dict(new_state_dict)
    model.eval()
    
    # 获取图片
    files_source = glob.glob(os.path.join('data', opt.test_data, '*.*'))
    files_source.sort()
    
    # 创建输出目录
    os.makedirs(opt.out_dir, exist_ok=True)
    
    for f in files_source:
            Img = cv2.imread(f)
            if Img is None:
                continue
                
            filename = os.path.basename(f)
            save_path = os.path.join(opt.out_dir, f"denoised_{filename}")

            # 判断是否为三通道彩色图像
            if len(Img.shape) == 3 and Img.shape[2] == 3:
                # 创建一个空的矩阵来存放处理后的彩色图像
                out_img = np.zeros_like(Img)
                
                # 对 B, G, R 三个通道分别进行降噪
                for c in range(3):
                    # 提取单通道
                    channel = np.float32(Img[:, :, c])
                    channel_norm = normalize(channel)
                    # 转换为张量，增加 batch 和 channel 维度：[1, 1, H, W]
                    channel_tensor = torch.Tensor(channel_norm).unsqueeze(0).unsqueeze(0)
                    
                    with torch.no_grad():
                        # 模型预测噪声残差并减去
                        out_tensor = torch.clamp(channel_tensor - model(channel_tensor), 0., 1.)
                    
                    # 放缩回 0-255 并放回对应的通道中
                    out_img[:, :, c] = (out_tensor.numpy()[0, 0, :, :] * 255.).astype(np.uint8)
                    
                cv2.imwrite(save_path, out_img)
                print(f"Processed COLOR {filename} ---> Saved to {save_path}")

            else:
                # 如果本身就是纯灰度图 (单通道)，保留原来的逻辑
                Img_gray = np.float32(Img) if len(Img.shape) == 2 else np.float32(Img[:, :, 0])
                Img_norm = normalize(Img_gray)
                Img_tensor = torch.Tensor(Img_norm).unsqueeze(0).unsqueeze(0)
                
                with torch.no_grad():
                    Out = torch.clamp(Img_tensor - model(Img_tensor), 0., 1.)
                    
                out_img = (Out.numpy()[0, 0, :, :] * 255.).astype(np.uint8)
                cv2.imwrite(save_path, out_img)
                print(f"Processed GRAY {filename} ---> Saved to {save_path}")

if __name__ == "__main__":
    main()