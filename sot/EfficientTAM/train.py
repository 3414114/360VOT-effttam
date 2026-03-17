import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import cv2
import numpy as np
from tqdm import tqdm

# 引入 EfficientTAM 模块
from efficient_track_anything.build_efficienttam import build_efficienttam
from efficient_track_anything.modeling.efficienttam_base import EfficientTAMBase


# ==========================================
# 1. 定义 Adapter 模块
# ==========================================
class AdapterBlock(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, input_dim)
        )
        nn.init.zeros_(self.layer[-1].weight)
        nn.init.zeros_(self.layer[-1].bias)

    def forward(self, x):
        return x + self.layer(x)


# ==========================================
# 2. 模型包装器
# ==========================================
class EfficientTAMFinetuner(nn.Module):
    def __init__(self, config_file, checkpoint_path, hidden_dim=256):
        super().__init__()
        print(f"Loading base model from {checkpoint_path}...")

        # 1. 构建模型，强制覆盖 image_size 为 512
        self.model: EfficientTAMBase = build_efficienttam(
            config_file,
            checkpoint_path,
            strict=True,
            hydra_overrides_extra=["++model.image_size=512"]
        )

        # 2. 手动强制修正 PromptEncoder 内部尺寸 (32x32)
        # 这一步是为了防止 checkpoints 中的配置覆盖了我们的设置
        target_size = (32, 32)
        if self.model.sam_prompt_encoder.image_embedding_size != target_size:
            print(
                f"Force fixing PromptEncoder size: {self.model.sam_prompt_encoder.image_embedding_size} -> {target_size}")
            self.model.sam_prompt_encoder.image_embedding_size = target_size
            self.model.sam_prompt_encoder.input_image_size = (512, 512)

        self.hidden_dim = hidden_dim

        # 3. 冻结参数
        for param in self.model.parameters():
            param.requires_grad = False

        # 4. 插入 Adapter
        self.adapter = AdapterBlock(input_dim=hidden_dim).to(self.model.device)
        self.adapter.requires_grad_(True)

    def _encode_memory_train(self, current_vision_feats, mask_logits):
        pix_feat = current_vision_feats[-1]
        mask_prob = torch.sigmoid(mask_logits)
        maskmem_out = self.model.memory_encoder(
            pix_feat, mask_prob, skip_mask_sigmoid=True
        )
        return maskmem_out["vision_features"], maskmem_out["vision_pos_enc"][0]

    def forward(self, video_frames, gt_masks):
        B, T, _, H, W = video_frames.shape

        with torch.no_grad():
            flattened_frames = video_frames.view(B * T, 3, H, W)
            backbone_out = self.model.image_encoder(flattened_frames)
            feature_maps = backbone_out["backbone_fpn"][-self.model.num_feature_levels:]
            vision_pos_embeds = backbone_out["vision_pos_enc"][-self.model.num_feature_levels:]

            vision_feats_list = [f.view(B, T, -1, f.shape[-2], f.shape[-1]) for f in feature_maps]
            vision_pos_list = [p.view(B, T, -1, p.shape[-2], p.shape[-1]) for p in vision_pos_embeds]

        memory_features = []
        memory_pos_enc = []
        total_loss = 0
        loss_steps = 0

        # 获取 Dense Position Embedding (应该是 32x32)
        dense_pe = self.model.sam_prompt_encoder.get_dense_pe()

        for t in range(T):
            curr_feats = [f[:, t, ...] for f in vision_feats_list]
            curr_pos = [p[:, t, ...] for p in vision_pos_list]
            curr_gt = gt_masks[:, t, ...]

            if t == 0:
                mem_feat, mem_pos = self._encode_memory_train(curr_feats, curr_gt)
                memory_features.append(mem_feat)
                memory_pos_enc.append(mem_pos)
                continue

            MAX_MEM = 3
            # Stack Memory
            mem_flat = torch.cat([m.flatten(2).permute(2, 0, 1) for m in memory_features[-MAX_MEM:]], dim=0)
            mem_pos_flat = torch.cat([m.flatten(2).permute(2, 0, 1) for m in memory_pos_enc[-MAX_MEM:]], dim=0)

            # Memory Attention
            curr_feat_flat = [f.flatten(2).permute(2, 0, 1) for f in curr_feats]
            curr_pos_flat = [p.flatten(2).permute(2, 0, 1) for p in curr_pos]

            pix_feat_with_mem = self.model.memory_attention(
                curr=curr_feat_flat,
                curr_pos=curr_pos_flat,
                memory=mem_flat,
                memory_pos=mem_pos_flat,
                num_obj_ptr_tokens=0
            )
            pix_feat_with_mem = pix_feat_with_mem.permute(1, 0, 2)

            # Adapter
            pix_feat_with_mem = self.adapter(pix_feat_with_mem)

            h, w = curr_feats[-1].shape[-2:]
            pix_feat_with_mem = pix_feat_with_mem.permute(0, 2, 1).view(B, self.hidden_dim, h, w)

            # Decoder Prompt
            sparse_emb, dense_emb = self.model.sam_prompt_encoder(
                points=None, boxes=None, masks=None
            )
            # 扩展 Batch
            sparse_emb = sparse_emb.repeat(B, 1, 1)

            # Mask Decoder
            low_res_masks, _, _, _ = self.model.sam_mask_decoder(
                image_embeddings=pix_feat_with_mem,
                image_pe=dense_pe,
                sparse_prompt_embeddings=sparse_emb,
                dense_prompt_embeddings=dense_emb,
                multimask_output=False,
                repeat_image=False,  # 必须保留这个修复
            )

            pred_masks = F.interpolate(low_res_masks, size=(H, W), mode="bilinear", align_corners=False)
            loss = F.binary_cross_entropy_with_logits(pred_masks, curr_gt)
            total_loss += loss
            loss_steps += 1

            if torch.rand(1) < 0.5:
                next_mem_input = pred_masks.detach()
            else:
                next_mem_input = curr_gt

            new_mem_feat, new_mem_pos = self._encode_memory_train(curr_feats, next_mem_input)
            memory_features.append(new_mem_feat)
            memory_pos_enc.append(new_mem_pos)

        return total_loss / (loss_steps + 1e-6)


# ==========================================
# 3. 数据集加载器
# ==========================================
class PanoramicVideoDataset(Dataset):
    def __init__(self, data_root, seq_len=5, img_size=512):
        self.data_root = data_root
        self.seq_len = seq_len
        self.img_size = img_size

        self.sequences = sorted([d for d in os.listdir(data_root)
                                 if os.path.isdir(os.path.join(data_root, d))])

        self.samples = []
        for seq_name in self.sequences:
            seq_path = os.path.join(data_root, seq_name)
            image_dir = os.path.join(seq_path, 'image')
            mask_dir = os.path.join(seq_path, 'mask')

            if not os.path.exists(image_dir) or not os.path.exists(mask_dir):
                continue

            frames = sorted([f for f in os.listdir(image_dir) if f.endswith('.jpg')])

            if len(frames) >= seq_len:
                for i in range(len(frames) - seq_len + 1):
                    self.samples.append({
                        'seq_name': seq_name,
                        'frame_names': frames[i: i + seq_len],
                        'image_dir': image_dir,
                        'mask_dir': mask_dir
                    })
        print(f"Found {len(self.samples)} training clips from {len(self.sequences)} sequences.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        imgs = []
        masks = []

        for fname in sample['frame_names']:
            img_path = os.path.join(sample['image_dir'], fname)
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            mask_fname = fname.replace('.jpg', '.png')
            mask_path = os.path.join(sample['mask_dir'], mask_fname)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)

            # Resize
            img = cv2.resize(img, (self.img_size, self.img_size))
            mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

            img_t = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0
            mask_t = torch.from_numpy(mask).float().unsqueeze(0)
            mask_t = (mask_t > 127.5).float()

            imgs.append(img_t)
            masks.append(mask_t)

        return torch.stack(imgs), torch.stack(masks)


def main():
    # 配置
    config_path = "configs/efficienttam/efficienttam_s_2.yaml"
    checkpoint_path = "checkpoints/efficienttam_s_2.pt"
    data_root = "trainData"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    try:
        model = EfficientTAMFinetuner(config_path, checkpoint_path).to(device)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-4,
        weight_decay=1e-4
    )

    dataset = PanoramicVideoDataset(data_root, seq_len=5, img_size=512)
    if len(dataset) == 0:
        print("Error: No data found.")
        return

    loader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=4)

    epochs = 10
    print("Start Training...")
    model.train()

    for epoch in range(epochs):
        pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{epochs}")
        epoch_loss = 0

        for batch_imgs, batch_masks in pbar:
            batch_imgs = batch_imgs.to(device)
            batch_masks = batch_masks.to(device)

            optimizer.zero_grad()
            loss = model(batch_imgs, batch_masks)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})

        print(f"Epoch {epoch + 1} Average Loss: {epoch_loss / len(loader):.4f}")
        os.makedirs("checkpoints", exist_ok=True)
        torch.save(model.adapter.state_dict(), f"checkpoints/adapter_epoch_{epoch + 1}.pth")


if __name__ == "__main__":
    main()