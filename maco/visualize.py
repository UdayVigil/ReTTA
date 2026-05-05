"""
ViT-Base Layer-by-Layer Visualization with MACO

Usage:
  # Give your own input image and see how it flows through ViT blocks:
  python visualize.py --input_image path/to/your_image.png

  # Also generate MACO class visualization for specific classes:
  python visualize.py --input_image dog.png --classes 207 282

Outputs saved to: maco/outputs/
"""

import argparse
import os
import torch
import timm
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import torchvision.transforms as T
import torch.nn.functional as F

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Top-1000 ImageNet class names (subset used for display)
IMAGENET_CLASSES = {
    0: "tench", 1: "goldfish", 7: "cock", 8: "hen", 9: "ostrich",
    207: "golden_retriever", 243: "bull_mastiff", 282: "tiger_cat",
    340: "zebra", 385: "Indian_elephant", 388: "giant_panda",
    96: "toucan", 985: "daisy", 970: "alp", 972: "cliff"
}


# ── Preprocessing ─────────────────────────────────────────────────────────────

def load_image(path, size=224):
    img = Image.open(path).convert("RGB").resize((size, size))
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])
    tensor = T.ToTensor()(img)
    return img, normalize(tensor).unsqueeze(0)  # PIL image, (1,3,H,W) tensor


# ── Attention map extraction ──────────────────────────────────────────────────

def extract_attention_maps(model, inp, device):
    """
    Hook into each ViT block's attention and extract CLS→patch attention maps.
    Returns list of (12,) attention maps, one per block.
    """
    inp = inp.to(device)
    attention_maps = []

    hooks = []
    for block in model.blocks:
        def make_hook(block_ref):
            original_attn_forward = block_ref.attn.forward

            def attn_hook(x):
                B, N, C = x.shape
                qkv = block_ref.attn.qkv(x)
                qkv = qkv.reshape(B, N, 3, block_ref.attn.num_heads,
                                  C // block_ref.attn.num_heads).permute(2, 0, 3, 1, 4)
                q, k, v = qkv.unbind(0)
                scale = (C // block_ref.attn.num_heads) ** -0.5
                attn = (q @ k.transpose(-2, -1)) * scale
                attn = attn.softmax(dim=-1)
                # Save CLS token attention to all patches: (B, heads, patches)
                cls_attn = attn[0, :, 0, 1:]  # (heads, num_patches)
                attention_maps.append(cls_attn.mean(0).detach().cpu())  # avg over heads
                x = (attn @ v).transpose(1, 2).reshape(B, N, C)
                x = block_ref.attn.proj(x)
                return x

            block_ref.attn.forward = attn_hook
            return original_attn_forward

        orig = make_hook(block)
        hooks.append((block, orig))

    with torch.no_grad():
        logits = model(inp)

    # Restore original forward methods
    for block, orig in hooks:
        block.attn.forward = orig

    return attention_maps, logits


def attn_to_heatmap(attn_vec, grid_size=14, img_size=224):
    """Reshape flat attention vector → heatmap at image resolution."""
    attn = attn_vec.reshape(grid_size, grid_size).numpy()
    attn = (attn - attn.min()) / (attn.max() - attn.min() + 1e-8)
    heatmap = Image.fromarray((attn * 255).astype(np.uint8)).resize(
        (img_size, img_size), Image.BILINEAR)
    return np.array(heatmap) / 255.0


def overlay_heatmap(img_pil, heatmap):
    """Overlay red heatmap on original image."""
    img_np = np.array(img_pil).astype(float) / 255.0
    overlay = img_np.copy()
    overlay[:, :, 0] = np.clip(img_np[:, :, 0] * 0.5 + heatmap * 0.8, 0, 1)
    overlay[:, :, 1] = np.clip(img_np[:, :, 1] * 0.5, 0, 1)
    overlay[:, :, 2] = np.clip(img_np[:, :, 2] * 0.5, 0, 1)
    return overlay


# ── Layer-by-layer visualization ─────────────────────────────────────────────

def visualize_layers(model, input_path, device):
    """
    Show how input image flows through all 12 ViT blocks via attention maps.
    Saves one big figure: original + block 0,1,2,3,4,5,6,7,8,9,10,11 + prediction.
    """
    input_name = os.path.splitext(os.path.basename(input_path))[0]
    img_pil, inp = load_image(input_path)

    print("  Extracting attention maps from all 12 ViT blocks...")
    attn_maps, logits = extract_attention_maps(model, inp, device)

    # Get top-5 predictions
    probs = logits.softmax(-1)[0]
    top5 = probs.topk(5)
    top5_ids = top5.indices.tolist()
    top5_probs = top5.values.tolist()

    # Plot: original + 12 blocks in a 3×5 grid
    blocks_to_show = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    n_cols = 7
    n_rows = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(28, 9))
    axes = axes.flatten()

    # Original image
    axes[0].imshow(img_pil)
    axes[0].set_title("Input Image", fontsize=10, fontweight='bold')
    axes[0].axis('off')

    # Each ViT block attention
    layer_desc = {
        0: "Block 0\n(Patch embeddings\nlow-level)",
        1: "Block 1\n(Edges & colors)",
        2: "Block 2\n(Textures)",
        3: "Block 3\n(Local patterns)",
        4: "Block 4\n(Shapes)",
        5: "Block 5\n(Mid-level parts)",
        6: "Block 6\n(Semantic regions)",
        7: "Block 7\n(Object parts)",
        8: "Block 8\n(Global context)",
        9: "Block 9\n(Class grouping)",
        10: "Block 10\n(Deep semantics)",
        11: "Block 11\n(Final attention\nbefore logits)"
    }

    for idx, block_i in enumerate(blocks_to_show):
        ax = axes[idx + 1]
        if block_i < len(attn_maps):
            heatmap = attn_to_heatmap(attn_maps[block_i])
            overlay = overlay_heatmap(img_pil, heatmap)
            ax.imshow(overlay)
        else:
            ax.imshow(img_pil)
        ax.set_title(layer_desc[block_i], fontsize=7)
        ax.axis('off')

    # Prediction panel (last cell)
    ax_pred = axes[13]
    pred_text = "Top-5 Predictions:\n\n"
    for i, (cid, prob) in enumerate(zip(top5_ids, top5_probs)):
        cname = IMAGENET_CLASSES.get(cid, f"class_{cid}")
        pred_text += f"{i+1}. {cname}\n   ({prob*100:.1f}%)\n\n"
    ax_pred.text(0.05, 0.95, pred_text, transform=ax_pred.transAxes,
                 fontsize=8, verticalalignment='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    ax_pred.set_title("Predictions", fontsize=10, fontweight='bold')
    ax_pred.axis('off')

    # Hide unused axes
    for i in range(14, len(axes)):
        axes[i].axis('off')

    plt.suptitle(f"ViT-Base/16 — Layer-by-Layer Attention Flow\nInput: {input_name}",
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()

    save_path = os.path.join(OUTPUT_DIR, f"{input_name}_layer_flow.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")

    # Print predictions to terminal
    print(f"\n  Top-5 Predictions for '{input_name}':")
    for cid, prob in zip(top5_ids, top5_probs):
        cname = IMAGENET_CLASSES.get(cid, f"class_{cid}")
        print(f"    class {cid:4d} ({cname:25s}): {prob*100:.2f}%")

    return save_path


# ── MACO class visualization (fixed) ─────────────────────────────────────────

def get_imagenet_magnitude(size=224):
    freqs = np.fft.fftfreq(size)
    fx, fy = np.meshgrid(freqs, freqs)
    dist = np.sqrt(fx**2 + fy**2) + 1e-8
    mag = 1.0 / (dist ** 0.8)
    mag[0, 0] = 0
    mag = mag / mag.max()
    return torch.tensor(mag, dtype=torch.float32)


def maco_visualize(model, target_class, device, nb_steps=300, size=224, lr=0.1):
    model.eval()
    magnitude = get_imagenet_magnitude(size).to(device)
    phase = torch.randn(3, size, size, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([phase], lr=lr)
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])

    alpha = torch.zeros(size, size, device=device)
    alpha_count = 0

    for step in range(nb_steps):
        optimizer.zero_grad()

        # Phase → image
        imgs = []
        for c in range(3):
            spectrum = magnitude * torch.exp(1j * phase[c])
            ic = torch.fft.ifft2(spectrum).real
            ic = (ic - ic.min()) / (ic.max() - ic.min() + 1e-8)
            imgs.append(ic)
        img = torch.stack(imgs, 0)  # (3,H,W) in [0,1]

        # Crop augmentation
        cs = int(size * np.random.uniform(0.6, 1.0))
        i = np.random.randint(0, size - cs + 1)
        j = np.random.randint(0, size - cs + 1)
        crop = img[:, i:i+cs, j:j+cs]
        crop = F.interpolate(crop.unsqueeze(0), size=(size, size),
                             mode='bilinear', align_corners=False).squeeze(0)

        inp = normalize(crop).unsqueeze(0)
        logits = model(inp)
        loss = -logits[0, target_class]
        loss.backward()
        optimizer.step()

        if step > nb_steps // 2 and phase.grad is not None:
            alpha += phase.grad.abs().mean(0)
            alpha_count += 1

    if alpha_count > 0:
        alpha = alpha / alpha_count
        alpha = (alpha - alpha.min()) / (alpha.max() - alpha.min() + 1e-8)

    with torch.no_grad():
        imgs = []
        for c in range(3):
            spectrum = magnitude * torch.exp(1j * phase[c].detach())
            ic = torch.fft.ifft2(spectrum).real
            ic = (ic - ic.min()) / (ic.max() - ic.min() + 1e-8)
            imgs.append(ic)
        final_img = torch.stack(imgs, 0)

    return final_img.cpu(), alpha.cpu()


def save_class_visualization(img_tensor, alpha, class_id, class_name):
    img_np = img_tensor.permute(1, 2, 0).numpy()
    img_np = np.clip(img_np, 0, 1)
    alpha_np = alpha.numpy()
    img_masked = img_np * alpha_np[:, :, None]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img_np)
    axes[0].set_title(f"Class {class_id}: {class_name}\nVisualization", fontsize=10)
    axes[0].axis('off')

    axes[1].imshow(alpha_np, cmap='hot')
    axes[1].set_title("Alpha Mask\n(Spatial Importance)", fontsize=10)
    axes[1].axis('off')

    axes[2].imshow(np.clip(img_masked, 0, 1))
    axes[2].set_title("Masked Visualization\n(Important regions)", fontsize=10)
    axes[2].axis('off')

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, f"class_{class_id}_{class_name}.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_image', type=str, default=None,
                        help='Path to your input PNG/JPG image')
    parser.add_argument('--classes', type=int, nargs='+', default=None,
                        help='ImageNet class IDs for MACO visualization')
    parser.add_argument('--steps', type=int, default=300,
                        help='MACO optimization steps')
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print("Loading ViT-Base/16 (ImageNet pretrained)...")
    model = timm.create_model('vit_base_patch16_224', pretrained=True)
    model = model.to(device)
    model.eval()
    print("Model loaded.\n")

    # Layer-by-layer visualization on input image
    if args.input_image:
        print(f"--- Layer-by-Layer Visualization: {args.input_image} ---")
        visualize_layers(model, args.input_image, device)

    # MACO class visualization
    if args.classes:
        print(f"\n--- MACO Class Visualization ---")
        for cls_id in args.classes:
            cls_name = IMAGENET_CLASSES.get(cls_id, f"class_{cls_id}")
            print(f"  Visualizing class {cls_id} ({cls_name})...")
            img, alpha = maco_visualize(model, cls_id, device, nb_steps=args.steps)
            save_class_visualization(img, alpha, cls_id, cls_name)

    if not args.input_image and not args.classes:
        print("No input given. Running example with default classes...")
        for cls_id in [207, 282, 340]:
            cls_name = IMAGENET_CLASSES.get(cls_id, f"class_{cls_id}")
            print(f"  Visualizing class {cls_id} ({cls_name})...")
            img, alpha = maco_visualize(model, cls_id, device, nb_steps=args.steps)
            save_class_visualization(img, alpha, cls_id, cls_name)

    print(f"\nDone. Check outputs at: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
