# Training and evaluation

Run commands from the repository root. The original experiments used separate branches for general segmentation, visual references and text-guided grasping. Choose the parent checkpoint from the table below. A higher stage number does not imply that all earlier stages ran in sequence.

## Environment

The server code uses UniPixel for S1–S3 and the UniRAP model with the modified SAM2 decoder for S4–S5. The training scripts use FlashAttention 2 and DeepSpeed ZeRO-2. The server dependency list specifies PyTorch 2.7.1, torchvision 0.22.1 and CUDA 12.8. For a separate training environment with a matching CUDA toolkit, use:

```bash
python3.10 -m venv .train-env
source .train-env/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt deepspeed==0.17.4 ninja packaging wheel
python -m pip install flash-attn==2.8.2 --no-build-isolation
```

The local release checks covered inference, evaluation and training argument parsing. Full distributed training has not been repeated locally.

## Data and model layout

Download the required subsets of [UniPixel-SFT-1M](https://huggingface.co/datasets/PolyU-ChenLab/UniPixel-SFT-1M) and extract them under `data/`, preserving the archive paths. The RealVLG and RAGNet loaders expect additional processed annotations and media. Obtain these separately. When bringing your own data, check the JSON fields and split names in the linked loaders before training.

```text
data/
  lisa/
  ref_youtube_vos/
  ... other UniPixel subsets used by the selected launcher
  RealVLG_Dataset/
    RAGNet/data/
    Cornell_VLG/metadata/
    GraspNet_VLG/metadata_filter/kinect/scene_0000/
    VMRD_VLG/
    OCID_VLG/
model_zoo/
  UniPixel-3B/
  sam2.1/sam2.1_hiera_base_plus.pt
unirap_outputs/
  S1_UniRAP_General_Seg/
  ... other downloaded or trained checkpoints
```

- [RAGNet loader](unipixel/dataset/sub_classes/ragnet_seg.py) resolves image and mask paths relative to `RAGNet/`. The GraspNet validation lists are `data/graspnet_test_seen_val_list.json` and `data/graspnet_test_novel_val_list.json` inside that directory.
- [RealVLG loader](unirap/dataset/sub_classes/realvlg_11b.py) reads the annotated boxes, masks, grasp rectangles and contacts. GraspNet uses Kinect scenes 0–99 for training, 100–129 for seen, 130–159 for similar and 160–189 for novel.
- [Visual reference loader](unirap/dataset/sub_classes/visual_refer_realvlg.py) supplies the reference prompts for S4.
- For initialization from upstream models, use [UniPixel-3B](https://huggingface.co/PolyU-ChenLab/UniPixel-3B) and [SAM 2.1 Hiera Base Plus](https://huggingface.co/facebook/sam2.1-hiera-base-plus). Full inference checkpoints already include their backbone and decoder.

## Launchers

The table abbreviates the common `S1_UniRAP_` prefix for each S1 checkpoint. The names in the launcher column are relative to [scripts/train](scripts/train). Download the parent into `unirap_outputs/` before running a launcher. Existing output directories are protected against accidental replacement.

| Output | Parent | Launcher |
| --- | --- | --- |
| S1 General_Seg | UniPixel-3B | Use the released checkpoint. The archived joint launcher targets the next row. |
| S1 General_Seg_Img_Video | UniPixel-3B | `s1_general_seg_train.sh` |
| S1 General_Image_Seg_Finetuning | S1 General_Seg | `s1_general_image_seg_train.sh` |
| S1 General_Video_Seg_Finetuning | S1 General_Seg_Img_Video | `s1_general_video_seg_train.sh` |
| S1 General_Image_Seg_RealVLG_Finetuning | S1 General_Seg | `s1_general_image_seg_realvlg_train.sh` |
| S2 Reason Aff Seg | S1 General_Seg | `s2_reason_aff_seg_train.sh` |
| S3 Visual Ref Seg | S1 General_Seg | `s3_visual_ref_seg_train.sh` |
| S4 Visual Ref Grasp | S3 | `s4_visual_ref_grasp_train.sh` |
| S5 Text Ref Grasp RealVLG | S1 General_Image_Seg_RealVLG_Finetuning | `s5_text_ref_grasp_train_wo_visual_ref.sh` |

The optional `s5_text_ref_grasp_train_w_visual_ref.sh` is a separate Cornell experiment. The original launcher pointed to a versioned S4 variant. The portable version uses the available S4 checkpoint. The main S5 checkpoint follows the RealVLG branch.

Example for S2 with two GPUs:

```bash
hf download 3David14/UniRAP --include 'S1_UniRAP_General_Seg/*' --local-dir unirap_outputs
CUDA_VISIBLE_DEVICES=0,1 bash scripts/train/s2_reason_aff_seg_train.sh
```

The launchers count visible GPUs to set the number of worker processes. Review the dataset mix, gradient accumulation and batch size in each launcher when changing GPU count.

## Evaluate

Use separate output directories for each split and run. Set `--limit 5` for a quick check or omit the flag to use all samples returned by the loader. Some loaders skip missing files. Check the reported sample count. Use `--workers 0` for the single-process prompt sampling used in local checks.

```bash
python -m unipixel.eval.infer_seg --dataset ragnet_graspnet --split val_seen \
  --model_path unirap_outputs/S2_UniRAP_Reason_Aff_Seg \
  --seg_pred_path outputs/val_seen --workers 0 --limit 5
python -m unipixel.eval.eval_refcoco outputs/val_seen

python -m unirap.eval.infer_vlg --dataset graspnet_vlg --split seen \
  --model_path unirap_outputs/S5_UniRAP_Text_Ref_Grasp_RealVLG_Finetuning \
  --seg_pred_path outputs/grasp_seen --workers 0
python -m unirap.eval.eval_vlg outputs/grasp_seen
```

For S4 use `visual_ref_graspnet_vlg` with the S4 model. Mask CIoU divides total intersection by total union. Mean mask IoU averages sample IoUs. Grasp accuracy uses the highest-IoU predicted and annotated rectangle pair for each sample and requires IoU above 0.25 and angle difference below 30 degrees. These are image-based metrics.

### Local S2 validation

These results come from the released inference code and the local RAGNet GraspNet validation lists. Run the S2 command above without `--limit 5` for each split, changing both `--split` and the output path. Use the default seed 0 and `--workers 0`. The loader excludes object ID 32 because its mask labels are unavailable. This removes 42 entries from the seen list. All other entries in both lists had their referenced files.

| Split | List entries | Evaluated | Mean mask IoU | Mask CIoU |
| --- | ---: | ---: | ---: | ---: |
| `val_seen` | 1,008 | 966 | 70.96% | 64.38% |
| `val_novel` | 1,018 | 1,018 | 51.57% | 42.10% |

These runs used one RTX 3090 with BF16 and SDPA. They measure mask overlap for S2. Grasp accuracy and video tracking require separate evaluations.
