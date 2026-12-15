# UniRAP

**[NeurIPS 2026] UniRAP: Towards Unified Part-level Physical Affordance Reasoning and Actionable Perception**

[Checkpoints](https://huggingface.co/3David14/UniRAP) · [Training and evaluation](TRAINING.md) · [UniPixel data](https://huggingface.co/datasets/PolyU-ChenLab/UniPixel-SFT-1M)

UniRAP takes an image or video and a text instruction or visual reference. The segmentation stages return masks. The grasp stages also return bounding boxes and grasp candidates in image coordinates.

## Run the bottle example

The tested inference setup uses Linux, Python 3.10, a single RTX 3090, BF16 and PyTorch SDPA. Install the PyTorch build for your CUDA environment. The commands below use CUDA 12.4.

```bash
git clone https://github.com/lif314/UniRAP.git
cd UniRAP
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
hf download 3David14/UniRAP --include 'S5_UniRAP_Text_Ref_Grasp_RealVLG_Finetuning/*' --local-dir unirap_outputs
python tools/inference_local.py examples/bottle.png \
  'Please segment the white and blue bottle underneath the grey elephant toy.' \
  --output_dir outputs/bottle
```

Each folder contains a full model (about 7.8 GB) including SAM2 and the vision-language backbone. Download only the stages you need. Inference reads local files and checks tensor names, shapes, finite values and tied embeddings. No separate SAM2 download or FlashAttention is required for inference.

To verify downloaded shards on Linux, run `(cd unirap_outputs && sha256sum --check --ignore-missing -) < SHA256SUMS`. This checks the files present. Each complete stage should print two successful checks.

Open `outputs/bottle/overlay_000.png` for the first frame. The overlay draws the first grasp candidate per object. `result.json` contains the response, tensor coverage, boxes and all predicted grasp candidates. `predictions.npz` stores boolean masks ordered by object, frame, height and width. Replace the image path with a video or numbered frame directory and use `--sample_frames` to control sampling.

## Select a checkpoint

| Folder under `unirap_outputs/` | Input and task |
| --- | --- |
| `S2_UniRAP_Reason_Aff_Seg` | Text-guided affordance segmentation |
| `S3_UniRAP_Visual_Ref_Seg` | Visual reference segmentation |
| `S4_UniRAP_Visual_Ref_Grasp` | Visual reference segmentation and grasp prediction |
| `S5_UniRAP_Text_Ref_Grasp_RealVLG_Finetuning` | Text-guided segmentation and grasp prediction, the default |
| `S1_UniRAP_*` | General segmentation and initialization checkpoints listed in [Training](TRAINING.md) |

For S3 or S4, provide a single-channel reference mask for the first frame. The example extracts a box from object ID 64 and inserts it at the reference token. For a binary mask, omit `--reference_id`.

```bash
hf download 3David14/UniRAP --include 'S4_UniRAP_Visual_Ref_Grasp/*' --local-dir unirap_outputs
python tools/inference_local.py examples/bottle.png 'Please segment the object denoted by <|ref|>.' \
  --model_path unirap_outputs/S4_UniRAP_Visual_Ref_Grasp \
  --reference_mask examples/bottle_gt.png --reference_id 64 --output_dir outputs/visual
```

## Reproduce the local checks

After downloading S5, run the following commands.

```bash
hf download 3David14/UniRAP --include 'S2_UniRAP_Reason_Aff_Seg/*' --local-dir unirap_outputs
bash verify_inference.sh
```

The script tests two prompts on one GraspNet example. It checks saved masks, finite S5 outputs and recomputed union-mask IoU against object ID 64. The scorer reads ground truth after generation. See `outputs/inference_validation.json`.

| Prompt | S2 mask IoU | S5 mask IoU |
| --- | ---: | ---: |
| Pick up the white cylindrical bottle with the blue cap lying next to the grey elephant toy. | 0.000 | 0.000 |
| Please segment the white and blue bottle underneath the grey elephant toy. | 0.842 | 0.852 |

Both models missed the target under the pick-up instruction. Runtime checks can pass even when the prediction is wrong. This example illustrates sensitivity to phrasing. Physical grasp success requires separate testing.

## Credits and licensing

The project builds on [UniPixel](https://github.com/PolyU-ChenLab/UniPixel), [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) and [SAM 2](https://github.com/facebookresearch/sam2). The example image and label are from GraspNet via RAGNet. The original project [Apache 2.0 license](LICENSE) and [UniPixel BSD notice](LICENSE-UniPixel) are included. Retain upstream notices and follow the applicable terms for each dataset and model.
