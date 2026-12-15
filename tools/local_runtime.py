"""Strict offline loading of full UniRAP checkpoints."""
import json
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoProcessor


def load_complete(model_path, device='cuda:0', dtype=torch.bfloat16):
    model_path = Path(model_path).resolve()
    raw = json.loads((model_path / 'config.json').read_text())
    if raw['model_type'] == 'unirap_qwen2_5_vl':
        from unirap.model.vlg_qwen2_5_vl import UniRAPQwen2_5_VLConfig as Config
        from unirap.model.vlg_qwen2_5_vl import UniRAPQwen2_5_VLForConditionalGeneration as Model
    elif raw['model_type'] == 'pixel_qwen2_5_vl':
        from unipixel.model.qwen2_5_vl import PixelQwen2_5_VLConfig as Config
        from unipixel.model.qwen2_5_vl import PixelQwen2_5_VLForConditionalGeneration as Model
    else:
        raise ValueError('Unsupported complete checkpoint: ' + raw['model_type'])
    config = Config.from_pretrained(model_path, local_files_only=True)
    config.sam2_inference_mode = True
    # SAM2 and the language/vision backbone are included in these full shards.
    config.sam2_checkpoint = None
    config.base_model_path = None
    config._attn_implementation = 'sdpa'
    with init_empty_weights():
        model = Model(config)
    expected = model.state_dict()
    index = json.loads((model_path / 'model.safetensors.index.json').read_text())['weight_map']
    names = {}
    for name in index:
        if name.startswith('visual.'):
            target = 'model.' + name
        elif name.startswith('model.') and not name.startswith(('model.visual.', 'model.language_model.')):
            target = 'model.language_model.' + name[len('model.'):]
        else:
            target = name
        names[name] = target
    if len(set(names.values())) != len(names):
        raise ValueError('Checkpoint mapping contains duplicate destinations')
    missing = set(expected) - set(names.values())
    extra = set(names.values()) - set(expected)
    tied = {'lm_head.weight'} if config.tie_word_embeddings else set()
    allowed_missing = tied - set(names.values())
    if missing != allowed_missing or extra:
        raise ValueError(f'Incomplete checkpoint: missing={sorted(missing)}, extra={sorted(extra)}')
    for shard in sorted(set(index.values())):
        print('Loading ' + shard, flush=True)
        with safe_open(model_path / shard, framework='pt', device='cpu') as handle:
            if set(handle.keys()) != {k for k, v in index.items() if v == shard}:
                raise ValueError("Shard contents differ from index: " + shard)
            state = {}
            for old in handle.keys():
                if index.get(old) != shard:
                    raise ValueError('Shard/index mismatch: ' + old)
                name = names[old]
                tensor = handle.get_tensor(old)
                if tensor.shape != expected[name].shape:
                    raise ValueError('Shape mismatch: ' + old)
                if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                    raise ValueError('Nonfinite checkpoint tensor: ' + old)
                state[name] = tensor.to(dtype) if tensor.is_floating_point() else tensor
            result = model.load_state_dict(state, strict=False, assign=True)
            if result.unexpected_keys:
                raise ValueError(result.unexpected_keys)
    model.tie_weights()
    if any(p.is_meta for p in model.parameters()):
        raise ValueError('Unloaded meta parameter')
    if tied and model.lm_head.weight.data_ptr() != model.get_input_embeddings().weight.data_ptr():
        raise ValueError('Failed to restore tied embeddings')
    model.requires_grad_(False).eval().to(device=device, dtype=dtype)
    processor = AutoProcessor.from_pretrained(model_path, use_fast=True, do_resize=False, local_files_only=True)
    coverage = dict(status='passed', model_type=raw['model_type'], checkpoint_tensors=len(index),
                    model_state_tensors=len(expected), missing_parameters=[], unexpected_parameters=[],
                    tied_parameters=sorted(tied), attention='sdpa',
                    external_base_model_used=False, external_sam2_checkpoint_used=False)
    return model, processor, coverage
