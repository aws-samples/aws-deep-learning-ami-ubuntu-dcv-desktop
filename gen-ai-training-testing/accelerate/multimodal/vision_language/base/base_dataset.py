"""Base dataset class for vision-language model training using adapters."""

import json
from pathlib import Path
from typing import Dict, Any, Optional
from PIL import Image
import torch
from torch.utils.data import Dataset
import requests
from io import BytesIO
import base64

from .base_adapter import BaseVLMAdapter


class VLMDataset(Dataset):
    """
    Vision-language dataset using adapter pattern.
    
    This dataset works with any VLM family by using adapters to handle
    model-specific image processing and conversation formatting.
    """
    
    # Max resize attempts to fit within max_seq_length
    MAX_RESIZE_ATTEMPTS = 3
    
    def __init__(
        self,
        data_path: Path,
        adapter: BaseVLMAdapter,
        processor,
        tokenizer,
        max_seq_length: int = 2048,
        is_test: bool = False,
    ):
        self.data_path = data_path
        self.adapter = adapter
        self.processor = processor
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.is_test = is_test
        
        self.samples = []
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    self.samples.append(json.loads(line))
        
        print(f"Loaded {len(self.samples)} samples from {data_path}")
    
    def __len__(self):
        return len(self.samples)
    
    def _process_sample(self, sample, image=None):
        """Process image+text or text-only through the processor and return raw inputs."""
        formatted_text = self.adapter.format_conversation(
            sample['conversations'],
            self.processor,
            self.tokenizer
        )

        if formatted_text is None or not formatted_text.strip():
            raise ValueError("Formatted text is None or empty")

        # Process with or without image
        if image is not None:
            inputs = self.processor(
                text=[formatted_text],
                images=[image],
                padding=True,
                return_tensors="pt"
            )
        else:
            # Text-only processing for VLM
            inputs = self.processor(
                text=[formatted_text],
                padding=True,
                return_tensors="pt"
            )
        return inputs, formatted_text
    
    def _extract_inputs(self, inputs):
        """Extract and squeeze tensors from processor output."""
        input_ids = inputs['input_ids'].squeeze(0)

        # Handle optional vision inputs (may be None for text-only)
        pixel_values = inputs.get('pixel_values')
        if pixel_values is not None:
            pixel_values = pixel_values.squeeze(0)

        image_grid_thw = inputs.get('image_grid_thw')
        if image_grid_thw is not None:
            image_grid_thw = image_grid_thw.squeeze(0)

        attention_mask = inputs.get('attention_mask')
        if attention_mask is not None:
            attention_mask = attention_mask.squeeze(0)
        else:
            attention_mask = torch.ones_like(input_ids)

        # Extract mm_token_type_ids for Qwen3-VL (required for M-RoPE)
        mm_token_type_ids = inputs.get('mm_token_type_ids')
        if mm_token_type_ids is not None:
            mm_token_type_ids = mm_token_type_ids.squeeze(0)

        return input_ids, pixel_values, image_grid_thw, attention_mask, mm_token_type_ids
    
    def _fit_to_seq_length(self, sample, image=None):
        """
        Process sample, resizing image if needed to fit max_seq_length.

        With dynamic-resolution VLMs (e.g., Qwen3-VL), high-res images produce
        many vision tokens. If the total sequence exceeds max_seq_length, we
        progressively downscale the image to reduce vision token count.

        For text-only samples (image=None), just processes text.

        Returns (input_ids, pixel_values, image_grid_thw, attention_mask, mm_token_type_ids, formatted_text)
        or raises ValueError if it cannot fit.
        """
        current_image = image

        for attempt in range(self.MAX_RESIZE_ATTEMPTS + 1):
            inputs, formatted_text = self._process_sample(sample, current_image)
            input_ids, pixel_values, image_grid_thw, attention_mask, mm_token_type_ids = self._extract_inputs(inputs)

            if len(input_ids) <= self.max_seq_length:
                return input_ids, pixel_values, image_grid_thw, attention_mask, mm_token_type_ids, formatted_text

            # Only resize if we have an image
            if current_image is not None and attempt < self.MAX_RESIZE_ATTEMPTS:
                # Downscale image by 50% to reduce vision tokens
                w, h = current_image.size
                current_image = current_image.resize(
                    (max(w // 2, 28), max(h // 2, 28)),
                    Image.LANCZOS
                )
            else:
                # Text-only or no more resize attempts
                break

        # Still too long after max attempts — skip this sample
        raise ValueError(
            f"Sequence length {len(input_ids)} exceeds max_seq_length "
            f"{self.max_seq_length} even after {self.MAX_RESIZE_ATTEMPTS} "
            f"{'image resizes' if image is not None else 'attempts'}"
        )
    
    def __getitem__(self, idx) -> Dict[str, Any]:
        sample = self.samples[idx]

        try:
            if 'conversations' not in sample:
                raise ValueError(f"Sample missing 'conversations' field: {sample.keys()}")

            if not sample['conversations'] or len(sample['conversations']) == 0:
                raise ValueError("Sample has empty conversations")

            # Load image if present, otherwise process as text-only
            image = None
            if 'image' in sample and sample['image']:
                image = self._load_image(sample['image'])

            input_ids, pixel_values, image_grid_thw, attention_mask, mm_token_type_ids, formatted_text = \
                self._fit_to_seq_length(sample, image)

            # Create labels
            labels = input_ids.clone()

            # Mask instruction part (only train on assistant responses)
            if not self.is_test:
                labels = self._mask_instruction_tokens(
                    labels,
                    sample['conversations'],
                    formatted_text
                )

            result = {
                'input_ids': input_ids,
                'labels': labels,
                'attention_mask': attention_mask
            }

            # Add vision-related fields only if present
            if pixel_values is not None:
                result['pixel_values'] = pixel_values

            if image_grid_thw is not None:
                result['image_grid_thw'] = image_grid_thw

            if mm_token_type_ids is not None:
                result['mm_token_type_ids'] = mm_token_type_ids

            return result
            
        except Exception as e:
            print(f"\nError processing sample {idx}: {e}")
            dummy_input_ids = torch.zeros(10, dtype=torch.long)
            return {
                'pixel_values': torch.zeros(3, 224, 224),
                'input_ids': dummy_input_ids,
                'labels': torch.full_like(dummy_input_ids, -100),
                'attention_mask': torch.zeros_like(dummy_input_ids)
            }
    
    def _load_image(self, image_source: str) -> Image.Image:
        """
        Load image from path, URL, or base64.
        
        Args:
            image_source: Image path, URL, or base64 string
            
        Returns:
            PIL Image in RGB format
        """
        try:
            if image_source.startswith('http://') or image_source.startswith('https://'):
                # Load from URL
                response = requests.get(image_source, timeout=10)
                response.raise_for_status()
                image = Image.open(BytesIO(response.content))
            elif image_source.startswith('data:image'):
                # Load from base64
                image_data = image_source.split(',')[1]
                image = Image.open(BytesIO(base64.b64decode(image_data)))
            else:
                # Load from local path
                image_path = Path(image_source)
                if not image_path.is_absolute():
                    # Try relative to dataset directory
                    image_path = self.data_path.parent / image_source
                image = Image.open(image_path)
            
            return image.convert('RGB')
            
        except Exception as e:
            raise ValueError(f"Failed to load image from {image_source}: {e}")
    
    def _mask_instruction_tokens(
        self,
        labels: torch.Tensor,
        conversations: list,
        formatted_text: str
    ) -> torch.Tensor:
        """Train on the assistant responses only: every label is -100 except the tokens of each assistant turn, from
        after the adapter's response-start marker (Qwen chat format: "<|im_start|>assistant\\n") through its end marker
        ("<|im_end|>", so the model learns to stop). Every assistant turn of a multi-turn conversation is a target;
        user turns, the system prompt and the image tokens are not.

        An adapter without response markers keeps the earlier approximation (the first 60% of the tokens masked)."""
        markers = self._response_marker_ids()
        if markers is None:
            if not getattr(self, "_warned_heuristic", False):
                print("WARNING: adapter defines no response markers; masking the first 60% of each sample instead")
                self._warned_heuristic = True
            mask_until = int(len(labels) * 0.6)
            labels[:mask_until] = -100
            return labels
        start, end = markers
        ids = labels.tolist()
        masked = torch.full_like(labels, -100)
        i, n, found = 0, len(ids), False
        while i <= n - len(start):
            if ids[i:i + len(start)] == start:
                j = i + len(start)
                k = j
                while k < n and ids[k:k + len(end)] != end:
                    k += 1
                stop = min(k + len(end), n)          # include the end marker; a truncated turn runs to the end
                masked[j:stop] = labels[j:stop]
                found = True
                i = stop
            else:
                i += 1
        if not found and not getattr(self, "_warned_no_response", False):
            print("WARNING: a sample has no assistant response after tokenization (truncated?); it contributes no loss")
            self._warned_no_response = True
        return masked

    def _response_marker_ids(self):
        """(start ids, end ids) of an assistant turn from the adapter, tokenized once; None if it defines none."""
        if not hasattr(self, "_markers"):
            m = self.adapter.get_response_markers() if hasattr(self.adapter, "get_response_markers") else None
            self._markers = None if m is None else tuple(
                self.tokenizer.encode(t, add_special_tokens=False) for t in m)
        return self._markers

class VLMCPTDataset(VLMDataset):
    """
    Vision-language dataset for Continual Pre-Training.

    Same as VLMDataset but all text tokens are training targets (no instruction masking); image/video placeholder
    tokens are masked. Used when extending a VLM's knowledge with domain-specific image+text or text-only data.
    """

    _VISION_PLACEHOLDERS = ("<|image_pad|>", "<|video_pad|>", "<image>", "<video>")

    def _vision_placeholder_ids(self) -> torch.Tensor:
        if getattr(self, "_placeholder_ids", None) is None:
            tok = self.tokenizer
            unk = getattr(tok, "unk_token_id", None)
            ids = set()
            for t in self._VISION_PLACEHOLDERS:
                i = tok.convert_tokens_to_ids(t)
                if isinstance(i, int) and i >= 0 and i != unk:
                    ids.add(i)
            self._placeholder_ids = torch.tensor(sorted(ids), dtype=torch.long)
        return self._placeholder_ids

    def __getitem__(self, idx) -> Dict[str, Any]:
        sample = self.samples[idx]

        try:
            if 'conversations' not in sample:
                raise ValueError(f"Sample missing 'conversations' field: {sample.keys()}")

            if not sample['conversations'] or len(sample['conversations']) == 0:
                raise ValueError("Sample has empty conversations")

            # Load image if present, otherwise process as text-only
            image = None
            if 'image' in sample and sample['image']:
                image = self._load_image(sample['image'])

            input_ids, pixel_values, image_grid_thw, attention_mask, mm_token_type_ids, _ = \
                self._fit_to_seq_length(sample, image)

            # CPT: every text token is a training target. The image/video placeholder tokens are not: the model sees
            # vision features at those positions and was never trained to predict the next placeholder, so they
            # dominated the loss (11.1 at step 0 for Qwen3-VL-8B) and training mostly learned to emit placeholders.
            labels = input_ids.clone()
            labels[torch.isin(labels, self._vision_placeholder_ids())] = -100

            result = {
                'input_ids': input_ids,
                'labels': labels,
                'attention_mask': attention_mask
            }

            # Add vision-related fields only if present
            if pixel_values is not None:
                result['pixel_values'] = pixel_values

            if image_grid_thw is not None:
                result['image_grid_thw'] = image_grid_thw

            if mm_token_type_ids is not None:
                result['mm_token_type_ids'] = mm_token_type_ids

            return result

        except Exception as e:
            print(f"\nError processing sample {idx}: {e}")
            dummy_input_ids = torch.zeros(10, dtype=torch.long)
            return {
                'input_ids': dummy_input_ids,
                'labels': torch.full_like(dummy_input_ids, -100),
                'attention_mask': torch.zeros_like(dummy_input_ids)
            }



class VLMDataCollator:
    """Batch VLM samples of different lengths (per-device batch size > 1).

    The default collator stacked the per-sample tensors, which only works at batch size 1. Text tensors are right-padded
    (input_ids with the pad token, labels with -100, attention_mask and mm_token_type_ids with 0). Vision tensors follow
    the processor's batch layout: pixel_values of all images concatenated along the patch dimension and image_grid_thw
    stacked to [num_images, 3].
    """

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        pad = {"input_ids": self.pad_token_id, "labels": -100, "attention_mask": 0, "mm_token_type_ids": 0}
        batch = {}
        max_len = max(f["input_ids"].shape[-1] for f in features)
        for key, value in pad.items():
            if not all(key in f for f in features):
                continue
            rows = []
            for f in features:
                t = f[key].reshape(-1)
                rows.append(torch.cat([t, t.new_full((max_len - t.shape[0],), value)]))
            batch[key] = torch.stack(rows)
        with_images = [f for f in features if "image_grid_thw" in f and "pixel_values" in f]
        if with_images:
            pv = [f["pixel_values"] for f in with_images]
            pv = [p.reshape(-1, p.shape[-1]) if p.dim() > 2 else p for p in pv]
            batch["pixel_values"] = torch.cat(pv, dim=0)
            batch["image_grid_thw"] = torch.cat([f["image_grid_thw"].reshape(-1, 3) for f in with_images], dim=0)
        return batch
