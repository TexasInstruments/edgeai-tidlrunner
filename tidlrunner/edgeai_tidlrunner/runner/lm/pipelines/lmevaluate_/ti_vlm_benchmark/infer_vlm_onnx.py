#!/usr/bin/env python3
"""
VLM ONNX Runtime Inference Script
Simplified and optimized implementation for Vision-Language Model inference.

Supports SmolVLM2 and similar architectures where image embeddings replace
<image> tokens in the input sequence.

This implementation supports PyTorch-free inference on edge devices by using
a custom NumPy-only image processor when transformers processor is unavailable.
"""

import onnxruntime as ort
import numpy as np
from PIL import Image
import json
import argparse
import time
from pathlib import Path
from typing import Optional, Dict, List, Any, Tuple
import math

# Try to import transformers components (optional for edge deployment)
try:
    from transformers import AutoTokenizer, AutoProcessor
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    AutoTokenizer = None
    AutoProcessor = None


class Qwen2VLImageProcessorNumpy:
    """
    Lightweight NumPy-only image processor for Qwen2-VL / Qwen2.5-VL / Qwen3-VL models.

    Implements the same preprocessing as Qwen2VLImageProcessor without PyTorch/torchvision.

    Preprocessing steps:
    1. Convert to RGB
    2. Smart resize: scale image so H*W is within [min_pixels, max_pixels] and
       both H and W are multiples of (patch_size * merge_size)
    3. Rescale pixel values to [0, 1]
    4. Normalize with mean/std
    5. Extract patches: reshape to [num_patches, channels * temporal_patch_size * patch_h * patch_w]
    6. Compute image_grid_thw: [[temporal=1, H_grid, W_grid]]

    Output dict keys:
      - pixel_values:    [total_patches, flat_patch_dim]  float32
      - image_grid_thw:  [1, 3]                           int32
    """

    def __init__(self, config_path: Path):
        self.config_path = Path(config_path)
        self._load_config()

    def _load_config(self):
        cfg_path = self.config_path / "preprocessor_config.json"
        if cfg_path.exists():
            with open(cfg_path) as f:
                cfg = json.load(f)
        else:
            cfg = {}

        self.patch_size       = cfg.get("patch_size", 16)
        self.temporal_patch_size = cfg.get("temporal_patch_size", 2)
        self.merge_size       = cfg.get("merge_size", 2)
        self.min_pixels       = cfg.get("min_pixels", 3136)
        self.max_pixels       = cfg.get("max_pixels", 1003520)
        self.image_mean       = np.array(cfg.get("image_mean", [0.5, 0.5, 0.5]), dtype=np.float32)
        self.image_std        = np.array(cfg.get("image_std",  [0.5, 0.5, 0.5]), dtype=np.float32)
        self.rescale_factor   = cfg.get("rescale_factor", 1.0 / 255.0)
        self.do_convert_rgb   = cfg.get("do_convert_rgb", True)
        self.do_rescale       = cfg.get("do_rescale", True)
        self.do_normalize     = cfg.get("do_normalize", True)

        # Grid unit: each grid cell = patch_size * merge_size pixels
        self.grid_unit = self.patch_size * self.merge_size  # e.g. 16 * 2 = 32

    def _smart_resize(self, h: int, w: int) -> Tuple[int, int]:
        """
        Scale (h, w) so that:
          - h and w are multiples of grid_unit
          - h * w is within [min_pixels, max_pixels]
        Matches Qwen2VLImageProcessor.smart_resize logic.
        """
        grid_unit = self.grid_unit

        # Round up to nearest grid_unit
        h_grid = max(1, round(h / grid_unit))
        w_grid = max(1, round(w / grid_unit))

        # Scale to fit within pixel budget
        total = h_grid * w_grid * (grid_unit ** 2)
        if total > self.max_pixels:
            scale = math.sqrt(self.max_pixels / total)
            h_grid = max(1, int(h_grid * scale))
            w_grid = max(1, int(w_grid * scale))
        elif total < self.min_pixels:
            scale = math.sqrt(self.min_pixels / total)
            h_grid = max(1, math.ceil(h_grid * scale))
            w_grid = max(1, math.ceil(w_grid * scale))

        return h_grid * grid_unit, w_grid * grid_unit

    def _extract_patches(self, img_array: np.ndarray) -> Tuple[np.ndarray, int, int]:
        """
        Extract non-overlapping patches from image array [C, H, W].

        Returns:
            patches:  [num_patches, C * temporal_patch_size * patch_h * patch_w]
            h_grid:   number of patch rows
            w_grid:   number of patch cols
        """
        C, H, W = img_array.shape
        ph = self.patch_size
        pw = self.patch_size
        h_grid = H // ph
        w_grid = W // pw

        # Reshape to [h_grid, ph, w_grid, pw, C] then to patches
        # [C, H, W] → [C, h_grid, ph, w_grid, pw]
        x = img_array.reshape(C, h_grid, ph, w_grid, pw)
        # → [h_grid, w_grid, C, ph, pw]
        x = x.transpose(1, 3, 0, 2, 4)
        # → [h_grid * w_grid, C * ph * pw]
        x = x.reshape(h_grid * w_grid, C * ph * pw)

        # Duplicate along temporal dimension (temporal_patch_size=2 means duplicate frame)
        # pixel_values shape expected: [total_patches, C * temporal_patch_size * ph * pw]
        x = np.concatenate([x, x], axis=-1)  # duplicate channels for temporal dim

        return x, h_grid, w_grid

    def __call__(self, images, return_tensors: str = "np") -> Dict[str, np.ndarray]:
        if isinstance(images, Image.Image):
            images = [images]

        all_pixel_values = []
        all_grid_thw = []

        for image in images:
            if self.do_convert_rgb and image.mode != "RGB":
                image = image.convert("RGB")

            w, h = image.size
            new_h, new_w = self._smart_resize(h, w)
            image = image.resize((new_w, new_h), Image.BICUBIC)

            img_array = np.array(image, dtype=np.float32)  # [H, W, C]

            if self.do_rescale:
                img_array = img_array * self.rescale_factor
            if self.do_normalize:
                img_array = (img_array - self.image_mean) / self.image_std

            img_array = img_array.transpose(2, 0, 1)  # [C, H, W]

            patches, h_grid, w_grid = self._extract_patches(img_array)
            all_pixel_values.append(patches)
            # grid_thw: [T=1, H_grid, W_grid]
            all_grid_thw.append([1, h_grid, w_grid])

        pixel_values = np.concatenate(all_pixel_values, axis=0).astype(np.float32)
        image_grid_thw = np.array(all_grid_thw, dtype=np.int32)  # [num_images, 3]

        return {
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
        }


class SmolVLMImageProcessorNumpy:
    """
    Lightweight NumPy-only image processor for SmolVLM models.
    
    This processor implements the same preprocessing as SmolVLMImageProcessor
    but without PyTorch dependencies, making it suitable for edge deployment.
    
    Preprocessing steps:
    1. Convert to RGB
    2. Resize (longest edge to max_image_size)
    3. Image splitting into tiles (if enabled)
    4. Rescale (pixel values to [0, 1])
    5. Normalize (mean/std normalization)
    6. Pad to consistent size
    """
    
    def __init__(self, config_path: Path):
        """
        Initialize processor from preprocessor_config.json.
        
        Args:
            config_path: Path to model directory containing preprocessor_config.json
        """
        self.config_path = Path(config_path)
        self._load_config()
    
    def _load_config(self):
        """Load preprocessing configuration from JSON files."""
        # Load preprocessor_config.json
        preprocessor_config_path = self.config_path / "preprocessor_config.json"
        if preprocessor_config_path.exists():
            with open(preprocessor_config_path) as f:
                config = json.load(f)
            
            self.do_convert_rgb = config.get('do_convert_rgb', True)
            self.do_resize = config.get('do_resize', True)
            self.do_rescale = config.get('do_rescale', True)
            self.do_normalize = config.get('do_normalize', True)
            self.do_pad = config.get('do_pad', True)
            self.do_image_splitting = config.get('do_image_splitting', True)
            
            self.image_mean = np.array(config.get('image_mean', [0.5, 0.5, 0.5]), dtype=np.float32)
            self.image_std = np.array(config.get('image_std', [0.5, 0.5, 0.5]), dtype=np.float32)
            self.rescale_factor = config.get('rescale_factor', 1.0 / 255.0)
            
            # Size configuration
            max_image_size = config.get('max_image_size', {})
            self.max_image_size = max_image_size.get('longest_edge', 512)
            
            size = config.get('size', {})
            self.size = size.get('longest_edge', 2048)
            
            # Resample method (1 = LANCZOS in PIL)
            self.resample = config.get('resample', 1)
        else:
            # Defaults for SmolVLM2
            self.do_convert_rgb = True
            self.do_resize = True
            self.do_rescale = True
            self.do_normalize = True
            self.do_pad = True
            self.do_image_splitting = True
            self.image_mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
            self.image_std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
            self.rescale_factor = 1.0 / 255.0
            self.max_image_size = 512
            self.size = 2048
            self.resample = 1
        
        # Load vision config for patch size
        config_path = self.config_path / "config.json"
        if config_path.exists():
            with open(config_path) as f:
                model_config = json.load(f)
            vision_config = model_config.get('vision_config', {})
            self.patch_size = vision_config.get('patch_size', 16)
            self.image_size = vision_config.get('image_size', 512)
        else:
            self.patch_size = 16
            self.image_size = 512
    
    def _get_resample_filter(self):
        """Get PIL resample filter based on config."""
        # PIL resample constants
        resample_map = {
            0: Image.NEAREST,
            1: Image.LANCZOS,
            2: Image.BILINEAR,
            3: Image.BICUBIC,
        }
        return resample_map.get(self.resample, Image.LANCZOS)
    
    def _resize_image(self, image: Image.Image, target_size: int) -> Image.Image:
        """
        Resize image so longest edge equals target_size.
        
        Args:
            image: PIL Image
            target_size: Target size for longest edge
            
        Returns:
            Resized PIL Image
        """
        width, height = image.size
        
        if width >= height:
            new_width = target_size
            new_height = int(height * target_size / width)
        else:
            new_height = target_size
            new_width = int(width * target_size / height)
        
        # Ensure dimensions are at least 1
        new_width = max(1, new_width)
        new_height = max(1, new_height)
        
        return image.resize((new_width, new_height), self._get_resample_filter())
    
    def _pad_image(self, image: np.ndarray, target_h: int, target_w: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Pad image to target dimensions.
        
        Args:
            image: Image array [H, W, C]
            target_h: Target height
            target_w: Target width
            
        Returns:
            Tuple of (padded_image, attention_mask)
        """
        h, w, c = image.shape
        
        # Create padded image (pad with zeros)
        padded = np.zeros((target_h, target_w, c), dtype=image.dtype)
        padded[:h, :w, :] = image
        
        # Create attention mask (1 for valid pixels, 0 for padding)
        mask = np.zeros((target_h, target_w), dtype=bool)
        mask[:h, :w] = True
        
        return padded, mask
    
    def _split_image_into_tiles(self, image: Image.Image) -> List[Image.Image]:
        """
        Split image into tiles for SmolVLM2.
        
        SmolVLM2 uses a global view + local tiles approach:
        - 1 global thumbnail (resized to max_image_size)
        - Up to 16 local tiles (crops of the original at max_image_size)
        
        Args:
            image: PIL Image
            
        Returns:
            List of PIL Images (tiles)
        """
        width, height = image.size
        tile_size = self.max_image_size
        
        tiles = []
        
        # Global thumbnail (always first)
        global_tile = self._resize_image(image, tile_size)
        tiles.append(global_tile)
        
        # Calculate number of tiles needed
        # Only split if image is larger than tile_size
        if width > tile_size or height > tile_size:
            # Calculate grid dimensions
            cols = math.ceil(width / tile_size)
            rows = math.ceil(height / tile_size)
            
            # Limit to reasonable number of tiles (max 4x4 = 16)
            cols = min(cols, 4)
            rows = min(rows, 4)
            
            # Calculate actual tile dimensions
            tile_w = width // cols
            tile_h = height // rows
            
            for row in range(rows):
                for col in range(cols):
                    # Calculate crop coordinates
                    left = col * tile_w
                    top = row * tile_h
                    right = min(left + tile_w, width)
                    bottom = min(top + tile_h, height)
                    
                    # Crop and resize tile
                    tile = image.crop((left, top, right, bottom))
                    tile = self._resize_image(tile, tile_size)
                    tiles.append(tile)
        
        return tiles
    
    def _process_single_image(self, image: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
        """
        Process a single image (or tile).
        
        Args:
            image: PIL Image
            
        Returns:
            Tuple of (pixel_values, attention_mask)
        """
        # Convert to numpy array [H, W, C]
        img_array = np.array(image, dtype=np.float32)
        
        # Rescale to [0, 1]
        if self.do_rescale:
            img_array = img_array * self.rescale_factor
        
        # Normalize
        if self.do_normalize:
            img_array = (img_array - self.image_mean) / self.image_std
        
        # Pad to consistent size (patch_size aligned)
        h, w = img_array.shape[:2]
        target_h = math.ceil(h / self.patch_size) * self.patch_size
        target_w = math.ceil(w / self.patch_size) * self.patch_size
        
        # Ensure minimum size
        target_h = max(target_h, self.patch_size)
        target_w = max(target_w, self.patch_size)
        
        if self.do_pad and (h != target_h or w != target_w):
            img_array, mask = self._pad_image(img_array, target_h, target_w)
        else:
            mask = np.ones((h, w), dtype=bool)
        
        # Transpose to [C, H, W]
        img_array = np.transpose(img_array, (2, 0, 1))
        
        return img_array, mask
    
    def __call__(self, images: Image.Image, return_tensors: str = "np") -> Dict[str, np.ndarray]:
        """
        Process image(s) for model input.
        
        Args:
            images: PIL Image or list of PIL Images
            return_tensors: Output format ("np" for numpy)
            
        Returns:
            Dictionary with 'pixel_values' and optionally 'pixel_attention_mask'
        """
        # Handle single image
        if isinstance(images, Image.Image):
            images = [images]
        
        all_pixel_values = []
        all_masks = []
        
        for image in images:
            # Convert to RGB if needed
            if self.do_convert_rgb and image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Resize if needed (to size, not max_image_size)
            if self.do_resize:
                width, height = image.size
                if max(width, height) > self.size:
                    image = self._resize_image(image, self.size)
            
            # Split into tiles if enabled
            if self.do_image_splitting:
                tiles = self._split_image_into_tiles(image)
            else:
                # Just resize to max_image_size
                tiles = [self._resize_image(image, self.max_image_size)]
            
            # Process each tile
            tile_pixels = []
            tile_masks = []
            for tile in tiles:
                pixels, mask = self._process_single_image(tile)
                tile_pixels.append(pixels)
                tile_masks.append(mask)
            
            # Stack tiles: [num_tiles, C, H, W]
            tile_pixels = np.stack(tile_pixels, axis=0)
            tile_masks = np.stack(tile_masks, axis=0)
            
            all_pixel_values.append(tile_pixels)
            all_masks.append(tile_masks)
        
        # Stack batch: [B, num_tiles, C, H, W]
        pixel_values = np.stack(all_pixel_values, axis=0)
        attention_masks = np.stack(all_masks, axis=0)
        
        return {
            'pixel_values': pixel_values,
            'pixel_attention_mask': attention_masks
        }


class VLMInference:
    """Vision-Language Model inference using ONNX Runtime."""
    
    # Model component search patterns
    MODEL_COMPONENTS = {
        'vision_encoder': ['vision_encoder', 'vision', 'image_encoder', 'visual_encoder', 'vision_model'],
        'text_embeddings': ['embedding', 'text_embeddings', 'embed_tokens', 'embeddings', 'text_encoder', 'token_embeddings'],
        'decoder': ['decoder_model_merged', 'decoder', 'decoder_model', 'model', 'language_model', 'llm', 'text_decoder', 'model-fp8']
    }
    # Components that are optional (won't raise if not found)
    OPTIONAL_COMPONENTS = {'vision_encoder', 'text_embeddings'}
    
    # Quantization suffixes in priority order when --quant is not specified.
    # The empty string '' (no suffix = base/unquantized model) is tried FIRST so that
    # e.g. decoder_model_merged.onnx is preferred over decoder_model_merged_fp16.onnx
    # when the user has not explicitly requested a quantization format.
    QUANT_SUFFIXES = ['', 'fp32', 'fp16', 'fp8', 'int8', 'int4']
    
    def __init__(self, model_path: str, preferred_quant: Optional[str] = None,
                 verbose: bool = False, text_only: bool = False):
        """
        Initialize VLM inference.
        
        Args:
            model_path: Path to model directory containing ONNX files and config
            preferred_quant: Preferred quantization format (int4, int8, fp8, fp16, fp32)
            verbose: Enable verbose output
            text_only: Skip vision encoder loading (text + embedding decoder only)
        """
        self.model_path = Path(model_path)
        self.preferred_quant = preferred_quant
        self.verbose = verbose
        self.text_only = text_only
        self.rng = np.random.default_rng()
        
        # Load configuration
        self._load_config()
        
        # Load models
        self.models = self._load_models()
        
        # Load tokenizer and processor
        self._load_tokenizer_processor()
        
        # Determine decoder input requirements
        self._analyze_decoder_inputs()
        
        # Get image token ID
        self._setup_image_token()
    
    def _load_config(self):
        """Load model configuration from config files."""
        # Load genai_config.json (preferred) or fall back to config.json for decoder params
        genai_config_path = self.model_path / "genai_config.json"
        config_json_path = self.model_path / "config.json"

        if genai_config_path.exists():
            with open(genai_config_path) as f:
                genai_config = json.load(f)

            decoder_config = genai_config['model']['decoder']
            self.num_layers = decoder_config['num_hidden_layers']
            self.num_kv_heads = decoder_config['num_key_value_heads']
            self.head_size = decoder_config['head_size']
            self.hidden_size = decoder_config.get('hidden_size', 576)
            self.num_attention_heads = decoder_config.get('num_attention_heads', 9)
            self.vocab_size = genai_config['model'].get('vocab_size', 49280)
            self.context_length = genai_config['model'].get('context_length', 8192)
            self.pad_token_id = genai_config['model'].get('pad_token_id', 2)

            # Search/sampling defaults from config
            search_config = genai_config.get('search', {})
            self.default_temperature = search_config.get('temperature', 1.0)
            self.default_top_k = search_config.get('top_k', 50)
            self.default_top_p = search_config.get('top_p', 1.0)
            self.default_repetition_penalty = search_config.get('repetition_penalty', 1.0)
            self.default_max_length = search_config.get('max_length', 2048)

        elif config_json_path.exists():
            # Fall back to config.json — extract decoder params from text_config
            if self.verbose:
                print(f"genai_config.json not found; loading decoder params from config.json")
            with open(config_json_path) as f:
                base_config = json.load(f)

            text_config = base_config.get('text_config', base_config)

            self.num_layers = text_config.get('num_hidden_layers', 28)
            self.num_kv_heads = text_config.get('num_key_value_heads', 8)
            # head_size = hidden_size / num_attention_heads  (or head_dim if present)
            num_attn_heads = text_config.get('num_attention_heads', 16)
            hidden_size = text_config.get('hidden_size', 2048)
            self.head_size = text_config.get('head_dim', hidden_size // num_attn_heads)
            self.hidden_size = hidden_size
            self.num_attention_heads = num_attn_heads
            self.vocab_size = text_config.get('vocab_size', base_config.get('vocab_size', 32000))
            self.context_length = text_config.get('max_position_embeddings', 8192)
            self.pad_token_id = text_config.get('pad_token_id', base_config.get('pad_token_id', 0)) or 0

            # No search config in plain config.json — use sensible defaults
            self.default_temperature = 1.0
            self.default_top_k = 50
            self.default_top_p = 1.0
            self.default_repetition_penalty = 1.0
            self.default_max_length = 2048

        else:
            raise FileNotFoundError(
                f"Neither genai_config.json nor config.json found in {self.model_path}"
            )
        
        # Load config.json (for VLM-specific params)
        config_path = self.model_path / "config.json"
        if config_path.exists():
            with open(config_path) as f:
                config = json.load(f)
            
            # Model type and architecture
            self.model_type = config.get('model_type', 'unknown')
            self.architectures = config.get('architectures', [])
            
            # Image token ID (critical for VLM)
            self.image_token_id = config.get('image_token_id', 49190)
            
            # Vision config
            vision_config = config.get('vision_config', {})
            self.vision_hidden_size = vision_config.get('hidden_size', 768)
            self.image_size = vision_config.get('image_size', 512)
            self.patch_size = vision_config.get('patch_size', 16)
            
            # Scale factor for pixel shuffle
            self.scale_factor = config.get('scale_factor', 4)
            
            # Text config overrides (if present)
            text_config = config.get('text_config', {})
            if text_config:
                # These may override genai_config values
                self.hidden_size = text_config.get('hidden_size', self.hidden_size)
                self.num_attention_heads = text_config.get('num_attention_heads', self.num_attention_heads)
                self.num_kv_heads = text_config.get('num_key_value_heads', self.num_kv_heads)
                self.num_layers = text_config.get('num_hidden_layers', self.num_layers)
        else:
            # config.json absent — try to extract VLM params from genai_config.json vision section
            self.model_type = 'llm'
            self.architectures = []
            self.image_token_id = None
            self.vision_hidden_size = None
            self.image_size = None
            self.patch_size = None
            self.scale_factor = None

            if genai_config_path.exists():
                with open(genai_config_path) as f:
                    _gc = json.load(f)
                vision_section = _gc.get('model', {}).get('vision', {})
                if vision_section:
                    # genai_config.json has a vision section — this is a VLM export
                    self.model_type = _gc.get('model', {}).get('type', 'vlm')
                    self.image_token_id = _gc.get('model', {}).get('image_token_id', None)
                    self.vision_hidden_size = vision_section.get('hidden_size', None)
                    self.image_size = vision_section.get('image_size', None)
                    self.patch_size = vision_section.get('patch_size', None)
                    self.scale_factor = vision_section.get('spatial_merge_size', 2)
        
        # Load processor_config.json (for image_seq_len and processor_class)
        # Fall back to preprocessor_config.json if processor_config.json is absent
        # (Qwen-VL exports store processor_class in preprocessor_config.json)
        processor_config_path = self.model_path / "processor_config.json"
        preprocessor_config_path = self.model_path / "preprocessor_config.json"
        if processor_config_path.exists():
            with open(processor_config_path) as f:
                proc_config = json.load(f)
            self.image_seq_len = proc_config.get('image_seq_len', 64)
            self.processor_class = proc_config.get('processor_class', None)
        else:
            self.image_seq_len = 64  # Default
            self.processor_class = None

        # If processor_class still not found, try preprocessor_config.json
        if self.processor_class is None and preprocessor_config_path.exists():
            with open(preprocessor_config_path) as f:
                pre_config = json.load(f)
            self.processor_class = pre_config.get('processor_class', None)
            # Also check image_processor_type as a secondary indicator
            if self.processor_class is None:
                self.processor_class = pre_config.get('image_processor_type', None)
        
        if self.verbose:
            print(f"\nModel Configuration:")
            print(f"  Model type: {self.model_type}")
            print(f"  Architectures: {self.architectures}")
            print(f"  Hidden size: {self.hidden_size}")
            print(f"  Num layers: {self.num_layers}")
            print(f"  Num attention heads: {self.num_attention_heads}")
            print(f"  Num KV heads: {self.num_kv_heads}")
            print(f"  Head size: {self.head_size}")
            print(f"  Vocab size: {self.vocab_size}")
            print(f"  Context length: {self.context_length}")
            if self.image_token_id:
                print(f"  Image token ID: {self.image_token_id}")
                print(f"  Image seq len: {self.image_seq_len}")
                print(f"  Vision hidden size: {self.vision_hidden_size}")
                print(f"  Image size: {self.image_size}")
                print(f"  Patch size: {self.patch_size}")
            print()
    
    def _find_model_file(self, base_names: List[str]) -> Optional[Path]:
        """Find model file with flexible naming and quantization support."""
        quant_suffixes = list(self.QUANT_SUFFIXES)
        
        if self.preferred_quant:
            quant = self.preferred_quant.lower()
            if quant in quant_suffixes:
                quant_suffixes.remove(quant)
                quant_suffixes.insert(0, quant)
        
        variations = ['', '_model', '_merged', '.merged']
        
        for base_name in base_names:
            for variation in variations:
                for quant in quant_suffixes:
                    if quant:
                        patterns = [
                            f"{base_name}{variation}_{quant}.onnx",
                            f"{base_name}{variation}.{quant}.onnx",
                            f"{base_name}_{quant}{variation}.onnx",
                        ]
                    else:
                        patterns = [f"{base_name}{variation}.onnx"]
                    
                    for pattern in patterns:
                        fpath = self.model_path / pattern
                        if fpath.exists():
                            return fpath
        return None
    
    def _load_session(self, model_path: Path, component_name: str) -> ort.InferenceSession:
        """Load ONNX session with automatic provider fallback.

        Handles models with external data files (e.g. .onnx_data, .onnx_data_1, .onnx_data_2 …).
        ORT resolves external data locations relative to the model file's parent directory
        automatically when given an absolute path.
        
        Provider priority:
        1. CUDAExecutionProvider (if available)
        2. DmlExecutionProvider (if available)
        3. CPUExecutionProvider (always available as fallback)
        """
        sess_options = ort.SessionOptions()
        # sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC

        # Ensure model_path is absolute so ORT can resolve external data files
        # (e.g. decoder_model_merged.onnx_data, .onnx_data_1, .onnx_data_2 …)
        # that live alongside the .onnx file.
        model_path = Path(model_path).resolve()

        # Provider priority order: GPU providers first, CPU as fallback
        provider_configs = [
            (['CUDAExecutionProvider'], [{'device_id': 0}]),
            (['DmlExecutionProvider'], [{}]),
            (['CPUExecutionProvider'], [{}]),
        ]

        available = ort.get_available_providers()

        last_error = None
        for providers, options in provider_configs:
            if not all(p in available for p in providers):
                if self.verbose:
                    print(f"  {providers[0]} not available, skipping...")
                continue

            try:
                print(f"  Trying {providers[0]}...", end=' ')
                session = ort.InferenceSession(
                    str(model_path),
                    sess_options=sess_options,
                    providers=providers
                )
                session.get_inputs()  # Validate session
                print("✓")
                return session
            except Exception as e:
                last_error = e
                # Print full error in verbose mode, truncated otherwise
                if self.verbose:
                    print(f"✗\n    Error: {e}")
                else:
                    error_msg = str(e)[:120] + "..." if len(str(e)) > 120 else str(e)
                    print(f"✗ ({error_msg})")

        raise RuntimeError(
            f"Failed to load {component_name} with any provider.\n"
            f"Last error: {last_error}\n"
            f"Model path: {model_path}\n"
            f"Available providers: {', '.join(available)}\n"
            f"Tip: run with -v/--verbose for full error details, "
            f"or use --text-only to skip vision encoder."
        )
    
    def _get_quant_info(self, filename: str) -> str:
        """Extract quantization info from filename."""
        fname_lower = filename.lower()
        for quant in ['int4', 'int8', 'fp8', 'fp16']:
            if quant in fname_lower:
                return quant
        return 'fp32'
    
    def _load_models(self) -> Dict[str, Any]:
        """Load all model components."""
        models = {}
        
        print(f"\n{'='*60}")
        print(f"Loading models from: {self.model_path}")
        print(f"Available providers: {', '.join(ort.get_available_providers())}")
        if self.preferred_quant:
            print(f"Preferred quantization: {self.preferred_quant}")
        if self.text_only:
            print(f"Mode: text-only (vision encoder skipped)")
        print(f"{'='*60}\n")
        
        for component, base_names in self.MODEL_COMPONENTS.items():
            # Skip vision encoder in text-only mode
            if self.text_only and component == 'vision_encoder':
                print(f"  Skipping {component} (--text-only mode)")
                continue

            found_path = self._find_model_file(base_names)
            
            if found_path:
                quant_info = self._get_quant_info(found_path.name)
                print(f"Loading {component}: {found_path.name} [{quant_info}]")
                
                try:
                    session = self._load_session(found_path, component)
                    models[component] = session
                    models[f'{component}_quant'] = quant_info
                    
                    input_names = [inp.name for inp in session.get_inputs()]
                    models[f'{component}_inputs'] = input_names
                    print(f"  Required inputs: {', '.join(input_names)}")
                except Exception as e:
                    if component in self.OPTIONAL_COMPONENTS:
                        print(f"  Warning: Could not load {component}: {str(e)[:100]}")
                        print(f"  Continuing without {component}...")
                        continue
                    if 'ConvInteger' in str(e):
                        print("\n" + "="*60)
                        print("ERROR: Quantized vision model requires GPU support")
                        print("Solutions:")
                        print("1. Install GPU version: pip install onnxruntime-gpu")
                        print("2. Use non-quantized model: --quant fp16")
                        print("3. Skip vision: --text-only")
                        print("="*60 + "\n")
                    raise
            else:
                print(f"  {component}: Not found (optional)" if component in self.OPTIONAL_COMPONENTS
                      else f"✗ {component}: Not found")
        
        if 'decoder' not in models:
            raise FileNotFoundError(f"Decoder model not found in {self.model_path}")
        
        print(f"{'='*60}\n")
        return models
    
    def _load_tokenizer_processor(self):
        """
        Load tokenizer and processor with fallback for edge deployment.
        
        Strategy:
        - Tokenizer: Use transformers AutoTokenizer (works without PyTorch)
        - Processor: Try AutoProcessor first, fall back to custom NumPy processor
                     if PyTorch is not available (SmolVLMProcessor requires PyTorch)
        """
        self.processor = None
        self.tokenizer = None
        self._using_custom_processor = False
        
        # Load tokenizer - requires transformers
        if not HAS_TRANSFORMERS:
            raise RuntimeError(
                "transformers package is required for tokenization.\n"
                "Install with: pip install transformers"
            )
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        if self.verbose:
            print("Using transformers AutoTokenizer")
        
        # Load image processor for VLM models
        if 'vision_encoder' in self.models:
            # Determine which custom NumPy processor to use based on processor_class
            qwen_vl_classes = {
                "Qwen3VLProcessor", "Qwen2VLProcessor",
                "Qwen2_5_VLProcessor", "Qwen2VLImageProcessor",
            }
            proc_class = self.processor_class or ""
            is_qwen_vl = any(c in proc_class for c in qwen_vl_classes)

            # For Qwen-VL models: always use Qwen2VLImageProcessorNumpy.
            # AutoProcessor for Qwen3VL requires torchvision for video support and
            # when called images-only does not reliably produce image_grid_thw.
            # Our NumPy processor is a complete, correct replacement.
            if is_qwen_vl:
                if self.verbose:
                    print(f"Using Qwen2VLImageProcessorNumpy (processor_class={proc_class})")
                self.processor = Qwen2VLImageProcessorNumpy(self.model_path)
                self._using_custom_processor = True
            else:
                # For non-Qwen-VL models: try AutoProcessor first, fall back to SmolVLM
                try:
                    self.processor = AutoProcessor.from_pretrained(self.model_path)
                    if self.verbose:
                        print("Using transformers AutoProcessor")
                except Exception as e:
                    if self.verbose:
                        print(f"AutoProcessor failed: {e}")
                        print("Using SmolVLMImageProcessorNumpy...")
                    self.processor = SmolVLMImageProcessorNumpy(self.model_path)
                    self._using_custom_processor = True
    
    def _analyze_decoder_inputs(self):
        """Analyze decoder input requirements and output names dynamically from ONNX metadata."""
        decoder_inputs = self.models.get('decoder_inputs', [])
        self.requires_position_ids = 'position_ids' in decoder_inputs
        self.requires_attention_mask = 'attention_mask' in decoder_inputs
        self.uses_embeddings = 'inputs_embeds' in decoder_inputs

        decoder_session = self.models.get('decoder')

        # Detect position_ids shape from ONNX metadata
        # Standard: [batch, seq] (rank 2)
        # M-RoPE (Qwen3-VL): [3, batch, seq] (rank 3, sections-first)
        self.position_ids_rank = 2
        self.position_ids_sections_first = False  # True when shape is [3, batch, seq]
        if decoder_session and self.requires_position_ids:
            for inp in decoder_session.get_inputs():
                if inp.name == 'position_ids':
                    self.position_ids_rank = len(inp.shape)
                    # Sections-first when first dim is a fixed integer (3), not a symbolic string
                    if self.position_ids_rank == 3 and not isinstance(inp.shape[0], str):
                        self.position_ids_sections_first = True
                    break

        # Detect KV cache input/output name patterns from ONNX metadata
        # Input pattern:  past_key_values.{i}.key / past_key_values.{i}.value  (SmolVLM2)
        # Output pattern: present.{i}.key / present.{i}.value                  (Qwen3-VL)
        self.kv_input_key_pattern = "past_key_values.{i}.key"
        self.kv_input_value_pattern = "past_key_values.{i}.value"
        self.kv_output_key_pattern = "past_key_values.{i}.key"   # default: same as input
        self.kv_output_value_pattern = "past_key_values.{i}.value"

        if decoder_session:
            # Detect input KV pattern from first KV input found
            for inp in decoder_session.get_inputs():
                n = inp.name
                if '.key' in n and ('past' in n or 'present' in n or 'kv' in n.lower()):
                    # Extract pattern by replacing the layer index with {i}
                    import re
                    pattern = re.sub(r'\d+', '{i}', n, count=1)
                    self.kv_input_key_pattern = pattern
                    self.kv_input_value_pattern = pattern.replace('.key', '.value')
                    break

            # Detect output KV pattern from first KV output found
            for out in decoder_session.get_outputs():
                n = out.name
                if '.key' in n and ('past' in n or 'present' in n or 'kv' in n.lower()):
                    import re
                    pattern = re.sub(r'\d+', '{i}', n, count=1)
                    self.kv_output_key_pattern = pattern
                    self.kv_output_value_pattern = pattern.replace('.key', '.value')
                    break

        if self.verbose:
            print(f"Decoder input mode:")
            print(f"  - Uses embeddings: {self.uses_embeddings}")
            print(f"  - Requires position_ids: {self.requires_position_ids}")
            print(f"  - position_ids rank: {self.position_ids_rank}, sections_first: {self.position_ids_sections_first}")
            print(f"  - Requires attention_mask: {self.requires_attention_mask}")
            print(f"  - KV input pattern:  {self.kv_input_key_pattern}")
            print(f"  - KV output pattern: {self.kv_output_key_pattern}")
            print()
    
    def _setup_image_token(self):
        """Setup image token ID for embedding replacement."""
        # Try to get image token from tokenizer config
        self.image_token = getattr(self.tokenizer, 'image_token', '<image>')

        # Use image_token_id from config.json / genai_config.json if available (most reliable)
        if hasattr(self, 'image_token_id') and self.image_token_id is not None:
            # Already loaded from config
            pass
        elif hasattr(self.tokenizer, 'convert_tokens_to_ids'):
            # Try the tokenizer's image_token first
            tid = self.tokenizer.convert_tokens_to_ids(self.image_token)
            if tid is not None and tid != self.tokenizer.unk_token_id:
                self.image_token_id = tid
            else:
                # Try Qwen-VL specific image pad tokens in priority order
                for candidate in ['<|image_pad|>', '<|vision_pad|>', '<image>', '<img>']:
                    tid = self.tokenizer.convert_tokens_to_ids(candidate)
                    if tid is not None and tid != self.tokenizer.unk_token_id:
                        self.image_token = candidate
                        self.image_token_id = tid
                        break
                else:
                    # Final fallback
                    self.image_token_id = 49190
        else:
            self.image_token_id = 49190

        if self.verbose:
            print(f"Image token: '{self.image_token}' (ID: {self.image_token_id})")
    
    def _encode_image_from_processor_output(self, proc_out: Dict) -> np.ndarray:
        """
        Run the vision encoder using pixel_values (and other inputs) already
        prepared by the processor.  Used in Strategy A (joint processor call).

        Args:
            proc_out: Dict-like output from processor containing pixel_values
                      and any other vision encoder inputs (image_grid_thw, etc.)

        Returns:
            Image embeddings [1, num_tokens, hidden_size]
        """
        if 'vision_encoder' not in self.models:
            raise RuntimeError("Vision encoder not loaded")

        vision_session = self.models['vision_encoder']
        required_inputs = [inp.name for inp in vision_session.get_inputs()]

        if self.verbose:
            print(f"  Vision encoder required inputs: {required_inputs}")

        pixel_values = np.asarray(proc_out['pixel_values'], dtype=np.float32)
        vision_inputs = {"pixel_values": pixel_values}

        for key in required_inputs:
            if key == "pixel_values":
                continue
            if key in proc_out:
                val = proc_out[key]
                if hasattr(val, 'numpy'):
                    val = val.numpy()
                vision_inputs[key] = np.asarray(val)
            else:
                if self.verbose:
                    print(f"  Warning: required vision input '{key}' not in processor output")

        start_time = time.time()
        outputs_raw = vision_session.run(None, vision_inputs)
        image_embeddings = outputs_raw[0]

        if self.verbose:
            print(f"  Vision encoding time: {time.time() - start_time:.3f}s")
            print(f"  Vision encoder raw output shape: {image_embeddings.shape}")

        # Ensure 3D [1, num_tokens, hidden]
        if len(image_embeddings.shape) == 2:
            image_embeddings = image_embeddings[np.newaxis, ...]

        if self.verbose:
            print(f"  Image embeddings shape: {image_embeddings.shape}")

        return image_embeddings

    def encode_image(self, image_path: str) -> np.ndarray:
        """
        Encode image to embeddings.
        
        Args:
            image_path: Path to input image
            
        Returns:
            Image embeddings array [batch, num_tokens, hidden_size]
        """
        if 'vision_encoder' not in self.models:
            raise RuntimeError("Vision encoder not loaded")
        
        if self.verbose:
            print("Processing image...")
        image = Image.open(image_path).convert('RGB')

        # Some processors (e.g. Qwen3-VL) require a `text` argument alongside `images`
        # to produce image_grid_thw and other required vision encoder inputs.
        # Strategy: try images-only first; if it fails OR if image_grid_thw is missing
        # from the result (Qwen3-VL case), retry with a placeholder text.
        if self._using_custom_processor:
            image_inputs = self.processor(images=image, return_tensors="np")
        else:
            image_inputs = None
            try:
                image_inputs = self.processor(images=image, return_tensors="np")
            except (TypeError, ValueError):
                pass

            # Check if required vision encoder inputs are present in processor output
            vision_session = self.models['vision_encoder']
            required_inputs = [inp.name for inp in vision_session.get_inputs()]
            missing = [k for k in required_inputs if k != 'pixel_values' and
                       (image_inputs is None or k not in image_inputs)]

            if missing:
                # Processor requires text to produce extra inputs (e.g. image_grid_thw)
                if self.verbose:
                    print(f"  Processor missing required inputs {missing}; retrying with placeholder text")
                # Use a minimal chat-template formatted text with image placeholder
                placeholder_text = "<|vision_start|><|image_pad|><|vision_end|>"
                try:
                    image_inputs = self.processor(
                        text=[placeholder_text], images=[image], return_tensors="np"
                    )
                except Exception:
                    image_inputs = self.processor(
                        text=["<image>"], images=[image], return_tensors="np"
                    )

        pixel_values = image_inputs['pixel_values'].astype(np.float32)

        if self.verbose:
            print(f"  Processor output shape: {pixel_values.shape}")

        # Cache image_grid_thw on self so generate() can use it for M-RoPE position IDs
        self._last_image_grid_thw = image_inputs.get('image_grid_thw', None)

        # Determine which inputs the vision encoder actually needs
        vision_session = self.models['vision_encoder']
        required_inputs = [inp.name for inp in vision_session.get_inputs()]

        if self.verbose:
            print(f"  Vision encoder required inputs: {required_inputs}")

        # Start with pixel_values (always required)
        vision_inputs = {"pixel_values": pixel_values}

        # Build a map from input name → expected numpy dtype from ONNX metadata
        ort_to_np = {
            'tensor(float)': np.float32, 'tensor(float16)': np.float16,
            'tensor(int64)': np.int64,   'tensor(int32)': np.int32,
            'tensor(int8)': np.int8,     'tensor(bool)': bool,
        }
        input_dtypes = {
            inp.name: ort_to_np.get(inp.type, None)
            for inp in vision_session.get_inputs()
        }

        # Forward any additional processor outputs that the vision encoder requires
        # (e.g. image_grid_thw for Qwen3-VL, pixel_attention_mask for SmolVLM2, etc.)
        for key in required_inputs:
            if key == "pixel_values":
                continue  # already added
            if key in image_inputs:
                val = image_inputs[key]
                # Convert to numpy if needed
                if hasattr(val, 'numpy'):
                    val = val.numpy()
                val = np.asarray(val)
                # Cast to the dtype the vision encoder expects
                expected_dtype = input_dtypes.get(key)
                if expected_dtype is not None and val.dtype != expected_dtype:
                    val = val.astype(expected_dtype)
                vision_inputs[key] = val
            elif key == 'pixel_attention_mask':
                # Generate fallback attention mask when not provided by processor
                if len(pixel_values.shape) == 5:  # [B, num_images, C, H, W]
                    mask_shape = (pixel_values.shape[0], pixel_values.shape[1],
                                  pixel_values.shape[3], pixel_values.shape[4])
                else:  # [B, C, H, W]
                    mask_shape = (pixel_values.shape[0], pixel_values.shape[2], pixel_values.shape[3])
                vision_inputs[key] = np.ones(mask_shape, dtype=bool)
            else:
                if self.verbose:
                    print(f"  Warning: required vision input '{key}' not found in processor output")
        
        # Run vision encoder
        start_time = time.time()
        vision_output_names = [o.name for o in vision_session.get_outputs()]
        outputs_raw = vision_session.run(None, vision_inputs)
        # Build name→value dict for clarity
        vision_outputs = dict(zip(vision_output_names, outputs_raw))

        # Pick the primary embedding output (first output, regardless of name)
        image_embeddings = outputs_raw[0]

        if self.verbose:
            print(f"  Vision encoder outputs: {vision_output_names}")
            print(f"  Vision encoder raw output shape: {image_embeddings.shape}")

        # Handle multi-image/tile output reshaping
        # SmolVLM2: pixel_values is [B, num_tiles, C, H, W] → output [num_tiles, tokens, hidden]
        if len(pixel_values.shape) == 5:  # [B, num_images, C, H, W]
            batch_size, num_images = pixel_values.shape[:2]
            if self.verbose:
                print(f"  Multi-image/tile input: {num_images} tiles")

            if len(image_embeddings.shape) == 3:
                # [num_images, tokens_per_image, hidden] -> [batch, total_tokens, hidden]
                tokens_per_image = image_embeddings.shape[1]
                hidden_size = image_embeddings.shape[2]
                image_embeddings = image_embeddings.reshape(batch_size, num_images * tokens_per_image, hidden_size)

        # Ensure 3D output [batch, num_tokens, hidden]
        if len(image_embeddings.shape) == 2:
            # Flat [num_features, hidden] (e.g. Qwen3-VL) → [1, num_features, hidden]
            image_embeddings = image_embeddings[np.newaxis, ...]

        if self.verbose:
            print(f"  Vision encoding time: {time.time() - start_time:.3f}s")
            print(f"  Image embeddings shape: {image_embeddings.shape}")

        return image_embeddings
    
    def encode_text(self, input_ids: np.ndarray) -> np.ndarray:
        """Convert token IDs to embeddings."""
        if 'text_embeddings' not in self.models:
            raise RuntimeError("Text embeddings model not loaded")
        
        outputs = self.models['text_embeddings'].run(None, {"input_ids": input_ids})
        embeds = outputs[0]

        if self.verbose:
            # Sanity check: embeddings should not be all zeros
            norm = float(np.linalg.norm(embeds))
            mean = float(np.mean(np.abs(embeds)))
            print(f"  Embedding sanity: shape={embeds.shape}, L2_norm={norm:.4f}, mean_abs={mean:.6f}")
            if norm < 1e-6:
                print("  WARNING: Embeddings are near-zero! Embedding model may have empty weights.")

        return embeds
    
    def _format_prompt(self, prompt: str, has_image: bool) -> str:
        """
        Format prompt using the tokenizer's chat template when available,
        falling back to model-specific hardcoded formats.

        Qwen3-VL / Qwen2.5-VL use the standard Qwen chat template:
            <|im_start|>system\nYou are a helpful assistant.<|im_end|>
            <|im_start|>user\n{prompt}<|im_end|>
            <|im_start|>assistant\n

        SmolVLM2 uses:
            <|im_start|>User:<image>prompt<end_of_utterance>\nAssistant:
        """
        # Prefer the tokenizer's built-in chat template (works for Qwen3-VL, Qwen2.5-VL, etc.)
        if hasattr(self.tokenizer, 'apply_chat_template') and self.tokenizer.chat_template is not None:
            if has_image:
                messages = [{'role': 'user', 'content': [
                    {'type': 'image'},
                    {'type': 'text', 'text': prompt},
                ]}]
            else:
                messages = [{'role': 'user', 'content': prompt}]
            try:
                # Try with enable_thinking=False first (Qwen3 models support this to
                # disable chain-of-thought and get direct answers)
                try:
                    formatted = self.tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True,
                        enable_thinking=False
                    )
                    if self.verbose:
                        print(f"  Using chat template with enable_thinking=False")
                    return formatted
                except TypeError:
                    # Tokenizer doesn't support enable_thinking (Qwen2.5-VL, SmolVLM2, etc.)
                    pass
                return self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception as e:
                if self.verbose:
                    print(f"  apply_chat_template failed: {e}, falling back to hardcoded format")

        # Fallback: SmolVLM2 hardcoded format
        if has_image:
            return f"<|im_start|>User:<image>\n{prompt}<end_of_utterance>\nAssistant:"
        else:
            return f"<|im_start|>User: {prompt}<end_of_utterance>\nAssistant:"
    
    def _merge_embeddings(self, input_ids: np.ndarray, text_embeddings: np.ndarray,
                          image_embeddings: np.ndarray) -> Tuple[np.ndarray, int]:
        """
        Replace image placeholder token embeddings with actual image embeddings.

        Handles two cases:
        - Single placeholder token (SmolVLM2 <image>): replace 1 token with N embeddings
        - Multiple consecutive pad tokens (Qwen3-VL <|image_pad|>×N): replace N tokens
          with N vision features (1:1 mapping, already the right count from the processor)

        Args:
            input_ids: Token IDs [1, seq_len]
            text_embeddings: Text embeddings [1, seq_len, hidden_size]
            image_embeddings: Image embeddings [1, num_image_tokens, hidden_size]

        Returns:
            merged_embeddings: Combined embeddings with image tokens replaced
            num_image_tokens: Number of image tokens inserted
        """
        input_ids_flat = input_ids[0]
        image_positions = np.where(input_ids_flat == self.image_token_id)[0]

        if len(image_positions) == 0:
            if self.verbose:
                print("Warning: No image token found in input, concatenating at start")
            merged = np.concatenate([image_embeddings, text_embeddings], axis=1)
            return merged, image_embeddings.shape[1]

        num_image_tokens = image_embeddings.shape[1]

        if len(image_positions) > 1:
            # Multiple pad tokens (Qwen3-VL style): replace the entire contiguous run
            first_pos = int(image_positions[0])
            last_pos  = int(image_positions[-1])
            num_pad_tokens = last_pos - first_pos + 1

            if self.verbose:
                print(f"  Replacing {num_pad_tokens} image pad tokens "
                      f"[{first_pos}:{last_pos+1}] with {num_image_tokens} vision features")

            before_image = text_embeddings[:, :first_pos, :]
            after_image  = text_embeddings[:, last_pos + 1:, :]
        else:
            # Single placeholder token (SmolVLM2 style)
            image_pos = int(image_positions[0])
            if self.verbose:
                print(f"  Replacing <image> token at position {image_pos} "
                      f"with {num_image_tokens} image tokens")
            before_image = text_embeddings[:, :image_pos, :]
            after_image  = text_embeddings[:, image_pos + 1:, :]

        merged = np.concatenate([before_image, image_embeddings, after_image], axis=1)
        return merged, num_image_tokens
    
    @staticmethod
    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        """Numerically stable softmax."""
        x = x - np.max(x)
        exp_x = np.exp(x)
        return exp_x / exp_x.sum()

    def _sample_token(self, logits: np.ndarray, generated: List[int],
                      temperature: float, top_k: int, top_p: float,
                      repetition_penalty: float, min_p: float = 0.05) -> int:
        """
        Sample next token with improved quality:
          - Greedy decoding when temperature=0
          - Repetition penalty (frequency-weighted)
          - Temperature scaling
          - Top-k filtering
          - Top-p (nucleus) filtering on the full sorted distribution
          - Min-p filtering (removes tokens with prob < min_p * max_prob)
        """
        logits = logits.astype(np.float64)  # use float64 for numerical stability

        # ── 1. Repetition penalty (frequency-weighted) ────────────────────
        # Penalise tokens proportional to how often they've appeared.
        # Positive logits are divided; negative logits are multiplied.
        if repetition_penalty != 1.0 and generated:
            token_counts: dict = {}
            for t in generated:
                token_counts[t] = token_counts.get(t, 0) + 1
            for token, count in token_counts.items():
                penalty = repetition_penalty ** count  # scale by frequency
                if logits[token] < 0:
                    logits[token] *= penalty
                else:
                    logits[token] /= penalty

        # ── 2. Greedy decoding ────────────────────────────────────────────
        if temperature == 0.0:
            return int(np.argmax(logits))

        # ── 3. Temperature scaling ────────────────────────────────────────
        logits = logits / max(temperature, 1e-8)

        # ── 4. Top-k filtering ────────────────────────────────────────────
        if 0 < top_k < len(logits):
            # Zero out all logits below the k-th largest
            kth_val = np.partition(logits, -top_k)[-top_k]
            logits = np.where(logits >= kth_val, logits, -np.inf)

        # ── 5. Convert to probabilities ───────────────────────────────────
        # Sort descending for top-p and min-p
        sorted_idx = np.argsort(logits)[::-1]
        sorted_logits = logits[sorted_idx]
        # Mask -inf entries before softmax
        valid_mask = sorted_logits > -np.inf
        if not valid_mask.any():
            return int(np.argmax(logits))  # fallback: all filtered, pick best

        probs = np.zeros_like(sorted_logits)
        probs[valid_mask] = self._softmax(sorted_logits[valid_mask].astype(np.float64))

        # ── 6. Top-p (nucleus) filtering ─────────────────────────────────
        if top_p < 1.0:
            cumsum = np.cumsum(probs)
            # Keep tokens up to and including the one that pushes cumsum past top_p
            cutoff = int(np.searchsorted(cumsum, top_p)) + 1
            cutoff = min(cutoff, len(probs))
            probs[cutoff:] = 0.0

        # ── 7. Min-p filtering ────────────────────────────────────────────
        # Remove tokens whose probability is below min_p * max_prob.
        # min_p=0.05 is a good default — removes long-tail noise without
        # being as aggressive as top-p.  Set min_p=0.0 to disable.
        if min_p > 0.0 and probs[0] > 0:
            threshold = min_p * probs[0]
            probs = np.where(probs >= threshold, probs, 0.0)

        # ── 8. Renormalise and sample ─────────────────────────────────────
        total = probs.sum()
        if total <= 0:
            # All filtered — fall back to greedy
            return int(sorted_idx[0])

        probs = probs / total
        chosen_rank = self.rng.choice(len(probs), p=probs)
        return int(sorted_idx[chosen_rank])
    
    def _build_decoder_inputs(self, curr_ids: Optional[np.ndarray],
                               curr_embeddings: Optional[np.ndarray],
                               attention_mask: Optional[np.ndarray],
                               position_ids: Optional[np.ndarray],
                               past_kvs: Optional[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        """Build decoder input dictionary."""
        inputs = {}
        decoder_inputs = self.models.get('decoder_inputs', [])
        
        # Primary input - prefer embeddings if available
        if 'inputs_embeds' in decoder_inputs and curr_embeddings is not None:
            inputs['inputs_embeds'] = curr_embeddings
        elif 'input_ids' in decoder_inputs and curr_ids is not None:
            inputs['input_ids'] = curr_ids
        
        # Attention mask
        if 'attention_mask' in decoder_inputs and attention_mask is not None:
            inputs['attention_mask'] = attention_mask
        
        # Position IDs
        if 'position_ids' in decoder_inputs and position_ids is not None:
            inputs['position_ids'] = position_ids
        
        # KV cache — use dynamic input name pattern detected from ONNX metadata
        for i in range(self.num_layers):
            key_name = self.kv_input_key_pattern.replace('{i}', str(i))
            value_name = self.kv_input_value_pattern.replace('{i}', str(i))

            if key_name in decoder_inputs:
                if past_kvs and key_name in past_kvs:
                    inputs[key_name] = past_kvs[key_name]
                    inputs[value_name] = past_kvs[value_name]
                else:
                    empty = np.zeros((1, self.num_kv_heads, 0, self.head_size), dtype=np.float32)
                    inputs[key_name] = empty
                    inputs[value_name] = empty

        return inputs

    def _compute_mrope_position_ids(
        self,
        input_ids: np.ndarray,
        image_grid_thw: Optional[np.ndarray],
        spatial_merge_size: int = 2,
    ) -> np.ndarray:
        """
        Compute M-RoPE 3D position IDs for Qwen3-VL / Qwen2.5-VL.

        For text tokens: T=H=W=sequential_position (same as standard RoPE).
        For image tokens: T=0, H=row_in_grid, W=col_in_grid (2D spatial grid).

        The image tokens in input_ids are the <|image_pad|> run between
        <|vision_start|> and <|vision_end|>.  The chat template inserts exactly
        1 placeholder; we expand it to H_grid*W_grid positions here.

        Args:
            input_ids:         [1, seq_len] token IDs (text-only, 1 image_pad placeholder)
            image_grid_thw:    [num_images, 3] int32 — (T, H_grid, W_grid) per image
                               or None for text-only
            spatial_merge_size: merge factor (default 2)

        Returns:
            position_ids: [3, 1, total_seq_len]  (sections-first M-RoPE format)
        """
        ids_flat = input_ids[0]  # [seq_len]

        if image_grid_thw is None or self.image_token_id is None:
            # Text-only: all 3 dims = sequential
            seq_len = len(ids_flat)
            pos = np.arange(seq_len, dtype=np.int64)
            return np.stack([pos, pos, pos], axis=0)[:, np.newaxis, :]  # [3,1,seq_len]

        # Find the single <|image_pad|> placeholder position
        image_pad_positions = np.where(ids_flat == self.image_token_id)[0]
        if len(image_pad_positions) == 0:
            seq_len = len(ids_flat)
            pos = np.arange(seq_len, dtype=np.int64)
            return np.stack([pos, pos, pos], axis=0)[:, np.newaxis, :]

        # image_grid_thw[0] = [T, H_grid, W_grid] for the first (only) image
        T_grid = int(image_grid_thw[0, 0])
        H_grid = int(image_grid_thw[0, 1])
        W_grid = int(image_grid_thw[0, 2])
        num_image_tokens = T_grid * H_grid * W_grid  # total image tokens after merger

        # Build position IDs for the expanded sequence:
        # text_before | image_tokens (H*W) | text_after
        img_start = int(image_pad_positions[0])
        # text_before: positions 0..img_start-1
        n_before = img_start
        # text_after: positions after the placeholder
        n_after = len(ids_flat) - img_start - 1  # -1 for the single placeholder

        # Image token positions: T=0, H=row, W=col
        rows = np.repeat(np.arange(H_grid, dtype=np.int64), W_grid)  # [H*W]
        cols = np.tile(np.arange(W_grid, dtype=np.int64), H_grid)    # [H*W]
        t_img = np.zeros(num_image_tokens, dtype=np.int64)
        h_img = rows
        w_img = cols

        # Text positions: offset so they come after the image grid
        # max image position = max(H_grid-1, W_grid-1)
        text_offset = max(H_grid, W_grid)

        # Before-image text: 0..n_before-1
        t_before = np.arange(n_before, dtype=np.int64)
        h_before = t_before
        w_before = t_before

        # After-image text: text_offset..text_offset+n_after-1
        t_after = np.arange(text_offset, text_offset + n_after, dtype=np.int64)
        h_after = t_after
        w_after = t_after

        t_all = np.concatenate([t_before, t_img, t_after])
        h_all = np.concatenate([h_before, h_img, h_after])
        w_all = np.concatenate([w_before, w_img, w_after])

        position_ids = np.stack([t_all, h_all, w_all], axis=0)[:, np.newaxis, :]  # [3,1,total]
        return position_ids

    def generate(self, prompt: str, image_path: Optional[str] = None,
                 max_tokens: int = 512, temperature: float = 0.6,
                 top_k: int = 50, top_p: float = 0.95,
                 repetition_penalty: float = 1.1,
                 min_p: float = 0.05) -> str:
        """
        Generate text response.

        Args:
            prompt: Text prompt
            image_path: Optional path to input image
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0 = greedy)
            top_k: Top-k sampling parameter (0 = disabled)
            top_p: Top-p (nucleus) sampling parameter
            repetition_penalty: Repetition penalty (frequency-weighted)
            min_p: Min-p filtering threshold (0.0 = disabled, 0.05 = default)

        Returns:
            Generated text response
        """
        has_vision = 'vision_encoder' in self.models
        has_text_embed = 'text_embeddings' in self.models
        decoder_session = self.models['decoder']
        
        has_image = has_vision and image_path is not None

        # ── Tokenization + image preprocessing ──────────────────────────────
        # Two strategies depending on whether the processor can handle joint
        # text+image input (transformers AutoProcessor) or not (custom numpy).
        #
        # Strategy A — joint processor call (Qwen3-VL, etc.):
        #   Call processor(text=..., images=...) once.  The processor inserts
        #   the correct number of <|image_pad|> tokens into input_ids and
        #   returns pixel_values + image_grid_thw ready for the vision encoder.
        #
        # Strategy B — separate calls (SmolVLM2 / custom processor):
        #   Format prompt with _format_prompt, tokenize with tokenizer, then
        #   call encode_image separately.
        #
        image_embeddings = None
        vision_time = 0
        processor_image_inputs = None  # raw processor outputs (pixel_values etc.)

        if has_image and not self._using_custom_processor and self.processor is not None:
            # Strategy A: let the processor handle text+image jointly
            if self.verbose:
                print("Using joint processor call (text + image)...")
            image = Image.open(image_path).convert('RGB')

            # Build chat-template formatted text
            has_chat_template = hasattr(self.tokenizer, 'apply_chat_template')
            if has_chat_template:
                # Use a placeholder image entry so the chat template inserts
                # <|vision_start|><|image_pad|><|vision_end|> into the text.
                # The actual image pixels are passed separately to the processor.
                messages = [{'role': 'user', 'content': [
                    {'type': 'image'},
                    {'type': 'text', 'text': prompt}
                ]}]
                try:
                    formatted_text = self.tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                except Exception:
                    formatted_text = self._format_prompt(prompt, has_image=True)
            else:
                formatted_text = self._format_prompt(prompt, has_image=True)

            if self.verbose:
                print(f"Formatted prompt: {formatted_text[:120]}...")

            try:
                proc_out = self.processor(
                    text=[formatted_text], images=[image], return_tensors="np"
                )
            except (TypeError, ValueError):
                proc_out = self.processor(
                    text=[formatted_text], images=image, return_tensors="np"
                )

            input_ids = np.asarray(proc_out['input_ids'], dtype=np.int64)
            processor_image_inputs = proc_out  # keep for vision encoder

            if self.verbose:
                print(f"Input IDs shape (joint): {input_ids.shape}")

            # Run vision encoder using processor-provided pixel_values etc.
            vision_start = time.time()
            image_embeddings = self._encode_image_from_processor_output(proc_out)
            vision_time = time.time() - vision_start

        else:
            # Strategy B: separate image encoding + text tokenization
            if has_image:
                vision_start = time.time()
                image_embeddings = self.encode_image(image_path)
                vision_time = time.time() - vision_start
                # encode_image() stores image_grid_thw on self._last_image_grid_thw
                # so _compute_mrope_position_ids() can use it below

            formatted_prompt = self._format_prompt(prompt, has_image)
            if self.verbose:
                print(f"Formatted prompt: {formatted_prompt[:100]}...")

            text_inputs = self.tokenizer(formatted_prompt, return_tensors="np")
            input_ids = text_inputs["input_ids"].astype(np.int64)
            if self.verbose:
                print(f"Input IDs shape: {input_ids.shape}")
                print(f"Input IDs: {input_ids[0].tolist()}")
                print(f"Decoded tokens: {[self.tokenizer.decode([t]) for t in input_ids[0]]}")
        
        # Determine if using embeddings mode
        use_embeddings = has_text_embed or self.uses_embeddings
        
        # Get initial text embeddings
        initial_text_embeddings = None
        embed_time = 0
        if use_embeddings and has_text_embed:
            if self.verbose:
                print("Encoding text tokens to embeddings...")
            embed_start = time.time()
            initial_text_embeddings = self.encode_text(input_ids)
            embed_time = time.time() - embed_start
            if self.verbose:
                print(f"Text embedding time: {embed_time:.3f}s")
                print(f"Text embeddings shape: {initial_text_embeddings.shape}")
        
        # Merge image embeddings with text embeddings (replace image placeholder tokens)
        combined_embeddings = None
        effective_seq_len = input_ids.shape[1]

        if use_embeddings:
            if image_embeddings is not None and initial_text_embeddings is not None:
                combined_embeddings, num_img_tokens = self._merge_embeddings(
                    input_ids, initial_text_embeddings, image_embeddings
                )
                # Effective seq len = actual combined embedding length
                effective_seq_len = combined_embeddings.shape[1]
                if self.verbose:
                    print(f"Combined embeddings shape: {combined_embeddings.shape}")
            else:
                combined_embeddings = initial_text_embeddings
        
        # Prepare attention mask for first pass
        first_pass_mask = None
        if self.requires_attention_mask:
            if combined_embeddings is not None:
                first_pass_mask = np.ones((1, combined_embeddings.shape[1]), dtype=np.int64)
            else:
                first_pass_mask = np.ones((1, input_ids.shape[1]), dtype=np.int64)
        
        # Generation loop
        generated = []  # Only track generated tokens, not input
        past_kvs = None
        
        if image_path:
            print(f"\nImage: {image_path}")
        print(f"Prompt: {prompt}\n\nResponse: ", end='', flush=True)
        
        start_time = time.time()
        total_embed_time = 0
        
        for step in range(max_tokens):
            # Prepare inputs for current step
            if step == 0:
                # First pass with combined embeddings
                if use_embeddings and combined_embeddings is not None:
                    curr_embeddings = combined_embeddings
                    curr_ids = None
                    seq_len = curr_embeddings.shape[1]
                else:
                    curr_ids = input_ids
                    curr_embeddings = None
                    seq_len = curr_ids.shape[1]
                
                curr_mask = first_pass_mask
                if self.requires_position_ids:
                    if (self.position_ids_sections_first or self.position_ids_rank == 3) and has_image:
                        # M-RoPE with image: compute proper 3D position IDs
                        # image_grid_thw is stored by encode_image() on self._last_image_grid_thw
                        grid_thw = getattr(self, '_last_image_grid_thw', None)
                        position_ids = self._compute_mrope_position_ids(
                            input_ids, grid_thw,
                            spatial_merge_size=getattr(self, 'scale_factor', 2) or 2
                        )
                        if self.position_ids_rank == 3 and not self.position_ids_sections_first:
                            # batch-first: [1, 3, seq_len] → transpose from [3, 1, seq_len]
                            position_ids = position_ids.transpose(1, 0, 2)  # [1, 3, seq_len]
                    else:
                        pos = np.arange(seq_len, dtype=np.int64)
                        if self.position_ids_sections_first:
                            # M-RoPE sections-first: [3, batch, seq_len]
                            position_ids = np.stack([pos, pos, pos], axis=0)[:, np.newaxis, :]
                        elif self.position_ids_rank == 3:
                            # M-RoPE batch-first: [batch, 3, seq_len]
                            position_ids = np.stack([pos, pos, pos], axis=0)[np.newaxis, ...]
                        else:
                            position_ids = pos.reshape(1, -1)  # [1, seq_len]
                else:
                    position_ids = None
            else:
                # Subsequent passes - single token at a time
                new_token_id = np.array([[generated[-1]]], dtype=np.int64)

                if use_embeddings and has_text_embed:
                    embed_start = time.time()
                    curr_embeddings = self.encode_text(new_token_id)
                    total_embed_time += time.time() - embed_start
                    curr_ids = None
                else:
                    curr_ids = new_token_id
                    curr_embeddings = None

                # Look up past sequence length using the dynamic KV input key name
                past_kv_key0 = self.kv_input_key_pattern.replace('{i}', '0')
                past_len = past_kvs[past_kv_key0].shape[2]
                curr_mask = np.ones((1, past_len + 1), dtype=np.int64) if self.requires_attention_mask else None
                if self.requires_position_ids:
                    if self.position_ids_sections_first:
                        # M-RoPE sections-first: [3, batch=1, seq=1]
                        position_ids = np.full((3, 1, 1), past_len, dtype=np.int64)
                    elif self.position_ids_rank == 3:
                        # M-RoPE batch-first: [batch=1, 3, seq=1]
                        position_ids = np.full((1, 3, 1), past_len, dtype=np.int64)
                    else:
                        position_ids = np.array([[past_len]], dtype=np.int64)
                else:
                    position_ids = None
            
            # Build and run decoder
            inputs_dict = self._build_decoder_inputs(
                curr_ids, curr_embeddings, curr_mask, position_ids, past_kvs
            )

            if self.verbose and step == 0:
                print(f"\n  Decoder inputs (step 0):")
                for k, v in inputs_dict.items():
                    if hasattr(v, 'shape'):
                        print(f"    {k}: shape={v.shape}, dtype={v.dtype}")
                    else:
                        print(f"    {k}: {v}")

            outputs = decoder_session.run(None, inputs_dict)

            if self.verbose and step == 0:
                logits_0 = outputs[0][0, -1, :]
                top5_idx = np.argsort(logits_0)[-5:][::-1]
                top5_tokens = [(int(i), float(logits_0[i])) for i in top5_idx]
                print(f"  Top-5 logits at step 0: {top5_tokens}")
                print(f"  Top-5 decoded: {[self.tokenizer.decode([t]) for t, _ in top5_tokens]}")
            
            # Sample next token
            logits = outputs[0][0, -1, :].copy()
            next_token = self._sample_token(logits, generated, temperature, top_k, top_p, repetition_penalty, min_p)

            if self.verbose:
                token_text = self.tokenizer.decode([next_token])
                print(f"\n  [step={step} token_id={next_token} text={repr(token_text)}]", end='')

            # Check for EOS — eos_token_id may be a single int or a list
            eos_ids = self.tokenizer.eos_token_id
            if isinstance(eos_ids, int):
                eos_ids = [eos_ids]
            if eos_ids is None:
                eos_ids = []
            # Also include common Qwen EOS tokens
            eos_ids_set = set(eos_ids) | {151645, 151643}
            if next_token in eos_ids_set:
                if self.verbose:
                    print(f"\n  [EOS token {next_token} detected, stopping]")
                break

            generated.append(next_token)
            print(self.tokenizer.decode([next_token]), end='', flush=True)
            
            # Update KV cache — store under the INPUT key names so _build_decoder_inputs
            # can look them up correctly on the next step.
            # The decoder outputs KV under kv_output_key_pattern; we remap to kv_input_key_pattern.
            past_kvs = {}
            for i in range(self.num_layers):
                out_key = self.kv_output_key_pattern.replace('{i}', str(i))
                out_val = self.kv_output_value_pattern.replace('{i}', str(i))
                in_key  = self.kv_input_key_pattern.replace('{i}', str(i))
                in_val  = self.kv_input_value_pattern.replace('{i}', str(i))
                # Find output index by name
                out_names = [o.name for o in decoder_session.get_outputs()]
                if out_key in out_names:
                    past_kvs[in_key] = outputs[out_names.index(out_key)]
                    past_kvs[in_val] = outputs[out_names.index(out_val)]
                else:
                    # Fallback: positional (logits=0, then key/value pairs)
                    past_kvs[in_key] = outputs[1 + i * 2]
                    past_kvs[in_val] = outputs[2 + i * 2]
        
        # Print statistics
        elapsed = time.time() - start_time
        num_tokens = len(generated)
        
        print(f"\n\n{'='*60}")
        if has_vision and image_path:
            print(f"Vision encoding: {vision_time:.3f}s [{self.models.get('vision_encoder_quant', 'unknown')}]")
        if use_embeddings and has_text_embed and num_tokens > 0:
            print(f"Text embedding: {total_embed_time:.3f}s | Per token: {total_embed_time/num_tokens:.5f}s")
        if num_tokens > 0:
            print(f"Generation: {elapsed:.2f}s | Tokens: {num_tokens} | Speed: {num_tokens/elapsed:.2f} tok/s")
        print(f"{'='*60}")
        
        return self.tokenizer.decode(generated, skip_special_tokens=True)


def inspect_model_inputs(model_path: str):
    """Inspect model component inputs and outputs."""
    model_path = Path(model_path)
    
    print(f"\n{'='*60}")
    print(f"Model Input Inspection: {model_path}")
    print(f"{'='*60}\n")
    
    components = {
        'vision_encoder': ['vision_encoder', 'vision', 'image_encoder'],
        'text_embeddings': ['embedding', 'embed_tokens', 'text_embeddings', 'embeddings'],
        'decoder': ['decoder_model_merged', 'decoder_model', 'decoder', 'model', 'language_model']
    }
    
    for component_name, base_names in components.items():
        # Find model file
        found_path = None
        for base_name in base_names:
            # Try direct name first
            fpath = model_path / f"{base_name}.onnx"
            if fpath.exists():
                found_path = fpath
                break
            # Try with suffixes
            for suffix in ['_model', '_merged']:
                fpath = model_path / f"{base_name}{suffix}.onnx"
                if fpath.exists():
                    found_path = fpath
                    break
            if found_path:
                break
        
        if found_path:
            print(f"{component_name}: {found_path.name}")
            try:
                session = ort.InferenceSession(str(found_path.resolve()), providers=['CPUExecutionProvider'])
                
                print("  Inputs:")
                for inp in session.get_inputs():
                    print(f"    • {inp.name:30s} {inp.type:15s} {inp.shape}")
                
                print("  Outputs:")
                for out in session.get_outputs():
                    print(f"    • {out.name:30s} {out.type:15s} {out.shape}")
                print()
            except Exception as e:
                print(f"  Error loading: {e}\n")
        else:
            print(f"{component_name}: Not found\n")
    
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(
        description='VLM/LLM ONNX Inference',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Inspect model inputs/outputs
  python infer_vlm_onnx.py -m output/new/export --inspect-inputs

  # Full VLM inference (vision + embedding + decoder)
  python infer_vlm_onnx.py -m output/new/export -i image.jpg -p "Describe this image" -v

  # Text-only inference (embedding + decoder, no vision encoder)
  python infer_vlm_onnx.py -m output/new/export -p "What is the capital of France?" --text-only

  # Text-only with verbose output (shows full ORT errors if any)
  python infer_vlm_onnx.py -m output/new/export -p "Hello" --text-only -v

  # With specific quantization
  python infer_vlm_onnx.py -m output/new/export -i image.jpg -p "Question" --quant int8
        """
    )
    
    parser.add_argument('-m', '--model', required=True,
                        help='Path to model directory containing ONNX files')
    parser.add_argument('-i', '--image', default=None,
                        help='Path to input image (omit for text-only inference)')
    parser.add_argument('-p', '--prompt', default='Describe this image',
                        help='Text prompt')
    parser.add_argument('-mt', '--max-tokens', type=int, default=512,
                        help='Maximum tokens to generate')
    parser.add_argument('--temperature', type=float, default=0.3,
                        help='Sampling temperature')
    parser.add_argument('--top-k', type=int, default=50,
                        help='Top-k sampling')
    parser.add_argument('--top-p', type=float, default=0.95,
                        help='Top-p sampling')
    parser.add_argument('--repetition-penalty', type=float, default=1.2,
                        help='Repetition penalty (frequency-weighted, 1.0=disabled)')
    parser.add_argument('--min-p', type=float, default=0.05,
                        help='Min-p filtering threshold (0.0=disabled, removes low-prob tokens)')
    parser.add_argument('--quant', choices=['int4', 'int8', 'fp8', 'fp16', 'fp32'],
                        help='Preferred quantization format')
    parser.add_argument('--text-only', action='store_true',
                        help='Skip vision encoder — use embedding + decoder only (no image input)')
    parser.add_argument('--inspect-inputs', action='store_true',
                        help='Inspect model inputs/outputs and exit')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='Enable verbose output (shows full ORT errors)')
    
    args = parser.parse_args()
    
    if args.inspect_inputs:
        inspect_model_inputs(args.model)
    else:
        # If no image provided, implicitly use text-only mode
        text_only = args.text_only or (args.image is None)
        vlm = VLMInference(args.model, args.quant, args.verbose, text_only=text_only)
        vlm.generate(
            args.prompt, args.image, args.max_tokens,
            args.temperature, args.top_k, args.top_p,
            args.repetition_penalty, args.min_p
        )


if __name__ == "__main__":
    main()