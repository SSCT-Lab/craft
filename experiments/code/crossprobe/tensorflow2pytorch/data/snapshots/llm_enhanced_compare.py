#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 4: LLM-based TensorFlow ↔ PyTorch operator differential testing framework

Features:
- Load TF test cases and TF→PT mappings from JSON/CSV
- Execute TF and PT for each equivalent operator pair and compare results
- Use LLM to repair/mutate/skip test cases
- Support concurrent testing
- Save detailed results and batch logs

Usage:
    conda activate tf_env
    python tf_pt_test/llm_enhanced_compare.py \
        [--max-iterations 3] [--num-cases 5] [--workers 6] \
        [--start 1] [--end N] [--operators tf.nn.relu tf.math.abs]

Prerequisites:
    1. Run Step 1 extract_tf_apis.py
    2. Run Step 2 extract_tf_test_cases.py
    3. Run Step 3 extract_tf_pt_mapping.py
"""

import os
import sys
import json
import csv
import copy
import time
import re
import traceback
import argparse
import subprocess
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from datetime import datetime
from threading import Lock, RLock
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch
import tensorflow as tf

from openai import OpenAI

# Add project root to path.
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from component.doc.doc_crawler_factory import get_doc_content

# ==================== Constants ====================
DEFAULT_MODEL = "qwen-plus"
DEFAULT_KEY_PATH = "aliyun.key"
DEFAULT_MAX_ITERATIONS = 3
DEFAULT_NUM_CASES = 5
DEFAULT_WORKERS = 6
DEFAULT_EXECUTION_DEVICE = "auto"

# Data file paths.
DATA_DIR = os.path.join(ROOT_DIR, "tf_pt_test", "data")
DEFAULT_TEST_CASES_FILE = os.path.join(DATA_DIR, "tf_test_cases.json")
DEFAULT_MAPPING_FILE = os.path.join(DATA_DIR, "tf_pt_mapping_validated.csv")


class LLMEnhancedComparator:
    NO_EQUIVALENT_LABELS = {
        "",
        "no_equivalent_impl",
        "No corresponding implementation",
        "无对应实现",
        "鏃犲搴斿疄鐜?",
    }

    """LLM-based TensorFlow ↔ PyTorch differential testing framework."""

    def __init__(
        self,
        test_cases_file: str = DEFAULT_TEST_CASES_FILE,
        mapping_file: str = DEFAULT_MAPPING_FILE,
        key_path: str = DEFAULT_KEY_PATH,
        model: str = DEFAULT_MODEL,
        print_lock: Lock = None,
        llm_workers: int = DEFAULT_WORKERS,
        execution_device: str = DEFAULT_EXECUTION_DEVICE,
        result_dir: str = None,
    ):
        """
        Initialize the comparator.

        Args:
            test_cases_file: Test-case JSON file path (Step 2 output)
            mapping_file: TF→PT mapping CSV file path (Step 3 output)
            key_path: API key file path
            model: LLM model name
            print_lock: Print lock
            llm_workers: LLM concurrent workers
        """
        self.model = model
        self.print_lock = print_lock or Lock()
        self.llm_workers = max(1, int(llm_workers))
        self.execution_lock = RLock()
        self.stats_lock = Lock()
        self.random_seed = 42

        self._configure_execution_device(execution_device)
        self._safe_print(
            f"Execution backend: TensorFlow={self.tensorflow_device}, PyTorch={self.torch_device}"
        )

        # Initialize LLM client.
        api_key = self._load_api_key(key_path)
        self.llm_client = OpenAI(
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )

        # Load test cases.
        self.test_cases_data = self._load_test_cases(test_cases_file)
        self._safe_print(f"📋 Loaded test cases for {len(self.test_cases_data)} TF APIs")

        # Load TF→PT mapping.
        self.api_mapping = self._load_mapping(mapping_file)
        has_impl = sum(1 for v in self.api_mapping.values() if v not in self.NO_EQUIVALENT_LABELS)
        self._safe_print(f"📋 Loaded {len(self.api_mapping)} mappings ({has_impl} with implementations)")

        # Create result directory.
        if result_dir:
            self.result_dir = result_dir if os.path.isabs(result_dir) else os.path.join(ROOT_DIR, result_dir)
        else:
            log_dir_name = "tf_pt_log_gpu" if self.use_gpu else "tf_pt_log_1"
            self.result_dir = os.path.join(ROOT_DIR, "tf_pt_test", log_dir_name)
        os.makedirs(self.result_dir, exist_ok=True)
        self._safe_print(f"📁 Result directory: {self.result_dir}")

        # Fix random seeds.
        np.random.seed(self.random_seed)
        torch.manual_seed(self.random_seed)
        if self.use_gpu:
            torch.cuda.manual_seed_all(self.random_seed)
        tf.random.set_seed(self.random_seed)

    def _configure_execution_device(self, requested_device: str):
        """Configure TensorFlow and PyTorch to execute on the same backend."""
        requested = (requested_device or DEFAULT_EXECUTION_DEVICE).strip().lower()
        if requested == "auto":
            requested = "cuda:0" if tf.config.list_physical_devices("GPU") and torch.cuda.is_available() else "cpu"

        if requested.startswith("gpu"):
            suffix = requested.split(":", 1)[1] if ":" in requested else "0"
            requested = f"cuda:{suffix}"

        if requested.startswith("cuda"):
            gpus = tf.config.list_physical_devices("GPU")
            if not gpus:
                raise RuntimeError("TensorFlow GPU is not available; cannot run GPU workflow.")
            if not torch.cuda.is_available():
                raise RuntimeError("PyTorch CUDA is not available; cannot run GPU workflow.")
            device_index = int(requested.split(":", 1)[1]) if ":" in requested else 0
            if device_index >= len(gpus):
                raise RuntimeError(f"TensorFlow GPU index {device_index} is out of range; available GPUs: {len(gpus)}")
            for gpu in gpus:
                try:
                    tf.config.experimental.set_memory_growth(gpu, True)
                except Exception:
                    pass
            torch.cuda.set_device(device_index)
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.benchmark = False
                torch.backends.cudnn.deterministic = True
            self.use_gpu = True
            self.device_index = device_index
            self.execution_device = f"cuda:{device_index}"
            self.tensorflow_device = f"/GPU:{device_index}"
            self.torch_device = torch.device(self.execution_device)
        elif requested == "cpu":
            self.use_gpu = False
            self.device_index = None
            self.execution_device = "cpu"
            self.tensorflow_device = "/CPU:0"
            self.torch_device = torch.device("cpu")
        else:
            raise ValueError(f"Unsupported execution device: {requested_device}")

        if hasattr(torch, "set_default_device"):
            torch.set_default_device(self.torch_device)

    def _tf_tensor(self, data: Any) -> tf.Tensor:
        if isinstance(data, tf.Tensor):
            return data
        with tf.device(self.tensorflow_device):
            return tf.constant(data)

    def _torch_tensor(self, data: Any) -> torch.Tensor:
        if isinstance(data, torch.Tensor):
            return data.to(self.torch_device)
        return torch.tensor(data, device=self.torch_device)

    def _torch_from_numpy(self, data: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(data.copy()).to(self.torch_device)

    def runtime_metadata(self) -> Dict[str, Any]:
        cudnn_version = None
        try:
            cudnn_version = torch.backends.cudnn.version()
        except Exception:
            cudnn_version = None

        tf_build_info = {}
        try:
            tf_build_info = dict(tf.sysconfig.get_build_info())
        except Exception:
            tf_build_info = {}

        nvidia_driver = None
        if self.use_gpu:
            try:
                completed = subprocess.run(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if completed.returncode == 0:
                    nvidia_driver = completed.stdout.strip().splitlines()[0]
            except Exception:
                nvidia_driver = None

        return {
            "execution_device": self.execution_device,
            "tensorflow_device": self.tensorflow_device,
            "pytorch_device": str(self.torch_device),
            "use_gpu": self.use_gpu,
            "random_seed": self.random_seed,
            "nvidia_driver_version": nvidia_driver,
            "tensorflow_version": tf.__version__,
            "tensorflow_gpu_devices": [str(item) for item in tf.config.list_physical_devices("GPU")],
            "tensorflow_cuda_version": tf_build_info.get("cuda_version"),
            "tensorflow_cudnn_version": tf_build_info.get("cudnn_version"),
            "torch_version": torch.__version__,
            "torch_cuda_version": getattr(torch.version, "cuda", None),
            "torch_cudnn_version": cudnn_version,
            "torch_gpu_name": torch.cuda.get_device_name(self.device_index) if self.use_gpu else None,
            "torch_cuda_available": torch.cuda.is_available(),
        }

    def _safe_print(self, msg: str, end: str = "\n"):
        """Thread-safe print."""
        with self.print_lock:
            print(msg, end=end, flush=True)

    def _json_safe_value(self, value: Any) -> Any:
        """Convert runtime values to JSON-safe summaries without losing structure."""
        if isinstance(value, np.ndarray):
            return {"shape": list(value.shape), "dtype": str(value.dtype)}
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, tf.Tensor):
            return {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "framework": "tensorflow",
            }
        if isinstance(value, torch.Tensor):
            return {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "framework": "pytorch",
                "device": str(value.device),
            }
        if isinstance(value, torch.device):
            return str(value)
        if isinstance(value, torch.dtype):
            return str(value)
        if isinstance(value, dict):
            return {str(key): self._json_safe_value(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [self._json_safe_value(item) for item in value]
        if isinstance(value, datetime):
            return value.isoformat()
        try:
            json.dumps(value)
            return value
        except TypeError:
            return str(value)

    def _load_api_key(self, key_path: str = DEFAULT_KEY_PATH) -> str:
        """Load API key."""
        if not os.path.isabs(key_path):
            key_file = os.path.join(ROOT_DIR, key_path)
        else:
            key_file = key_path

        if os.path.exists(key_file):
            with open(key_file, 'r', encoding='utf-8') as f:
                api_key = f.read().strip()
            if api_key:
                return api_key

        api_key = os.getenv("DASHSCOPE_API_KEY")
        if api_key:
            return api_key

        self._safe_print("❌ API key not found")
        return ""

    def _load_test_cases(self, filepath: str) -> Dict[str, Any]:
        """Load test cases."""
        if not os.path.exists(filepath):
            self._safe_print(f"⚠️ Test cases file does not exist: {filepath}")
            return {}
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data.get("test_cases", {})

    def _load_mapping(self, filepath: str) -> Dict[str, str]:
        """Load TF→PT mapping table."""
        if not os.path.exists(filepath):
            self._safe_print(f"⚠️ Mapping file does not exist: {filepath}")
            return {}
        mapping = {}
        with open(filepath, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                tf_api = row.get("tensorflow-api", "").strip()
                pt_api = row.get("pytorch-api", "").strip()
                if tf_api and pt_api:
                    mapping[tf_api] = pt_api
        return mapping

    # ==================== API helpers ====================

    def is_class_based_api(self, api_name: str) -> bool:
        """Return True if the API is class-based."""
        parts = api_name.split(".")
        if len(parts) >= 2:
            last_part = parts[-1]
            if last_part and last_part[0].isupper():
                return True
        return False

    def get_operator_function(self, api_name: str, framework: str = "tf"):
        """Get the operator function object."""
        try:
            if framework == "torch" and api_name == "torch.transpose":
                def _transpose(input, perm=None, dim0=None, dim1=None):
                    if perm is not None:
                        return input.permute(tuple(perm))
                    if dim0 is None and dim1 is None:
                        if input.dim() <= 1:
                            return input
                        return input.permute(tuple(reversed(range(input.dim()))))
                    return torch.transpose(input, dim0, dim1)
                return _transpose
            if framework == "torch" and api_name == "torch.gather":
                def _gather(input=None, dim=0, index=None, params=None, indices=None, axis=None, **_):
                    source = params if params is not None else input
                    idx = indices if indices is not None else index
                    if axis is not None:
                        dim = axis
                    if source is None or idx is None:
                        raise TypeError("torch.gather wrapper requires params/input and indices/index")
                    dim = int(dim)
                    if dim < 0:
                        dim += source.dim()
                    idx = idx.to(device=source.device, dtype=torch.long)
                    flat_idx = idx.reshape(-1)
                    gathered = torch.index_select(source, dim, flat_idx)
                    out_shape = list(source.shape[:dim]) + list(idx.shape) + list(source.shape[dim + 1:])
                    return gathered.reshape(out_shape)
                return _gather

            if framework == "tf":
                module = tf
            elif framework == "torch":
                module = torch
            else:
                return None

            parts = api_name.split(".")
            # Skip framework prefix (tf. / torch.).
            start_idx = 1
            obj = module
            for part in parts[start_idx:]:
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            return None

    def convert_api_name(self, tf_api: str) -> Tuple[Optional[str], Optional[str], str]:
        """Find the corresponding PyTorch API for a TF API."""
        if tf_api in self.api_mapping:
            pt_api = self.api_mapping[tf_api]
            if pt_api and pt_api not in self.NO_EQUIVALENT_LABELS:
                return tf_api, pt_api, "mapping_table"
            else:
                return tf_api, None, "no_implementation"
        return tf_api, None, "not_found_in_mapping"

    # ==================== Data conversion ====================

    def generate_numpy_data(self, data: Any) -> np.ndarray:
        """
        Generate a numpy array from a description.

        Supported formats:
        - {"shape": [2, 3], "dtype": "float32"}
        - {"shape": [2, 3], "dtype": "float32", "range": [-1, 1]}
        - scalar value
        - list
        """
        if isinstance(data, dict):
            if "shape" in data:
                shape = data["shape"]
                dtype_str = str(data.get("dtype", "float32"))

                # Remove framework prefix.
                for prefix in ["torch.", "tf.", "np.", "numpy."]:
                    if dtype_str.startswith(prefix):
                        dtype_str = dtype_str[len(prefix):]

                # dtype mapping.
                dtype_map = {
                    "float32": np.float32, "float64": np.float64,
                    "float16": np.float16, "float": np.float32,
                    "int32": np.int32, "int64": np.int64,
                    "int16": np.int16, "int8": np.int8,
                    "uint8": np.uint8, "bool": np.bool_,
                    "complex64": np.complex64, "complex128": np.complex128,
                    "bfloat16": np.float32,  # numpy does not support bfloat16; use float32.
                }
                np_dtype = dtype_map.get(dtype_str, np.float32)

                shape = tuple(int(item) for item in shape)
                is_scalar = len(shape) == 0

                # Handle empty tensors.
                if any(s == 0 for s in shape):
                    return np.empty(shape, dtype=np_dtype)

                # Get data range.
                data_range = data.get("range", None)

                if np_dtype == np.bool_:
                    if is_scalar:
                        return np.array(np.random.choice([True, False]), dtype=np_dtype)
                    return np.random.choice([True, False], size=shape).astype(np.bool_)
                elif np.issubdtype(np_dtype, np.integer):
                    low = int(data_range[0]) if data_range else 0
                    high = int(data_range[1]) if data_range else 10
                    if is_scalar:
                        return np.array(np.random.randint(low, high), dtype=np_dtype)
                    return np.random.randint(low, high, size=shape).astype(np_dtype)
                elif np.issubdtype(np_dtype, np.complexfloating):
                    if is_scalar:
                        real = np.array(np.random.randn(), dtype=np.float32)
                        imag = np.array(np.random.randn(), dtype=np.float32)
                    else:
                        real = np.random.randn(*shape).astype(np.float32)
                        imag = np.random.randn(*shape).astype(np.float32)
                    return (real + 1j * imag).astype(np_dtype)
                else:
                    if data_range:
                        low, high = float(data_range[0]), float(data_range[1])
                        if is_scalar:
                            return np.array(np.random.uniform(low, high), dtype=np_dtype)
                        return np.random.uniform(low, high, size=shape).astype(np_dtype)
                    else:
                        if is_scalar:
                            return np.array(np.random.randn(), dtype=np_dtype)
                        return np.random.randn(*shape).astype(np_dtype)
            else:
                return np.array(list(data.values()))

        elif isinstance(data, (int, float)):
            return np.array(data)
        elif isinstance(data, list):
            return np.array(data)
        else:
            return np.array(data)

    def convert_to_tensor_tf(self, data: Any, numpy_data: np.ndarray = None) -> tf.Tensor:
        """Convert to TensorFlow tensor."""
        if numpy_data is not None:
            return self._tf_tensor(numpy_data)
        if isinstance(data, dict):
            np_data = self.generate_numpy_data(data)
            return self._tf_tensor(np_data)
        elif isinstance(data, (int, float)):
            return self._tf_tensor(data)
        elif isinstance(data, list):
            return self._tf_tensor(np.array(data))
        else:
            return self._tf_tensor(data)

    def convert_to_tensor_torch(self, data: Any, numpy_data: np.ndarray = None) -> torch.Tensor:
        """Convert to PyTorch tensor."""
        if numpy_data is not None:
            return self._torch_from_numpy(numpy_data)
        if isinstance(data, dict):
            np_data = self.generate_numpy_data(data)
            return self._torch_from_numpy(np_data)
        elif isinstance(data, (int, float)):
            return self._torch_tensor(data)
        elif isinstance(data, list):
            return self._torch_tensor(data)
        else:
            return self._torch_tensor(data)

    # ==================== Argument preparation ====================

    def should_skip_param(self, key: str, api_name: str, framework: str) -> bool:
        """Return True if a parameter should be skipped."""
        # Common skipped parameters.
        common_skip = ["description", "api", "_tf_api", "source_api"]
        if key in common_skip:
            return True

        # PyTorch-specific parameters (skip for TF→PT).
        torch_skip = [
            "layout", "requires_grad", "out", "memory_format", "pin_memory",
            "data_format", "name", "_tf_api", "source_api",
        ]
        if framework == "torch" and key in torch_skip:
            return True

        # TensorFlow-specific parameters (skip for PT→TF).
        tf_skip = ["name", "device", "requires_grad", "out", "memory_format", "pin_memory"]
        if framework == "tf" and key in tf_skip:
            return True

        return False

    def _normalize_padding_for_torch(self, padding: Any) -> Any:
        if isinstance(padding, str):
            token = padding.lower()
            if token == "valid":
                return 0
            if token == "same":
                return "same"
            return token

        if isinstance(padding, (list, tuple)):
            try:
                pairs = [list(item) for item in padding]
                if pairs and all(len(item) == 2 and item[0] == item[1] for item in pairs):
                    return tuple(int(item[0]) for item in pairs)
            except Exception:
                return padding

        return padding

    def _bounded_index_array(self, key: str, value: np.ndarray, test_case: Dict[str, Any]) -> np.ndarray:
        """Keep generated index tensors inside obvious API bounds to avoid CUDA asserts."""
        if not isinstance(value, np.ndarray) or not np.issubdtype(value.dtype, np.integer):
            return value

        api = str(test_case.get("_tf_api") or test_case.get("api") or "").lower()
        key_l = (key or "").lower()
        if key_l not in {"indices", "index", "segment_ids", "input"}:
            return value

        upper = None
        if "one_hot" in api and key_l in {"indices", "input"}:
            depth = test_case.get("depth", test_case.get("num_classes"))
            try:
                upper = int(depth)
            except Exception:
                upper = None
        elif "gather" in api and key_l in {"indices", "index"}:
            params = test_case.get("params", test_case.get("input"))
            params_shape = None
            if isinstance(params, np.ndarray):
                params_shape = params.shape
            elif isinstance(params, dict) and "shape" in params:
                params_shape = params.get("shape")
            try:
                axis = int(test_case.get("axis", test_case.get("dim", 0)))
                if params_shape:
                    if axis < 0:
                        axis += len(params_shape)
                    upper = int(params_shape[axis])
            except Exception:
                upper = None

        if upper is None or upper <= 0:
            return value
        return np.mod(np.abs(value), upper).astype(value.dtype, copy=False)

    def _strip_batch_channel_dims(self, value: Any, dims: int, data_format: str = "") -> Any:
        if not isinstance(value, (list, tuple)):
            return value
        items = list(value)
        if len(items) == dims:
            return tuple(int(item) for item in items) if dims > 1 else int(items[0])
        if dims == 1 and len(items) == 3:
            return int(items[1])
        if dims == 2 and len(items) == 4:
            return tuple(int(item) for item in (items[2:4] if data_format.upper() == "NCHW" else items[1:3]))
        if dims == 3 and len(items) == 5:
            return tuple(int(item) for item in (items[2:5] if data_format.upper() == "NCDHW" else items[1:4]))
        return tuple(int(item) for item in items)

    def _permute_array_for_torch(self, key: str, value: np.ndarray, api_name: str, test_case: Dict[str, Any]) -> np.ndarray:
        api = (api_name or "").lower()
        source_api = str(test_case.get("_tf_api") or test_case.get("source_api") or "").lower()
        data_format = str(test_case.get("data_format", "")).upper()
        tensor_key = (key or "").lower()

        if value.ndim == 3 and data_format == "NWC" and tensor_key in {"x", "input", "inputs", "value"}:
            return np.transpose(value, (0, 2, 1)).copy()
        if value.ndim == 4 and data_format == "NHWC" and tensor_key in {"x", "input", "inputs", "value"}:
            return np.transpose(value, (0, 3, 1, 2)).copy()
        if value.ndim == 5 and data_format == "NDHWC" and tensor_key in {"x", "input", "inputs", "value"}:
            return np.transpose(value, (0, 4, 1, 2, 3)).copy()

        if tensor_key in {"filters", "filter", "weight"}:
            if "depthwise_conv2d" in source_api and value.ndim == 4:
                k_h, k_w, in_channels, multiplier = value.shape
                return (
                    np.transpose(value, (2, 3, 0, 1))
                    .reshape(in_channels * multiplier, 1, k_h, k_w)
                    .copy()
                )
            if "conv_transpose1d" in api and value.ndim == 3:
                return np.transpose(value, (1, 2, 0)).copy()
            if "conv1d" in api and value.ndim == 3:
                return np.transpose(value, (2, 1, 0)).copy()
            if "conv_transpose2d" in api and value.ndim == 4:
                return np.transpose(value, (3, 2, 0, 1)).copy()
            if "conv2d" in api and value.ndim == 4:
                return np.transpose(value, (3, 2, 0, 1)).copy()
            if "conv_transpose3d" in api and value.ndim == 5:
                return np.transpose(value, (4, 3, 0, 1, 2)).copy()
            if "conv3d" in api and value.ndim == 5:
                return np.transpose(value, (4, 3, 0, 1, 2)).copy()

        return value

    def _normalize_torch_kwargs(self, pytorch_api: str, test_case: Dict[str, Any], kwargs: Dict[str, Any]) -> Tuple[List[Any], Dict[str, Any]]:
        api = (pytorch_api or "").lower()
        source_api = str(test_case.get("_tf_api") or test_case.get("source_api") or "").lower()
        data_format = str(test_case.get("data_format", "")).upper()
        normalized = dict(kwargs)
        extra_args: List[Any] = []

        def to_size_tuple(value: Any) -> Any:
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            if isinstance(value, np.ndarray):
                value = value.tolist()
            if isinstance(value, (list, tuple)):
                return tuple(int(item) for item in np.array(value).flatten().tolist())
            return value

        rename_map = {
            "filters": "weight",
            "filter": "weight",
            "axis": "dim",
            "keepdims": "keepdim",
            "clip_value_min": "min",
            "clip_value_max": "max",
            "values": "tensors",
            "multiples": "dims",
            "tensor": "input",
            "paddings": "pad",
            "indices": "input",
            "depth": "num_classes",
            "output_type": "dtype",
        }
        for src, dst in list(rename_map.items()):
            if src in normalized and dst not in normalized:
                normalized[dst] = normalized.pop(src)
            elif src in normalized and dst in normalized:
                normalized.pop(src, None)

        if "torch.tensor" in api:
            for key in ("value", "input"):
                if key in normalized:
                    extra_args.append(normalized.pop(key))
                    break

        if "torch.zeros" in api or "torch.ones" in api or "torch.empty" in api:
            if "shape" in normalized:
                extra_args.append(to_size_tuple(normalized.pop("shape")))
            elif "size" in normalized:
                extra_args.append(to_size_tuple(normalized.pop("size")))

        if "torch.arange" in api:
            if "limit" in normalized and "end" not in normalized:
                normalized["end"] = normalized.pop("limit")
            if "delta" in normalized and "step" not in normalized:
                normalized["step"] = normalized.pop("delta")

        if "torch.broadcast_to" in api and "shape" in normalized and "size" not in normalized:
            normalized["size"] = to_size_tuple(normalized.pop("shape"))
        if "torch.full" in api:
            if "dims" in normalized and "size" not in normalized:
                normalized["size"] = to_size_tuple(normalized.pop("dims"))
            if "shape" in normalized and "size" not in normalized:
                normalized["size"] = to_size_tuple(normalized.pop("shape"))
            if "size" in normalized:
                normalized["size"] = to_size_tuple(normalized["size"])
            if "value" in normalized and "fill_value" not in normalized:
                normalized["fill_value"] = normalized.pop("value")
        if "torch.clone" in api and "input" in normalized:
            extra_args.append(normalized.pop("input"))

        if "torch.gather" in api:
            if "params" in normalized:
                params = normalized.pop("params")
                maybe_index = normalized.pop("input", None) if "index" not in normalized else None
                normalized["input"] = params
                if maybe_index is not None:
                    normalized["index"] = maybe_index
            normalized.pop("batch_dims", None)

        if "torch.nn.functional.one_hot" in api:
            normalized.pop("dim", None)
            normalized.pop("axis", None)
            normalized.pop("on_value", None)
            normalized.pop("off_value", None)
            normalized.pop("dtype", None)
            if "input" in normalized and isinstance(normalized["input"], torch.Tensor):
                normalized["input"] = normalized["input"].to(dtype=torch.long)

        if "torch.nn.functional" in api:
            dims = 3 if "3d" in api else 2 if "2d" in api else 1
            if "stride" not in normalized and "strides" in normalized:
                normalized["stride"] = self._strip_batch_channel_dims(normalized.pop("strides"), dims, data_format)
            if "kernel_size" not in normalized and "ksize" in normalized:
                normalized["kernel_size"] = self._strip_batch_channel_dims(normalized.pop("ksize"), dims, data_format)
            if "dilation" not in normalized and "dilations" in normalized:
                normalized["dilation"] = self._strip_batch_channel_dims(normalized.pop("dilations"), dims, data_format)
            if "padding" in normalized:
                normalized["padding"] = self._normalize_padding_for_torch(normalized["padding"])
            if "conv_transpose" in api:
                normalized.pop("output_shape", None)
            if "depthwise_conv2d" in source_api and "groups" not in normalized:
                input_value = test_case.get("input", test_case.get("x"))
                try:
                    if isinstance(input_value, np.ndarray):
                        normalized["groups"] = int(input_value.shape[-1] if data_format == "NHWC" else input_value.shape[1])
                    elif isinstance(input_value, torch.Tensor):
                        normalized["groups"] = int(input_value.shape[1])
                    elif isinstance(input_value, dict) and "shape" in input_value:
                        shape = input_value["shape"]
                        normalized["groups"] = int(shape[-1] if data_format == "NHWC" else shape[1])
                except Exception:
                    pass

        if "torch.cat" in api and "tensors" in normalized:
            tensors = normalized.pop("tensors")
            extra_args.append(list(tensors) if isinstance(tensors, (list, tuple)) else [tensors])
        if "torch.stack" in api and "tensors" in normalized:
            tensors = normalized.pop("tensors")
            extra_args.append(list(tensors) if isinstance(tensors, (list, tuple)) else [tensors])

        if "torch.nn.functional.pad" in api and "pad" in normalized:
            pad = normalized["pad"]
            if isinstance(pad, (list, tuple)) and pad and isinstance(pad[0], (list, tuple)):
                flat = []
                for before_after in reversed(pad):
                    if len(before_after) == 2:
                        flat.extend([int(before_after[0]), int(before_after[1])])
                normalized["pad"] = tuple(flat)
            if normalized.get("mode") == "CONSTANT":
                normalized["mode"] = "constant"
            if "constant_values" in normalized and "value" not in normalized:
                normalized["value"] = normalized.pop("constant_values")

        if "torch.nn.functional.one_hot" in api and "num_classes" in normalized:
            try:
                normalized["num_classes"] = int(normalized["num_classes"])
            except Exception:
                pass

        return extra_args, normalized

    def _normalize_tf_kwargs(self, tf_api: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Translate a small set of PyTorch-style aliases back to TensorFlow kwargs."""
        api = (tf_api or "").lower()
        normalized = dict(kwargs)

        if "dim" in normalized:
            if "axis" not in normalized:
                normalized["axis"] = normalized.pop("dim")
            else:
                normalized.pop("dim", None)
        if "keepdim" in normalized:
            if "keepdims" not in normalized:
                normalized["keepdims"] = normalized.pop("keepdim")
            else:
                normalized.pop("keepdim", None)

        if "one_hot" in api:
            if "num_classes" in normalized:
                if "depth" not in normalized:
                    normalized["depth"] = normalized.pop("num_classes")
                else:
                    normalized.pop("num_classes", None)
            if "input" in normalized:
                if "indices" not in normalized:
                    normalized["indices"] = normalized.pop("input")
                else:
                    normalized.pop("input", None)
            if "index" in normalized:
                if "indices" not in normalized:
                    normalized["indices"] = normalized.pop("index")
                else:
                    normalized.pop("index", None)

        if "gather" in api:
            if "input" in normalized:
                if "params" not in normalized:
                    normalized["params"] = normalized.pop("input")
                else:
                    normalized.pop("input", None)
            if "index" in normalized:
                if "indices" not in normalized:
                    normalized["indices"] = normalized.pop("index")
                else:
                    normalized.pop("index", None)

        return normalized

    def prepare_arguments(
        self, test_case: Dict[str, Any], framework: str = "tf"
    ) -> Tuple[List[Any], Dict[str, Any]]:
        """
        Prepare arguments for a target framework.

        Args:
            test_case: Test case (tensor descriptions and scalar params)
            framework: "tf" or "torch"

        Returns:
            (args, kwargs)
        """
        args = []
        kwargs = {}
        api_name = str(test_case.get("api", ""))

        def convert_value(value: Any, key: str = "") -> Any:
            if isinstance(value, dict):
                if "shape" in value:
                    np_data = self.generate_numpy_data(value)
                    np_data = self._bounded_index_array(key, np_data, test_case)
                    if framework == "torch":
                        np_data = self._permute_array_for_torch(key, np_data, api_name, test_case)
                        return self._torch_from_numpy(np_data)
                    return self._tf_tensor(np_data)
                return {item_key: convert_value(item_value, item_key) for item_key, item_value in value.items()}
            if isinstance(value, np.ndarray):
                if framework == "torch":
                    return self._torch_from_numpy(self._permute_array_for_torch(key, value, api_name, test_case))
                return self._tf_tensor(value)
            if isinstance(value, torch.Tensor):
                return value.to(self.torch_device) if framework == "torch" else self._tf_tensor(value.detach().cpu().numpy())
            if isinstance(value, tf.Tensor):
                return self._tf_tensor(value) if framework == "tf" else self._torch_from_numpy(value.numpy())
            if isinstance(value, np.generic):
                scalar_value = value.item()
                if key in {"x", "input", "indices", "index", "condition"}:
                    return self._torch_tensor(scalar_value) if framework == "torch" else self._tf_tensor(scalar_value)
                return scalar_value
            if isinstance(value, list):
                if key in {"x", "input", "indices", "index", "condition"} and not any(isinstance(item, dict) for item in value):
                    np_data = self._bounded_index_array(key, np.array(value), test_case)
                    return self._torch_from_numpy(np_data) if framework == "torch" else self._tf_tensor(np_data)
                return [convert_value(item, key) for item in value]
            if isinstance(value, tuple):
                return tuple(convert_value(item, key) for item in value)
            return value

        def normalize_dtype(dtype_value: Any) -> Any:
            if not isinstance(dtype_value, str):
                return dtype_value
            token = dtype_value.strip()
            if not token or token.lower() in {"none", "null", "dtype", "torchdtype", "tfdtype"}:
                return None
            for prefix in ["tf.", "tensorflow.", "torch.", "np.", "numpy."]:
                if token.startswith(prefix):
                    token = token[len(prefix):]
            if framework == "tf":
                return getattr(tf, token, None)
            if framework == "torch":
                return getattr(torch, token, None)
            return None

        def is_device_key(key: str) -> bool:
            return key == "device" or key.endswith("_device")

        def normalize_device(key: str) -> Any:
            if framework != "torch":
                return None
            return self.torch_device

        explicit_args = test_case.get("args")
        explicit_kwargs = test_case.get("kwargs")
        if isinstance(explicit_args, list) or isinstance(explicit_kwargs, dict):
            if isinstance(explicit_args, list):
                args = [convert_value(item) for item in explicit_args]
            if isinstance(explicit_kwargs, dict):
                for key, value in explicit_kwargs.items():
                    if self.should_skip_param(key, api_name, framework):
                        continue
                    if key == "dtype":
                        dtype_value = normalize_dtype(value)
                        if dtype_value is not None:
                            kwargs[key] = dtype_value
                    elif is_device_key(key):
                        device_value = normalize_device(key)
                        if device_value is not None:
                            kwargs[key] = device_value
                    else:
                        kwargs[key] = convert_value(value, key)
            if framework == "tf":
                kwargs = self._normalize_tf_kwargs(api_name, kwargs)
            if framework == "torch":
                extra_args, kwargs = self._normalize_torch_kwargs(api_name, test_case, kwargs)
                args = extra_args + args
            return args, kwargs

        # Positional parameter names.
        positional_params = [
            "tensors", "values", "x", "input", "condition", "y", "other", "a", "b",
            "start", "end", "step", "stop",
        ]

        # Varargs handling.
        varargs_key = None
        for key in test_case.keys():
            if key.startswith("*"):
                varargs_key = key
                break

        if varargs_key:
            varargs_data = test_case[varargs_key]
            if isinstance(varargs_data, list):
                for item in varargs_data:
                    args.append(convert_value(item, varargs_key))
            return args, kwargs

        # Process positional parameters in order.
        for param_name in positional_params:
            if param_name in test_case:
                value = test_case[param_name]
                if param_name == "dtype":
                    dtype_value = normalize_dtype(value)
                    if dtype_value is not None:
                        args.append(dtype_value)
                else:
                    args.append(convert_value(value, param_name))

        # Process other parameters (kwargs).
        for key, value in test_case.items():
            if key in positional_params or key in {"args", "kwargs"} or key == "api" or self.should_skip_param(key, api_name, framework):
                continue
            if key.startswith("*"):
                continue

            if key == "dtype":
                dtype_value = normalize_dtype(value)
                if dtype_value is not None:
                    kwargs[key] = dtype_value
            elif is_device_key(key):
                device_value = normalize_device(key)
                if device_value is not None:
                    kwargs[key] = device_value
            else:
                kwargs[key] = convert_value(value, key)

        if framework == "torch":
            extra_args, kwargs = self._normalize_torch_kwargs(api_name, test_case, kwargs)
            args = extra_args + args
        elif framework == "tf":
            kwargs = self._normalize_tf_kwargs(api_name, kwargs)

        return args, kwargs

    # ==================== Result comparison ====================

    def compare_tensors(
        self,
        tf_result,
        torch_result,
        tolerance: float = 1e-5,
        pytorch_test_case: Dict[str, Any] = None,
        pytorch_api: str = "",
    ) -> Tuple[bool, str]:
        """Compare TF and PT results."""
        try:
            if isinstance(tf_result, dict) or isinstance(torch_result, dict):
                if not isinstance(tf_result, dict) or not isinstance(torch_result, dict):
                    return False, f"Type mismatch: TF={type(tf_result).__name__} vs PT={type(torch_result).__name__}"
                if set(tf_result.keys()) != set(torch_result.keys()):
                    return False, f"Dict key mismatch: TF={sorted(tf_result.keys())} vs PT={sorted(torch_result.keys())}"
                for key in sorted(tf_result.keys()):
                    match, detail = self.compare_tensors(
                        tf_result[key],
                        torch_result[key],
                        tolerance=tolerance,
                        pytorch_test_case=pytorch_test_case,
                        pytorch_api=pytorch_api,
                    )
                    if not match:
                        return False, f"Dict item {key}: {detail}"
                return True, "Nested dict results match"

            if isinstance(tf_result, (list, tuple)) or isinstance(torch_result, (list, tuple)):
                if not isinstance(tf_result, (list, tuple)) or not isinstance(torch_result, (list, tuple)):
                    return False, f"Type mismatch: TF={type(tf_result).__name__} vs PT={type(torch_result).__name__}"
                if len(tf_result) != len(torch_result):
                    return False, f"Sequence length mismatch: TF={len(tf_result)} vs PT={len(torch_result)}"
                for index, (tf_item, torch_item) in enumerate(zip(tf_result, torch_result)):
                    match, detail = self.compare_tensors(
                        tf_item,
                        torch_item,
                        tolerance=tolerance,
                        pytorch_test_case=pytorch_test_case,
                        pytorch_api=pytorch_api,
                    )
                    if not match:
                        return False, f"Sequence item {index}: {detail}"
                return True, "Nested sequence results match"

            # Convert to numpy.
            if isinstance(tf_result, tf.Tensor):
                tf_np = tf_result.numpy()
            elif isinstance(tf_result, np.ndarray):
                tf_np = tf_result
            else:
                tf_np = np.array(tf_result)

            if isinstance(torch_result, torch.Tensor):
                torch_np = torch_result.detach().cpu().numpy()
            elif isinstance(torch_result, np.ndarray):
                torch_np = torch_result
            else:
                torch_np = np.array(torch_result)

            if pytorch_test_case:
                data_format = str(pytorch_test_case.get("data_format", "")).upper()
                api = (pytorch_api or "").lower()
                if "one_hot" in api:
                    on_value = pytorch_test_case.get("on_value", 1)
                    off_value = pytorch_test_case.get("off_value", 0)
                    if on_value != 1 or off_value != 0:
                        torch_np = np.where(torch_np == 1, on_value, off_value)
                    axis = pytorch_test_case.get("axis", pytorch_test_case.get("dim", -1))
                    try:
                        axis = int(axis)
                        if axis < 0:
                            axis += torch_np.ndim
                        if torch_np.ndim > 0 and axis != torch_np.ndim - 1:
                            torch_np = np.moveaxis(torch_np, -1, axis)
                    except Exception:
                        pass
                if data_format == "NHWC" and torch_np.ndim == 4:
                    torch_np = np.transpose(torch_np, (0, 2, 3, 1))
                elif data_format == "NWC" and torch_np.ndim == 3:
                    torch_np = np.transpose(torch_np, (0, 2, 1))
                elif data_format == "NDHWC" and torch_np.ndim == 5:
                    torch_np = np.transpose(torch_np, (0, 2, 3, 4, 1))
                elif "conv_transpose" in api and "output_shape" in pytorch_test_case:
                    # Keep the explicit shape visible in comparison diagnostics.
                    pass

            # Shape check.
            if tf_np.shape != torch_np.shape:
                return False, f"Shape mismatch: TF={tf_np.shape} vs PT={torch_np.shape}"

            # Exact comparison for boolean tensors.
            if tf_np.dtype == np.bool_ or torch_np.dtype == np.bool_:
                match = np.array_equal(tf_np, torch_np)
                if match:
                    return True, "Boolean results match exactly"
                else:
                    diff_count = np.sum(tf_np != torch_np)
                    return False, f"Boolean results differ, diff count: {diff_count}"

            # Numeric comparison.
            if np.allclose(tf_np, torch_np, atol=tolerance, rtol=tolerance, equal_nan=True):
                return True, "Results match within tolerance"
            else:
                max_diff = np.max(np.abs(tf_np.astype(np.float64) - torch_np.astype(np.float64)))
                return False, f"Results inconsistent, max diff: {max_diff:.8f}"

        except Exception as e:
            return False, f"Comparison error: {str(e)}"

    # ==================== Test execution ====================

    def execute_test_case(
        self,
        tf_api: str,
        pytorch_api: str,
        tf_test_case: Dict[str, Any],
        pytorch_test_case: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """
        Execute a single test case.

        Args:
            tf_api: TensorFlow API name
            pytorch_api: PyTorch API name
            tf_test_case: TF test case
            pytorch_test_case: PT test case (uses TF case if None)
        """
        result = {
            "tf_api": tf_api,
            "pytorch_api": pytorch_api,
            "tf_success": False,
            "pytorch_success": False,
            "results_match": False,
            "tf_error": None,
            "pytorch_error": None,
            "comparison_error": None,
            "tf_shape": None,
            "pytorch_shape": None,
            "tf_dtype": None,
            "pytorch_dtype": None,
            "execution_device": self.execution_device,
            "tensorflow_device": self.tensorflow_device,
            "pytorch_device": str(self.torch_device),
            "use_gpu": self.use_gpu,
            "status": "unknown",
        }

        if pytorch_test_case is None:
            pytorch_test_case = tf_test_case

        # Materialize shared tensors so TF/PT use the same numpy data.
        tf_test_case, pytorch_test_case = self._materialize_shared_tensors(
            tf_api, pytorch_api, tf_test_case, pytorch_test_case
        )

        is_class_tf = self.is_class_based_api(tf_api)
        is_class_pt = self.is_class_based_api(pytorch_api)

        # ---- Execute TensorFlow ----
        tf_result = None
        try:
            tf_func = self.get_operator_function(tf_api, "tf")
            if tf_func is None:
                raise AttributeError(f"TF API not found: {tf_api}")

            if is_class_tf:
                init_kwargs = {
                    k: v for k, v in tf_test_case.items()
                    if k not in ["api", "input", "x", "_tf_api", "source_api"] and not isinstance(v, (np.ndarray,))
                    and not (isinstance(v, dict) and "shape" in v)
                }
                with tf.device(self.tensorflow_device):
                    layer = tf_func(**init_kwargs)
                # Get input.
                input_data = tf_test_case.get("input") or tf_test_case.get("x")
                if input_data is not None:
                    if isinstance(input_data, dict) and "shape" in input_data:
                        np_data = self.generate_numpy_data(input_data)
                        tf_input = self._tf_tensor(np_data)
                    elif isinstance(input_data, np.ndarray):
                        tf_input = self._tf_tensor(input_data)
                    else:
                        tf_input = self._tf_tensor(input_data)
                    with tf.device(self.tensorflow_device):
                        tf_result = layer(tf_input)
                else:
                    with tf.device(self.tensorflow_device):
                        tf_result = layer(self._tf_tensor(np.random.randn(2, 3).astype(np.float32)))
            else:
                tf_args, tf_kwargs = self.prepare_arguments(tf_test_case, "tf")
                with tf.device(self.tensorflow_device):
                    tf_result = tf_func(*tf_args, **tf_kwargs)

            result["tf_success"] = True
            if hasattr(tf_result, "shape"):
                result["tf_shape"] = list(tf_result.shape)
            if hasattr(tf_result, "dtype"):
                result["tf_dtype"] = str(tf_result.dtype)

        except Exception as e:
            result["tf_error"] = f"{type(e).__name__}: {str(e)}"

        # ---- Execute PyTorch ----
        torch_result = None
        if result["tf_success"]:
            try:
                pt_func = self.get_operator_function(pytorch_api, "torch")
                if pt_func is None:
                    raise AttributeError(f"PT API not found: {pytorch_api}")

                if is_class_pt:
                    init_kwargs = {
                        k: v for k, v in pytorch_test_case.items()
                        if k not in ["api", "input", "x", "_tf_api", "source_api"] and not isinstance(v, (np.ndarray,))
                        and not (isinstance(v, dict) and "shape" in v)
                    }
                    module = pt_func(**init_kwargs)
                    if hasattr(module, "to"):
                        module = module.to(self.torch_device)
                    input_data = pytorch_test_case.get("input") or pytorch_test_case.get("x")
                    if input_data is not None:
                        if isinstance(input_data, dict) and "shape" in input_data:
                            np_data = self.generate_numpy_data(input_data)
                            pt_input = self._torch_from_numpy(np_data)
                        elif isinstance(input_data, np.ndarray):
                            pt_input = self._torch_from_numpy(input_data)
                        else:
                            pt_input = self._torch_tensor(input_data)
                        torch_result = module(pt_input)
                    else:
                        torch_result = module(torch.randn(2, 3, device=self.torch_device))
                else:
                    pt_args, pt_kwargs = self.prepare_arguments(pytorch_test_case, "torch")
                    torch_result = pt_func(*pt_args, **pt_kwargs)

                result["pytorch_success"] = True
                if hasattr(torch_result, "shape"):
                    result["pytorch_shape"] = list(torch_result.shape)
                if hasattr(torch_result, "dtype"):
                    result["pytorch_dtype"] = str(torch_result.dtype)

            except Exception as e:
                result["pytorch_error"] = f"{type(e).__name__}: {str(e)}"
        else:
            result["pytorch_error"] = "Skipped because TensorFlow execution failed"

        # ---- Compare results ----
        if result["tf_success"] and result["pytorch_success"]:
            try:
                match, detail = self.compare_tensors(
                    tf_result,
                    torch_result,
                    pytorch_test_case=pytorch_test_case,
                    pytorch_api=pytorch_api,
                )
                result["results_match"] = match
                result["comparison_error"] = None if match else detail
                result["status"] = "consistent" if match else "inconsistent"
            except Exception as e:
                result["comparison_error"] = str(e)
                result["status"] = "comparison_error"
        elif result["tf_success"] and not result["pytorch_success"]:
            result["status"] = "pytorch_error"
        elif not result["tf_success"] and result["pytorch_success"]:
            result["status"] = "tf_error"
        elif not result["tf_success"] and result["pytorch_error"] == "Skipped because TensorFlow execution failed":
            result["status"] = "tf_error"
        else:
            result["status"] = "both_error"

        return result

    def _execute_test_case_sequential(
        self, tf_api, pytorch_api, tf_test_case, pytorch_test_case=None
    ) -> Dict[str, Any]:
        """Run with a lock to avoid concurrent execution."""
        with self.execution_lock:
            return self.execute_test_case(tf_api, pytorch_api, tf_test_case, pytorch_test_case)

    def _default_input_desc_for_class(self, api_name: str) -> Dict[str, Any]:
        """Provide a default input description for class APIs."""
        name = (api_name or "").lower()
        if "3d" in name:
            return {"shape": [2, 3, 4, 4, 4], "dtype": "float32"}
        if "2d" in name:
            return {"shape": [2, 3, 8, 8], "dtype": "float32"}
        if "1d" in name:
            return {"shape": [2, 3, 10], "dtype": "float32"}
        return {"shape": [2, 3], "dtype": "float32"}

    def _materialize_shared_tensors(
        self,
        tf_api: str,
        pytorch_api: str,
        tf_test_case: Dict[str, Any],
        pytorch_test_case: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Generate shared tensors so both frameworks receive identical inputs."""
        tf_case = copy.deepcopy(tf_test_case)
        pt_case = copy.deepcopy(pytorch_test_case)
        if tf_api:
            tf_case.setdefault("_tf_api", tf_api)
            pt_case.setdefault("_tf_api", tf_api)

        for key in ["axis", "dim", "perm", "keepdims", "keepdim", "num_classes", "depth"]:
            if key in tf_case and key not in pt_case:
                pt_case[key] = copy.deepcopy(tf_case[key])
            elif key in pt_case and key not in tf_case:
                tf_case[key] = copy.deepcopy(pt_case[key])

        is_class_tf = self.is_class_based_api(tf_api)
        is_class_pt = self.is_class_based_api(pytorch_api)
        if (is_class_tf or is_class_pt) and not (
            "input" in tf_case or "x" in tf_case or "input" in pt_case or "x" in pt_case
        ):
            default_desc = self._default_input_desc_for_class(tf_api or pytorch_api)
            tf_case.setdefault("input", default_desc)
            pt_case.setdefault("input", default_desc)

        shared_tensors: Dict[str, np.ndarray] = {}
        tensor_aliases = {
            "x": "input",
            "tensor": "input",
            "a": "input",
            "value": "input",
            "values": "tensors",
            "filters": "weight",
            "filter": "weight",
        }

        def path_part(part: Any) -> str:
            token = str(part)
            return tensor_aliases.get(token, token)

        def collect_shared(value: Any, path: Tuple[str, ...], source_case: Dict[str, Any]) -> None:
            if not path or path[-1] == "api":
                return
            if isinstance(value, np.ndarray):
                shared_tensors.setdefault(path, self._bounded_index_array(path[-1], value, source_case))
                return
            if isinstance(value, dict):
                if "shape" in value:
                    generated = self.generate_numpy_data(value)
                    shared_tensors.setdefault(path, self._bounded_index_array(path[-1], generated, source_case))
                    return
                for key, item in value.items():
                    collect_shared(item, path + (path_part(key),), source_case)
                return
            if isinstance(value, (list, tuple)):
                for index, item in enumerate(value):
                    collect_shared(item, path + (str(index),), source_case)

        for key, value in tf_case.items():
            collect_shared(value, (path_part(key),), tf_case)
        for key, value in pt_case.items():
            collect_shared(value, (path_part(key),), pt_case)

        def apply_shared_value(value: Any, path: Tuple[str, ...]) -> Any:
            if path in shared_tensors and (isinstance(value, np.ndarray) or (isinstance(value, dict) and "shape" in value)):
                return shared_tensors[path].copy()
            if isinstance(value, dict) and "shape" not in value:
                return {key: apply_shared_value(item, path + (path_part(key),)) for key, item in value.items()}
            if isinstance(value, list):
                return [apply_shared_value(item, path + (str(index),)) for index, item in enumerate(value)]
            if isinstance(value, tuple):
                return tuple(apply_shared_value(item, path + (str(index),)) for index, item in enumerate(value))
            return value

        def apply_shared(case: Dict[str, Any]) -> Dict[str, Any]:
            return {
                key: apply_shared_value(value, (path_part(key),))
                for key, value in case.items()
            }

        return apply_shared(tf_case), apply_shared(pt_case)

    # ==================== API doc fetching ====================

    def _fetch_api_docs(self, tf_api: str, pytorch_api: str) -> Tuple[str, str]:
        """Fetch TF and PT API docs."""
        MIN_DOC_LENGTH = 300
        tf_doc = ""
        pytorch_doc = ""

        try:
            raw = get_doc_content(tf_api, "tensorflow")
            if raw and len(raw) >= MIN_DOC_LENGTH:
                tf_doc = raw[:3000]
                self._safe_print(f"    📄 TF docs: {len(tf_doc)} chars")
            else:
                self._safe_print(f"    📄 TF docs: no valid content")
        except Exception as e:
            self._safe_print(f"    ⚠️ TF doc fetch failed: {str(e)[:50]}")

        try:
            raw = get_doc_content(pytorch_api, "pytorch")
            if raw and len(raw) >= MIN_DOC_LENGTH:
                pytorch_doc = raw[:3000]
                self._safe_print(f"    📄 PT docs: {len(pytorch_doc)} chars")
            else:
                self._safe_print(f"    📄 PT docs: no valid content")
        except Exception as e:
            self._safe_print(f"    ⚠️ PT doc fetch failed: {str(e)[:50]}")

        return tf_doc, pytorch_doc

    # ==================== LLM interaction ====================

    def _build_llm_prompt(
        self,
        execution_result: Dict[str, Any],
        tf_test_case: Dict[str, Any],
        pytorch_test_case: Dict[str, Any],
        tf_doc: str = "",
        pytorch_doc: str = "",
    ) -> str:
        """Build the LLM prompt."""
        tf_api = execution_result.get("tf_api", "")
        pytorch_api = execution_result.get("pytorch_api", "")
        status = execution_result.get("status", "")
        tf_success = execution_result.get("tf_success", False)
        pytorch_success = execution_result.get("pytorch_success", False)
        results_match = execution_result.get("results_match", False)
        tf_error = execution_result.get("tf_error", "")
        pytorch_error = execution_result.get("pytorch_error", "")
        comparison_error = execution_result.get("comparison_error", "")

        # Simplify test cases to reduce token usage.
        simplified_tf = {}
        for key, value in tf_test_case.items():
            if isinstance(value, np.ndarray):
                simplified_tf[key] = {"shape": list(value.shape), "dtype": str(value.dtype)}
            else:
                simplified_tf[key] = value

        simplified_pt = {}
        for key, value in pytorch_test_case.items():
            if isinstance(value, np.ndarray):
                simplified_pt[key] = {"shape": list(value.shape), "dtype": str(value.dtype)}
            else:
                simplified_pt[key] = value

        # Build parameter example strings.
        tf_param_examples = []
        for key, value in simplified_tf.items():
            if key == "api":
                continue
            if isinstance(value, dict) and "shape" in value:
                tf_param_examples.append(f'    "{key}": {json.dumps(value)}')
            elif isinstance(value, (int, float, bool)):
                tf_param_examples.append(f'    "{key}": {json.dumps(value)}')
            else:
                tf_param_examples.append(f'    "{key}": {json.dumps(value)}')

        tf_param_str = ",\n".join(tf_param_examples) if tf_param_examples else '    "x": {"shape": [2, 3], "dtype": "float32"}'

        pt_param_examples = []
        for key, value in simplified_pt.items():
            if key == "api":
                continue
            if isinstance(value, dict) and "shape" in value:
                pt_param_examples.append(f'    "{key}": {json.dumps(value)}')
            elif isinstance(value, (int, float, bool)):
                pt_param_examples.append(f'    "{key}": {json.dumps(value)}')
            else:
                pt_param_examples.append(f'    "{key}": {json.dumps(value)}')

        pt_param_str = ",\n".join(pt_param_examples) if pt_param_examples else '    "input": {"shape": [2, 3], "dtype": "float32"}'

        # Doc section.
        doc_section = ""
        if tf_doc or pytorch_doc:
            doc_section = "\n## Official API docs reference\n\n"
            if tf_doc:
                doc_section += f"### TensorFlow {tf_api} docs\n```\n{tf_doc}\n```\n\n"
            if pytorch_doc:
                doc_section += f"### PyTorch {pytorch_api} docs\n```\n{pytorch_doc}\n```\n\n"

        prompt = f"""Analyze the operator test case results in TensorFlow and PyTorch, then repair or mutate (fuzz) the test cases based on the results.

## Test info
- **TensorFlow API**: {tf_api}
- **PyTorch API**: {pytorch_api}
{doc_section}
## Execution results
- **Status**: {status}
- **TensorFlow success**: {tf_success}
- **PyTorch success**: {pytorch_success}
- **Results match**: {results_match}

## Error info
- **TensorFlow error**: {tf_error if tf_error else "none"}
- **PyTorch error**: {pytorch_error if pytorch_error else "none"}
- **Comparison error**: {comparison_error if comparison_error else "none"}

## Original test cases

### TensorFlow test case
```json
{json.dumps(simplified_tf, indent=2, ensure_ascii=False)}
```

### PyTorch test case
```json
{json.dumps(simplified_pt, indent=2, ensure_ascii=False)}
```

## Task requirements
Based on the info above (including official API docs), judge whether the results are **consistent**, **inconsistent**, or **execution error**, then do:

1. **If consistent**: **mutate (fuzz)** the case, e.g., change input shapes or parameter values (consider edge/extreme values).
2. **If execution error**: **repair** the case based on the error and docs (parameter names/count/types/ranges may differ across frameworks), or **skip** if you think the APIs are not equivalent.
3. **If inconsistent**: decide if the difference is tolerable (<= 1e-3). If tolerable, **mutate**. If APIs are not equivalent, **skip**. If neither, treat it as a test construction issue and **repair**.

## Output format
Output strictly the following JSON with no extra text, comments, or markdown:

{{
    "operation": "mutation",
    "reason": "Detailed reason (<= 150 words)",
    "tensorflow_test_case": {{
        "api": "{tf_api}",
{tf_param_str}
    }},
    "pytorch_test_case": {{
        "api": "{pytorch_api}",
{pt_param_str}
    }}
}}

**Important**:
1. operation must be one of "mutation", "repair", or "skip".
2. Tensor params must use {{"shape": [...], "dtype": "..."}}.
3. Scalar params use numeric values.
4. Inputs must be identical across frameworks (convert shapes like NHWC↔NCHW if needed), and params must be semantically aligned.
5. TF/PT test cases may differ in param names (x vs input), values, or counts, as long as outputs should match in theory.
6. If docs are missing or the operator is removed, set operation to "skip"; no repair needed.
7. When mutating, explore edge cases: empty tensors, single-element tensors, high-rank tensors, different dtypes, boundary values, etc.
8. Read official docs carefully and keep parameter names/types/ranges aligned.
"""
        return prompt

    def call_llm_for_repair_or_mutation(
        self,
        execution_result: Dict[str, Any],
        tf_test_case: Dict[str, Any],
        pytorch_test_case: Dict[str, Any],
        tf_doc: str = "",
        pytorch_doc: str = "",
    ) -> Dict[str, Any]:
        """Call LLM to repair or mutate test cases."""
        prompt = self._build_llm_prompt(
            execution_result, tf_test_case, pytorch_test_case, tf_doc, pytorch_doc
        )
        try:
            completion = self.llm_client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a deep learning framework testing expert. Based on execution results, decide whether to repair or mutate the test case and return strict JSON.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
            )

            raw_response = completion.choices[0].message.content.strip()
            time.sleep(1)

            # Parse JSON.
            try:
                llm_result = json.loads(raw_response)
                return llm_result
            except json.JSONDecodeError:
                self._safe_print("    ⚠️ LLM did not return valid JSON; attempting extraction...")
                json_match = re.search(r'\{.*\}', raw_response, re.DOTALL)
                if json_match:
                    llm_result = json.loads(json_match.group())
                    return llm_result
                else:
                    return {
                        "operation": "skip",
                        "reason": "LLM returned an invalid format",
                        "tensorflow_test_case": tf_test_case,
                        "pytorch_test_case": pytorch_test_case,
                    }

        except Exception as e:
            self._safe_print(f"    ❌ LLM call failed: {e}")
            return {
                "operation": "skip",
                "reason": f"LLM call failed: {e}",
                "tensorflow_test_case": tf_test_case,
                "pytorch_test_case": pytorch_test_case,
            }

    # ==================== Core test loop ====================

    def llm_enhanced_test_operator(
        self,
        tf_api: str,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        num_test_cases: int = None,
        num_workers: int = DEFAULT_WORKERS,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        """
        Test a single operator pair with LLM enhancement.

        Args:
            tf_api: TensorFlow API name
            max_iterations: Max iterations per test case
            num_test_cases: Number of cases to test
            num_workers: LLM concurrent workers
        """
        self._safe_print(f"\n{'=' * 80}")
        self._safe_print(f"🎯 Start testing operator: {tf_api}")
        self._safe_print(f"🔄 Max iterations per case: {max_iterations}")
        self._safe_print(f"{'=' * 80}\n")

        stats = {"llm_generated_cases": 0, "successful_cases": 0}

        # Get corresponding PyTorch API.
        _, pytorch_api, mapping_method = self.convert_api_name(tf_api)
        if pytorch_api is None:
            self._safe_print(f"❌ {tf_api} has no PyTorch implementation")
            return [], stats

        self._safe_print(f"✅ TensorFlow API: {tf_api}")
        self._safe_print(f"✅ PyTorch API: {pytorch_api}")
        self._safe_print(f"✅ Mapping method: {mapping_method}")

        # Get test cases.
        api_data = self.test_cases_data.get(tf_api, {})
        test_cases = api_data.get("test_cases", [])

        if not test_cases:
            self._safe_print(f"⚠️ No test cases found for {tf_api}; using default")
            test_cases = [{"description": "default", "inputs": {"x": {"shape": [2, 3], "dtype": "float32"}}}]

        # Determine actual number of cases to test.
        if num_test_cases is None:
            num_test_cases = len(test_cases)
        else:
            num_test_cases = min(num_test_cases, len(test_cases))

        self._safe_print(f"📋 Testing {num_test_cases} cases (LLM workers={num_workers}, sequential execution)")

        # Prepare initial cases.
        initial_cases = []
        for case_idx in range(num_test_cases):
            tc = test_cases[case_idx]
            # Extract params from inputs to build a flat test case.
            if "inputs" in tc:
                flat_case = dict(tc["inputs"])
            else:
                flat_case = {k: v for k, v in tc.items() if k != "description"}
            flat_case["api"] = tf_api
            initial_cases.append((case_idx + 1, flat_case))

        all_results = []

        if num_workers <= 1:
            for case_number, initial_test_case in initial_cases:
                self._safe_print(f"\n📋 Case {case_number}/{num_test_cases}")
                case_results = self._test_single_case_with_iterations(
                    tf_api, pytorch_api, initial_test_case,
                    max_iterations, case_number, stats,
                )
                all_results.extend(case_results)
        else:
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                future_to_case = {}
                for case_number, initial_test_case in initial_cases:
                    future = executor.submit(
                        self._test_single_case_with_iterations,
                        tf_api, pytorch_api, initial_test_case,
                        max_iterations, case_number, stats,
                    )
                    future_to_case[future] = case_number

                for future in as_completed(future_to_case):
                    case_results = future.result()
                    all_results.extend(case_results)

        all_results.sort(key=lambda r: (r.get("case_number", 0), r.get("iteration", 0)))

        self._safe_print(f"\n{'=' * 80}")
        self._safe_print("✅ All tests completed")
        self._safe_print(f"📊 Tested {num_test_cases} cases, total {len(all_results)} iterations")
        self._safe_print(f"📊 LLM-generated cases: {stats['llm_generated_cases']}")
        self._safe_print(f"📊 Cases where both frameworks succeeded: {stats['successful_cases']}")
        self._safe_print(f"{'=' * 80}\n")

        return all_results, stats

    def _test_single_case_with_iterations(
        self,
        tf_api: str,
        pytorch_api: str,
        initial_test_case: Dict[str, Any],
        max_iterations: int,
        case_number: int,
        stats: Dict[str, int],
    ) -> List[Dict[str, Any]]:
        """
        Iterate a single test case multiple rounds.

        Core loop: execute → LLM decision → repair/mutate/skip → execute → ...
        """
        case_results = []

        # Build initial TF/PT test cases.
        current_tf_test_case = copy.deepcopy(initial_test_case)
        current_tf_test_case["api"] = tf_api

        current_pt_test_case = copy.deepcopy(initial_test_case)
        current_pt_test_case["api"] = pytorch_api

        is_llm_generated = False

        # Pre-fetch API docs (once).
        self._safe_print("  📖 Pre-fetching API docs...")
        tf_doc, pytorch_doc = self._fetch_api_docs(tf_api, pytorch_api)

        # Iterative testing.
        for iteration in range(max_iterations):
            source_type = "LLM" if is_llm_generated else "file"
            self._safe_print(f"  🔄 Iteration {iteration + 1}/{max_iterations} ({source_type})", end="")

            # Execute test.
            try:
                execution_result = self._execute_test_case_sequential(
                    tf_api, pytorch_api, current_tf_test_case, current_pt_test_case
                )

                tf_status = "✓" if execution_result["tf_success"] else "✗"
                pt_status = "✓" if execution_result["pytorch_success"] else "✗"
                match_status = "✓" if execution_result["results_match"] else "✗"
                self._safe_print(f" | TF:{tf_status} PT:{pt_status} Match:{match_status}")

                if execution_result["tf_error"] and not execution_result["tf_success"]:
                    self._safe_print(f"    ❌ TF error: {str(execution_result['tf_error'])[:100]}...")
                if execution_result["pytorch_error"] and not execution_result["pytorch_success"]:
                    self._safe_print(f"    ❌ PT error: {str(execution_result['pytorch_error'])[:100]}...")
                if execution_result["comparison_error"]:
                    self._safe_print(f"    ⚠️ Compare: {str(execution_result['comparison_error'])[:100]}...")

                # Count LLM-generated cases.
                if is_llm_generated:
                    if execution_result["tf_success"] and execution_result["pytorch_success"]:
                        with self.stats_lock:
                            stats["successful_cases"] += 1

            except Exception as e:
                self._safe_print(f" | ❌ Fatal error: {str(e)[:80]}...")
                execution_result = {
                    "status": "fatal_error",
                    "tf_success": False, "pytorch_success": False,
                    "results_match": False,
                    "tf_error": f"Fatal: {str(e)}", "pytorch_error": None,
                    "comparison_error": None,
                }

            # Save iteration result.
            iteration_result = {
                "iteration": iteration + 1,
                "tf_test_case": current_tf_test_case,
                "pytorch_test_case": current_pt_test_case,
                "execution_result": execution_result,
                "llm_operation": None,
                "is_llm_generated": is_llm_generated,
                "case_number": case_number,
            }

            # Call LLM.
            try:
                llm_result = self.call_llm_for_repair_or_mutation(
                    execution_result, current_tf_test_case, current_pt_test_case,
                    tf_doc, pytorch_doc,
                )
            except Exception as e:
                self._safe_print(f"    ❌ LLM call failed: {str(e)[:80]}...")
                llm_result = {"operation": "skip", "reason": f"LLM call failed: {str(e)}"}
                iteration_result["llm_operation"] = llm_result
                case_results.append(iteration_result)
                break

            operation = llm_result.get("operation", "skip")
            reason = llm_result.get("reason", "")
            self._safe_print(f"    🤖 LLM: {operation} - {reason[:80]}")

            iteration_result["llm_operation"] = {"operation": operation, "reason": reason}
            case_results.append(iteration_result)

            if operation == "skip":
                break

            # Prepare next round.
            if operation in ("mutation", "repair"):
                next_tf_case = llm_result.get("tensorflow_test_case", current_tf_test_case)
                next_pt_case = llm_result.get("pytorch_test_case", current_pt_test_case)
                with self.stats_lock:
                    stats["llm_generated_cases"] += 1
                is_llm_generated = True
            else:
                next_tf_case = current_tf_test_case
                next_pt_case = current_pt_test_case

            current_tf_test_case, current_pt_test_case = self._convert_llm_test_cases(
                next_tf_case, next_pt_case
            )

        # If the last round generated a new case but didn't execute, run it.
        if case_results:
            last_op = case_results[-1].get("llm_operation", {}).get("operation", "skip")
            if last_op in ("mutation", "repair"):
                self._safe_print("  🔄 Executing final LLM case", end="")
                try:
                    execution_result = self._execute_test_case_sequential(
                        tf_api, pytorch_api, current_tf_test_case, current_pt_test_case
                    )
                    tf_s = "✓" if execution_result["tf_success"] else "✗"
                    pt_s = "✓" if execution_result["pytorch_success"] else "✗"
                    m_s = "✓" if execution_result["results_match"] else "✗"
                    self._safe_print(f" | TF:{tf_s} PT:{pt_s} Match:{m_s}")

                    if execution_result["tf_success"] and execution_result["pytorch_success"]:
                        with self.stats_lock:
                            stats["successful_cases"] += 1

                    case_results.append({
                        "iteration": len(case_results) + 1,
                        "tf_test_case": current_tf_test_case,
                        "pytorch_test_case": current_pt_test_case,
                        "execution_result": execution_result,
                        "llm_operation": {"operation": "final_execution", "reason": "execute the last LLM-generated case"},
                        "case_number": case_number,
                        "is_llm_generated": True,
                    })
                except Exception as e:
                    self._safe_print(f"  ❌ Final case execution failed: {str(e)[:80]}...")
                    case_results.append({
                        "iteration": len(case_results) + 1,
                        "tf_test_case": current_tf_test_case,
                        "pytorch_test_case": current_pt_test_case,
                        "execution_result": {
                            "status": "fatal_error", "tf_success": False,
                            "pytorch_success": False, "results_match": False,
                            "error": str(e),
                        },
                        "llm_operation": {"operation": "final_execution", "reason": "final case execution failed"},
                        "case_number": case_number,
                        "is_llm_generated": True,
                    })

        self._safe_print(f"  ✅ Case {case_number} completed, {len(case_results)} iterations")
        return case_results

    def _convert_llm_test_cases(
        self,
        tf_test_case: Dict[str, Any],
        pytorch_test_case: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Convert LLM test cases into executable format.
        Ensure both frameworks share the same tensor data.
        """
        tf_api = tf_test_case.get("api", "") if isinstance(tf_test_case, dict) else ""
        pytorch_api = pytorch_test_case.get("api", "") if isinstance(pytorch_test_case, dict) else ""
        return self._materialize_shared_tensors(tf_api, pytorch_api, tf_test_case, pytorch_test_case)

    def build_operator_failure_results(
        self,
        tf_api: str,
        pytorch_api: str,
        error_message: str,
        stage: str,
    ) -> List[Dict[str, Any]]:
        """Build a raw-result record for operator-level failures."""
        return [{
            "iteration": 1,
            "tf_test_case": {"api": tf_api},
            "pytorch_test_case": {"api": pytorch_api},
            "execution_result": {
                "tf_api": tf_api,
                "pytorch_api": pytorch_api,
                "tf_success": False,
                "pytorch_success": False,
                "results_match": False,
                "tf_error": None,
                "pytorch_error": None,
                "comparison_error": f"{stage}: {error_message}",
                "tf_shape": None,
                "pytorch_shape": None,
                "tf_dtype": None,
                "pytorch_dtype": None,
                "execution_device": self.execution_device,
                "tensorflow_device": self.tensorflow_device,
                "pytorch_device": str(self.torch_device),
                "use_gpu": self.use_gpu,
                "status": "both_error",
            },
            "llm_operation": {
                "operation": "skip",
                "reason": f"{stage}: {error_message}",
            },
            "is_llm_generated": False,
            "case_number": 0,
        }]

    # ==================== Result saving ====================

    def save_results(
        self, tf_api: str, results: List[Dict[str, Any]], stats: Dict[str, int] = None
    ):
        """Save test results."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = tf_api.replace(".", "_")
        filename = f"llm_enhanced_{safe_name}_{timestamp}.json"
        filepath = os.path.join(self.result_dir, filename)

        output_results = [self._json_safe_value(copy.deepcopy(result)) for result in results]

        output_data = {
            "tf_api": tf_api,
            "pytorch_api": self.api_mapping.get(tf_api, ""),
            "timestamp": datetime.now().isoformat(),
            "runtime": self.runtime_metadata(),
            "total_iterations": len(results),
            "llm_generated_test_cases": stats.get("llm_generated_cases", 0) if stats else 0,
            "successful_test_cases": stats.get("successful_cases", 0) if stats else 0,
            "results": output_results,
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self._json_safe_value(output_data), f, indent=2, ensure_ascii=False)

        self._safe_print(f"💾 Results saved to: {filepath}")

    def get_all_testable_apis(self) -> List[str]:
        """Get all testable TF APIs (with test cases and PT mapping)."""
        testable = []
        for tf_api in sorted(self.test_cases_data.keys()):
            pt_api = self.api_mapping.get(tf_api, "无对应实现")
            if pt_api and pt_api not in self.NO_EQUIVALENT_LABELS:
                testable.append(tf_api)
        return testable

    def close(self):
        """Clean up resources."""
        pass


# ==================== Main function ====================

def main():
    parser = argparse.ArgumentParser(
        description="LLM-based TensorFlow ↔ PyTorch operator differential testing framework"
    )
    parser.add_argument(
        "--max-iterations", "-m", type=int, default=DEFAULT_MAX_ITERATIONS,
        help=f"Max iterations per test case (default {DEFAULT_MAX_ITERATIONS})"
    )
    parser.add_argument(
        "--num-cases", "-n", type=int, default=DEFAULT_NUM_CASES,
        help=f"Test cases per operator (default {DEFAULT_NUM_CASES})"
    )
    parser.add_argument(
        "--start", type=int, default=1,
        help="Start operator index (1-based, default 1)"
    )
    parser.add_argument(
        "--end", type=int, default=None,
        help="End operator index (inclusive; default all)"
    )
    parser.add_argument(
        "--operators", "-o", nargs="*",
        help="Operator names to test (TF format, e.g., tf.nn.relu)"
    )
    parser.add_argument(
        "--workers", "-w", type=int, default=DEFAULT_WORKERS,
        help=f"Concurrent workers (default {DEFAULT_WORKERS})"
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help=f"LLM model name (default {DEFAULT_MODEL})"
    )
    parser.add_argument(
        "--key-path", "-k", default=DEFAULT_KEY_PATH,
        help=f"API key file path (default {DEFAULT_KEY_PATH})"
    )
    parser.add_argument(
        "--test-cases-file", default=DEFAULT_TEST_CASES_FILE,
        help="Test cases JSON file path"
    )
    parser.add_argument(
        "--mapping-file", default=DEFAULT_MAPPING_FILE,
        help="TF→PT mapping CSV file path"
    )
    parser.add_argument(
        "--device", default=DEFAULT_EXECUTION_DEVICE,
        help='Execution device: "auto", "cpu", "cuda:0", or "gpu:0" (default auto)'
    )
    parser.add_argument(
        "--result-dir", default=None,
        help="Result directory override (default tf_pt_log_gpu on GPU, tf_pt_log_1 on CPU)"
    )

    args = parser.parse_args()
    num_workers = max(1, args.workers)

    print("=" * 80)
    print("LLM-based TensorFlow ↔ PyTorch operator differential testing framework")
    print("=" * 80)
    print(f"📌 Iterations per operator: {args.max_iterations}")
    print(f"📌 Test cases per operator: {args.num_cases}")
    print(f"📌 LLM workers: {num_workers}")
    print(f"📌 LLM model: {args.model}")
    print(f"📌 Requested execution device: {args.device}")
    print("=" * 80)

    comparator = LLMEnhancedComparator(
        test_cases_file=args.test_cases_file,
        mapping_file=args.mapping_file,
        key_path=args.key_path,
        model=args.model,
        llm_workers=num_workers,
        execution_device=args.device,
        result_dir=args.result_dir,
    )

    start_time = time.time()
    start_datetime = datetime.now()

    try:
        # Get all testable APIs.
        all_testable = comparator.get_all_testable_apis()
        print(f"\n🔍 Total testable TF APIs: {len(all_testable)}")

        if args.operators:
            operator_names = args.operators
            print(f"📋 Specified operators: {len(operator_names)}")
        else:
            start_idx = max(1, args.start) - 1
            end_idx = args.end if args.end is not None else len(all_testable)
            end_idx = min(end_idx, len(all_testable))
            if start_idx >= end_idx:
                raise ValueError(f"Start index {args.start} must be less than end index {end_idx}")
            operator_names = all_testable[start_idx:end_idx]
            print(f"📌 Test range: operators {start_idx + 1} to {end_idx}")
            print(f"📋 Will test {len(operator_names)} operators")

        print(f"📋 Operator list: {', '.join(operator_names[:10])}{'...' if len(operator_names) > 10 else ''}\n")

        all_operators_summary = []

        # Batch log.
        batch_log_file = os.path.join(
            comparator.result_dir,
            f"batch_test_log_{start_datetime.strftime('%Y%m%d_%H%M%S')}.txt"
        )
        log_file = open(batch_log_file, 'w', encoding='utf-8')
        log_file.write("=" * 80 + "\n")
        log_file.write("TF→PT differential test batch log\n")
        log_file.write("=" * 80 + "\n")
        log_file.write(f"Start time: {start_datetime.strftime('%Y-%m-%d %H:%M:%S')}\n")
        log_file.write("Test config:\n")
        log_file.write(f"  - Iterations: {args.max_iterations}\n")
        log_file.write(f"  - Cases: {args.num_cases}\n")
        log_file.write(f"  - Workers: {num_workers}\n")
        log_file.write(f"  - Operators: {len(operator_names)}\n")
        log_file.write("=" * 80 + "\n\n")
        log_file.flush()

        for idx, tf_api in enumerate(operator_names, 1):
            print("\n" + "🔷" * 40)
            print(f"🎯 [{idx}/{len(operator_names)}] Start testing operator: {tf_api}")
            print("🔷" * 40)

            try:
                results, stats = comparator.llm_enhanced_test_operator(
                    tf_api,
                    max_iterations=args.max_iterations,
                    num_test_cases=args.num_cases,
                    num_workers=num_workers,
                )

                if results:
                    comparator.save_results(tf_api, results, stats)
                    all_operators_summary.append({
                        "operator": tf_api,
                        "pytorch_api": comparator.api_mapping.get(tf_api, ""),
                        "total_iterations": len(results),
                        "llm_generated_cases": stats.get("llm_generated_cases", 0),
                        "successful_cases": stats.get("successful_cases", 0),
                        "status": "completed",
                    })
                    print(f"\n✅ {tf_api} testing completed")
                    print(f"   - Total iterations: {len(results)}")
                    print(f"   - LLM-generated cases: {stats.get('llm_generated_cases', 0)}")
                    print(f"   - Successful cases: {stats.get('successful_cases', 0)}")

                    log_file.write(f"[{idx}/{len(operator_names)}] {tf_api}\n")
                    log_file.write("  Status: ✅ completed\n")
                    log_file.write(f"  Total iterations: {len(results)}\n")
                    log_file.write(f"  LLM-generated cases: {stats.get('llm_generated_cases', 0)}\n")
                    log_file.write(f"  Successful cases: {stats.get('successful_cases', 0)}\n")
                    if stats.get("llm_generated_cases", 0) > 0:
                        rate = stats.get("successful_cases", 0) / stats["llm_generated_cases"] * 100
                        log_file.write(f"  Success rate: {rate:.2f}%\n")
                    log_file.write("\n")
                    log_file.flush()
                else:
                    all_operators_summary.append({
                        "operator": tf_api, "total_iterations": 0,
                        "llm_generated_cases": 0, "successful_cases": 0,
                        "status": "no_results",
                    })
                    log_file.write(f"[{idx}/{len(operator_names)}] {tf_api}\n")
                    log_file.write("  Status: ⚠️ no results\n\n")
                    log_file.flush()

            except Exception as e:
                print(f"\n❌ {tf_api} testing failed: {e}")
                pytorch_api = comparator.api_mapping.get(tf_api, "")
                try:
                    failure_results = comparator.build_operator_failure_results(
                        tf_api,
                        pytorch_api,
                        f"{type(e).__name__}: {e}",
                        "operator_main_loop",
                    )
                    comparator.save_results(tf_api, failure_results, {"llm_generated_cases": 0, "successful_cases": 0})
                except Exception as save_error:
                    print(f"⚠️ Failed to save operator failure result: {save_error}")
                all_operators_summary.append({
                    "operator": tf_api, "total_iterations": 0,
                    "llm_generated_cases": 0, "successful_cases": 0,
                    "status": "failed", "error": str(e),
                })
                log_file.write(f"[{idx}/{len(operator_names)}] {tf_api}\n")
                log_file.write(f"  Status: ❌ failed\n  Error: {str(e)}\n\n")
                log_file.flush()
                continue

        # ==================== Summary output ====================
        end_time = time.time()
        end_datetime = datetime.now()
        total_duration = end_time - start_time
        hours = int(total_duration // 3600)
        minutes = int((total_duration % 3600) // 60)
        seconds = int(total_duration % 60)

        completed_count = sum(1 for s in all_operators_summary if s["status"] == "completed")
        failed_count = sum(1 for s in all_operators_summary if s["status"] == "failed")
        no_results_count = sum(1 for s in all_operators_summary if s["status"] == "no_results")
        total_llm_cases = sum(s["llm_generated_cases"] for s in all_operators_summary)
        total_successful = sum(s["successful_cases"] for s in all_operators_summary)
        total_iterations = sum(s["total_iterations"] for s in all_operators_summary)

        print("\n" + "=" * 80)
        print("📊 Batch test summary")
        print("=" * 80)
        print(f"Total operators: {len(operator_names)}")
        print(f"✅ Completed: {completed_count}")
        print(f"❌ Failed: {failed_count}")
        print(f"⚠️ No results: {no_results_count}")
        print("\n📈 Stats:")
        print(f"   - LLM-generated cases: {total_llm_cases}")
        print(f"   - Successful cases: {total_successful}")
        if total_llm_cases > 0:
            print(f"   - Success rate: {total_successful / total_llm_cases * 100:.2f}%")
        print(f"   - Total iterations: {total_iterations}")
        print(f"\n⏱️ Runtime: {hours}h {minutes}m {seconds}s")

        # Write log.
        log_file.write("=" * 80 + "\nOverall summary\n" + "=" * 80 + "\n")
        log_file.write(f"End time: {end_datetime.strftime('%Y-%m-%d %H:%M:%S')}\n")
        log_file.write(f"Total runtime: {hours}h {minutes}m {seconds}s ({total_duration:.2f}s)\n\n")
        log_file.write("Operator results:\n")
        log_file.write(f"  - Total operators: {len(operator_names)}\n")
        log_file.write(f"  - Completed: {completed_count}\n")
        log_file.write(f"  - Failed: {failed_count}\n")
        log_file.write(f"  - No results: {no_results_count}\n\n")
        log_file.write("LLM stats:\n")
        log_file.write(f"  - Generated cases: {total_llm_cases}\n")
        log_file.write(f"  - Successful cases: {total_successful}\n")
        if total_llm_cases > 0:
            log_file.write(f"  - Success rate: {total_successful / total_llm_cases * 100:.2f}%\n")
        log_file.write(f"  - Total iterations: {total_iterations}\n")
        log_file.close()

        print(f"\n💾 Batch log saved to: {batch_log_file}")

        # JSON summary
        summary_file = os.path.join(
            comparator.result_dir,
            f"batch_test_summary_{start_datetime.strftime('%Y%m%d_%H%M%S')}.json"
        )
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump({
                "test_config": {
                    "max_iterations": args.max_iterations,
                    "num_test_cases": args.num_cases,
                    "workers": num_workers,
                    "model": args.model,
                },
                "time_info": {
                    "start_time": start_datetime.strftime('%Y-%m-%d %H:%M:%S'),
                    "end_time": end_datetime.strftime('%Y-%m-%d %H:%M:%S'),
                    "total_duration_seconds": total_duration,
                    "duration_formatted": f"{hours}h {minutes}m {seconds}s",
                },
                "summary": {
                    "tested_operators": len(operator_names),
                    "completed": completed_count,
                    "failed": failed_count,
                    "no_results": no_results_count,
                    "total_llm_generated_cases": total_llm_cases,
                    "total_successful_cases": total_successful,
                    "success_rate": f"{total_successful / total_llm_cases * 100:.2f}%" if total_llm_cases > 0 else "N/A",
                    "total_iterations": total_iterations,
                },
                "operators": all_operators_summary,
            }, f, indent=2, ensure_ascii=False)

        print(f"💾 JSON summary saved to: {summary_file}")

    finally:
        comparator.close()
        print("\n✅ Batch test completed")


if __name__ == "__main__":
    main()
