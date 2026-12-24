"""
Case Mode 流式存储优化模块

提供三种优化方案用于减少内存占用：
1. StreamWriter: 即时流式存储 (方案 A)
2. BatchedStreamWriter: 批次流式存储 (方案 B - 推荐)
3. HDF5StreamWriter: HDF5 映射存储 (方案 C)
"""

import os
import json
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from abc import ABC, abstractmethod


class BaseStreamWriter(ABC):
    """流式写入基类"""

    def __init__(self, case_dir: str):
        self.case_dir = case_dir
        Path(case_dir).mkdir(parents=True, exist_ok=True)
        self.slice_index = 0
        self.metrics_buffer = []

    @abstractmethod
    def write_slice(self, slice_output: Dict, metrics: Dict = None) -> None:
        """写入单个切片"""
        pass

    def add_metrics(self, metrics: Dict) -> None:
        """添加指标"""
        self.metrics_buffer.append(metrics)

    @abstractmethod
    def finalize(self) -> None:
        """完成写入，保存最终指标"""
        pass


class StreamWriter(BaseStreamWriter):
    """
    方案 A: 即时流式存储

    每个切片生成后立即保存为独立文件
    优点: 内存占用最小 O(1)
    缺点: I/O 次数最多
    """

    def __init__(self, case_dir: str):
        super().__init__(case_dir)
        self.slices_dir = os.path.join(case_dir, 'slices')
        Path(self.slices_dir).mkdir(parents=True, exist_ok=True)

    def write_slice(self, slice_output: Dict, metrics: Dict = None) -> None:
        """立即保存单个切片"""
        slice_dir = os.path.join(self.slices_dir, f"slice_{self.slice_index:04d}")
        Path(slice_dir).mkdir(parents=True, exist_ok=True)

        # 保存数据
        self._save_npz(slice_dir, slice_output)

        # 保存指标（如果提供）
        if metrics is not None:
            metrics_file = os.path.join(slice_dir, 'metrics.json')
            with open(metrics_file, 'w') as f:
                json.dump(metrics, f, indent=2)
            self.add_metrics(metrics)

        self.slice_index += 1

    def _save_npz(self, slice_dir: str, slice_output: Dict) -> None:
        """保存 npz 文件"""
        data_np = {}
        for key, val in slice_output.items():
            if isinstance(val, torch.Tensor):
                data_np[key] = val.cpu().numpy()
            else:
                data_np[key] = val

        npz_path = os.path.join(slice_dir, 'data.npz')
        np.savez(npz_path, **data_np)

    def finalize(self) -> None:
        """保存汇总指标"""
        metrics_file = os.path.join(self.case_dir, 'metrics.json')
        with open(metrics_file, 'w') as f:
            json.dump(self.metrics_buffer, f, indent=2)


class BatchedStreamWriter(BaseStreamWriter):
    """
    方案 B: 批次流式存储 (推荐)

    收集 K 个切片后一次性保存
    优点: 平衡内存 O(K) 和 I/O 次数
    缺点: 需要合并来自多个文件的数据
    """

    def __init__(self, case_dir: str, batch_size: int = 10):
        super().__init__(case_dir)
        self.batch_size = batch_size
        self.batch_buffer = []
        self.batch_count = 0

    def write_slice(self, slice_output: Dict, metrics: Dict = None) -> None:
        """收集切片，达到 batch_size 时保存"""
        self.batch_buffer.append({
            'data': slice_output,
            'metrics': metrics
        })
        if metrics is not None:
            self.add_metrics(metrics)

        # 达到 batch_size 时保存
        if len(self.batch_buffer) >= self.batch_size:
            self._flush_batch()

    def _flush_batch(self) -> None:
        """保存当前 batch"""
        if not self.batch_buffer:
            return

        batch_dir = os.path.join(self.case_dir, f"batch_{self.batch_count:04d}")
        Path(batch_dir).mkdir(parents=True, exist_ok=True)

        # 保存所有切片数据
        batch_data = {}
        batch_metrics = []

        for i, item in enumerate(self.batch_buffer):
            slice_data = item['data']
            metrics = item['metrics']

            # 转换为 numpy
            slice_idx = self.slice_index - len(self.batch_buffer) + i
            for key, val in slice_data.items():
                if isinstance(val, torch.Tensor):
                    val = val.cpu().numpy()

                if key not in batch_data:
                    batch_data[key] = []
                batch_data[key].append(val)

            batch_metrics.append(metrics)

        # 保存为 npz
        data_for_save = {}
        for key, vals in batch_data.items():
            data_for_save[key] = np.stack(vals, axis=0)

        npz_path = os.path.join(batch_dir, 'batch_data.npz')
        np.savez(npz_path, **data_for_save)

        # 保存指标
        metrics_file = os.path.join(batch_dir, 'batch_metrics.json')
        with open(metrics_file, 'w') as f:
            json.dump(batch_metrics, f, indent=2)

        self.batch_buffer = []
        self.batch_count += 1

    def finalize(self) -> None:
        """保存剩余 batch 和汇总指标"""
        # 保存剩余的 batch
        self._flush_batch()

        # 保存全局指标
        metrics_file = os.path.join(self.case_dir, 'metrics_all.json')
        with open(metrics_file, 'w') as f:
            json.dump(self.metrics_buffer, f, indent=2)


class HDF5StreamWriter(BaseStreamWriter):
    """
    方案 C: HDF5 内存映射存储

    预分配 HDF5 文件，逐个切片写入
    优点: 零内存堆积，随机访问快
    缺点: 需要预知切片数

    使用示例:
        writer = HDF5StreamWriter(case_dir, num_slices=100, slice_shape=(1, 512, 512))
        for slice_output, metrics in slices:
            writer.write_slice(slice_output, metrics)
        writer.finalize()
    """

    def __init__(self, case_dir: str, num_slices: int, slice_shape: Tuple[int, ...] = (1, 512, 512)):
        super().__init__(case_dir)

        try:
            import h5py
            self.h5py = h5py
        except ImportError:
            raise ImportError("HDF5StreamWriter requires h5py. Install with: pip install h5py")

        self.num_slices = num_slices
        self.slice_shape = slice_shape
        self.h5_path = os.path.join(case_dir, 'case_data.h5')
        self._init_h5()

    def _init_h5(self) -> None:
        """初始化 HDF5 文件结构"""
        with self.h5py.File(self.h5_path, 'w') as f:
            # 创建数据集（预分配）
            f.create_dataset('ct', shape=(self.num_slices,) + self.slice_shape, dtype=np.float32)
            f.create_dataset('gt_pet', shape=(self.num_slices,) + self.slice_shape, dtype=np.float32)
            f.create_dataset('pred_pet', shape=(self.num_slices,) + self.slice_shape, dtype=np.float32)

            # 元数据
            f.create_dataset('keys', shape=(self.num_slices,), dtype=h5py.special_dtype(vlen=str))

    def write_slice(self, slice_output: Dict, metrics: Dict = None) -> None:
        """写入单个切片到 HDF5"""
        with self.h5py.File(self.h5_path, 'a') as f:
            # 写入数据
            for key in ['ct_in_pet_space', 'gt_pet', 'pred_pet']:
                if key in slice_output:
                    data = slice_output[key]
                    if isinstance(data, torch.Tensor):
                        data = data.cpu().numpy()

                    # 映射到 HDF5 key
                    h5_key = {
                        'ct_in_pet_space': 'ct',
                        'gt_pet': 'gt_pet',
                        'pred_pet': 'pred_pet'
                    }[key]

                    f[h5_key][self.slice_index] = data

            # 写入 key
            if 'key' in slice_output:
                f['keys'][self.slice_index] = slice_output['key']

        if metrics is not None:
            self.add_metrics(metrics)
        self.slice_index += 1

    def finalize(self) -> None:
        """完成 HDF5 写入和指标保存"""
        # 保存指标
        metrics_file = os.path.join(self.case_dir, 'metrics.json')
        with open(metrics_file, 'w') as f:
            json.dump(self.metrics_buffer, f, indent=2)

        # 打印 HDF5 文件信息
        with self.h5py.File(self.h5_path, 'r') as f:
            print(f"\n[HDF5] File created: {self.h5_path}")
            print(f"  Size: {os.path.getsize(self.h5_path) / 1e9:.2f} GB")
            print(f"  Datasets: {list(f.keys())}")


# 便利函数：选择合适的 writer
def create_stream_writer(case_dir: str,
                        writer_type: str = 'batch',
                        **kwargs) -> BaseStreamWriter:
    """
    工厂函数：创建流式写入器

    Args:
        case_dir: 输出目录
        writer_type: 'stream' (即时), 'batch' (批次), 'hdf5' (HDF5)
        **kwargs: 传给 writer 的参数

    Returns:
        BaseStreamWriter 实例

    Example:
        writer = create_stream_writer(case_dir, writer_type='batch', batch_size=10)
        writer.write_slice(slice_output, metrics)
        writer.finalize()
    """
    if writer_type == 'stream':
        return StreamWriter(case_dir)
    elif writer_type == 'batch':
        batch_size = kwargs.get('batch_size', 10)
        return BatchedStreamWriter(case_dir, batch_size=batch_size)
    elif writer_type == 'hdf5':
        num_slices = kwargs.get('num_slices')
        slice_shape = kwargs.get('slice_shape', (1, 512, 512))
        if num_slices is None:
            raise ValueError("HDF5StreamWriter requires 'num_slices' argument")
        return HDF5StreamWriter(case_dir, num_slices=num_slices, slice_shape=slice_shape)
    else:
        raise ValueError(f"Unknown writer_type: {writer_type}. "
                        f"Choose from: 'stream', 'batch', 'hdf5'")


if __name__ == '__main__':
    # 测试
    print("=" * 70)
    print("Case Mode Stream Writer Test")
    print("=" * 70)

    test_dir = '/tmp/test_case_writers'
    os.makedirs(test_dir, exist_ok=True)

    # 生成测试数据
    num_slices = 5
    slice_shape = (1, 64, 64)

    def generate_test_slice(idx):
        return {
            'ct_in_pet_space': torch.randn(1, *slice_shape),
            'gt_pet': torch.randn(1, *slice_shape),
            'pred_pet': torch.randn(1, *slice_shape),
            'key': f'slice_{idx}'
        }

    def generate_test_metrics(idx):
        return {
            'key': f'slice_{idx}',
            'mse': float(np.random.random()),
            'psnr': float(np.random.random() * 40),
            'ssim': float(np.random.random())
        }

    # 测试批次写入器
    print("\n[Test] BatchedStreamWriter with batch_size=2")
    writer = create_stream_writer(
        os.path.join(test_dir, 'case_batch'),
        writer_type='batch',
        batch_size=2
    )

    for i in range(num_slices):
        slice_data = generate_test_slice(i)
        metrics = generate_test_metrics(i)
        writer.write_slice(slice_data, metrics)
        print(f"  Wrote slice {i}")

    writer.finalize()
    print(f"✓ Saved to {os.path.join(test_dir, 'case_batch')}")

    # 测试即时写入器
    print("\n[Test] StreamWriter (immediate save)")
    writer = create_stream_writer(
        os.path.join(test_dir, 'case_stream'),
        writer_type='stream'
    )

    for i in range(num_slices):
        slice_data = generate_test_slice(i)
        metrics = generate_test_metrics(i)
        writer.write_slice(slice_data, metrics)
        print(f"  Wrote slice {i}")

    writer.finalize()
    print(f"✓ Saved to {os.path.join(test_dir, 'case_stream')}")

    # 测试 HDF5 写入器
    try:
        print("\n[Test] HDF5StreamWriter")
        writer = create_stream_writer(
            os.path.join(test_dir, 'case_hdf5'),
            writer_type='hdf5',
            num_slices=num_slices,
            slice_shape=slice_shape
        )

        for i in range(num_slices):
            slice_data = generate_test_slice(i)
            metrics = generate_test_metrics(i)
            writer.write_slice(slice_data, metrics)
            print(f"  Wrote slice {i}")

        writer.finalize()
        print(f"✓ Saved to {os.path.join(test_dir, 'case_hdf5')}")
    except ImportError as e:
        print(f"⚠ HDF5 test skipped: {e}")

    print("\n" + "=" * 70)
    print("All tests completed!")
    print("=" * 70)
