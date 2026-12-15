"""Out-of-band worker metadata for the native V4.1 timing protocol."""

from math import ceil
from unittest.mock import patch

import pynvml as nv
import torch

from benchmarks.vllm import v41_worker_module as native


class WaveAudit(native.ModuleAudit):
    def attention_sim_wave_device(self):
        nv.nvmlInit()
        uid = "GPU-" + str(torch.cuda.get_device_properties(0).uuid)
        self._wave_device = nv.nvmlDeviceGetHandleByUUID(uid)
        return uid

    def attention_sim_wave_timing(self, roles):
        # Observe the original sampler only after its last event has completed.
        sample = native.sample
        captured = {}
        batch, attn, _ = self._v41_decode
        layers = self._layers()
        gpu = self._wave_device
        b = batch.num_reqs
        past = batch.num_computed_tokens_np[:b].tolist()

        def timed(op):
            values = sample(op)
            role = roles[len(captured)]
            layer = layers[role]
            stats = {
                "sm_mhz": nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_SM),
                "mem_mhz": nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_MEM),
                "power_mw": nv.nvmlDeviceGetPowerUsage(gpu),
                "temp_c": nv.nvmlDeviceGetTemperature(gpu, nv.NVML_TEMPERATURE_GPU),
            }
            meta = attn[layer.swa_cache_layer.prefix]
            slots = meta.decode_swa_indices[:b].reshape(b, -1).tolist()
            stats["swa_pages"] = [sorted({s // 32 for s in row if s >= 0}) for row in slots]
            ratio = layer.compress_ratio
            if ratio:
                native.selected_rows(layer, past)
                table = attn[layer.compressed_cache_prefix].block_table[:b].tolist()
                stats["pages"] = [
                    r[: ceil(((n + 1) // ratio) / (128 // ratio))] for r, n in zip(table, past, strict=True)
                ]
                stats["indices"] = [
                    [i for i in row if i >= 0] for row in layer.topk_indices_buffer[:b].tolist()
                ]
            captured[role] = stats
            return values

        with patch.object(native, "sample", timed):
            rows = self.attention_sim_v41_module(roles)
        for role in roles:
            rows[role]["witness"] = captured[role]
        return rows
