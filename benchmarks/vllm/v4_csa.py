"""Prepared C4A selector output to native global-map + FlashMLA decode."""
from types import SimpleNamespace
import torch
from benchmarks.vllm.v4_decode import Case as Window, pool


class Case(Window):
    def __init__(self,past,topk):
        raw=[min(128,n+1) for n in past]
        super().__init__(raw,None,[(n+1-r)%64 for n,r in zip(past,raw)])
        counts=[(p+1)//4 for p in past]
        self.extra,_,values,table=pool(counts,[0]*len(past),64,max(1,max(counts)))
        local=torch.full((len(past),topk),-1,dtype=torch.int32,device="cuda")
        physical=torch.full_like(local,-1)
        for i,n in enumerate(counts):
            ids=torch.randperm(n,device="cuda",dtype=torch.int32)[:topk]
            local[i,:len(ids)]=ids
            physical[i,:len(ids)]=table[i,ids.long()//64]*64+ids%64
        self.inputs.append((physical,values,[min(n,topk) for n in counts]))
        self.swa.tile_sched_c4a=self.sched
        self.swa.token_to_req_indices=torch.arange(len(past),dtype=torch.int32,device="cuda")
        self.layer.compress_ratio=4
        self.layer.topk_indices_buffer=local
        self.meta=SimpleNamespace(block_table=table,block_size=256)


class Prepared(Window):
    """Prepared local IDs with independently shuffled, private physical KV pages."""

    def __init__(self, past, local_indices, page_strides, seed, *, full_pool=False):
        raw = [min(128, n + 1) for n in past]
        super().__init__(raw, None, [(n + 1 - r) % 64 for n, r in zip(past, raw, strict=True)],
                         page_strides=(page_strides[0], None), seed=seed)
        pages = [range(((n + 1) // 4 + 63) // 64) for n in past] if full_pool else [
            sorted({i // 64 for i in row}) for row in local_indices]
        populated = [len(row) * 64 for row in pages]
        self.extra, _, values, packed = pool(populated, [0] * len(past), 64, max(1, max(populated)), page_strides[1])
        table = packed.new_full((len(past), max(1, (max(past) + 1) // 4 // 64 + 1)), -1)
        local = packed.new_full((len(past), 512), -1)
        physical = torch.full_like(local, -1)
        for i, (slots, ids) in enumerate(zip(pages, local_indices, strict=True)):
            table[i, list(slots)] = packed[i, :len(slots)]
            local[i, :len(ids)] = local.new_tensor(ids)
            row = local[i, :len(ids)]
            physical[i, :len(ids)] = table[i, row.long() // 64] * 64 + row % 64
        self.inputs.append((physical, values, [len(row) for row in local_indices]))
        self.swa.tile_sched_c4a = self.sched
        self.swa.token_to_req_indices = torch.arange(len(past), dtype=torch.int32, device="cuda")
        self.layer.compress_ratio = 4
        self.layer.topk_indices_buffer = local
        self.meta = SimpleNamespace(block_table=table, block_size=256)

    def use_indexer_output(self, local):
        """Bind the native selector's output buffer to a fixture with all pages provisioned."""
        table = self.meta.block_table
        valid = local >= 0
        slots = table.gather(1, local.clamp_min(0).long() // 64)
        if bool(torch.any(valid & (slots < 0))):
            raise ValueError("selected KV page was not provisioned")
        physical = torch.where(valid, slots * 64 + local % 64, -1)
        self.inputs[-1] = (physical, self.inputs[-1][1], valid.sum(1).tolist())
        self.layer.topk_indices_buffer = local

    def map_indices(self):
        from vllm.models.deepseek_v4.common.ops.cache_utils import compute_global_topk_indices_and_lens

        return compute_global_topk_indices_and_lens(self.layer.topk_indices_buffer, self.swa.token_to_req_indices,
                                                    self.meta.block_table, 64, self.swa.is_valid_token)

    def verify(self):
        mapped, lengths = self.map_indices()
        expected, _, counts = self.inputs[-1]
        torch.testing.assert_close(mapped, expected)
        torch.testing.assert_close(lengths, lengths.new_tensor(counts))
        return super().verify()
