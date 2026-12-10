"""Prepared head128 FlashMLA sparse core with explicit physical KV row reuse."""
from attention_sim.hardware.loader import read_profile
from attention_sim.microarch import dsa_portable
from attention_sim.problem import integer


def exposed_service(rows,k,distinct,hw,capacity_share,fraction):
    # Query/output, fixed index buffers and latent KV compete in the same L2.
    io=rows*(dsa_portable.IO+4*2048+4)
    payload=distinct*576*2
    pressure=(io+payload)/hw["l2_bytes"]
    missed=max(0.,min(1.,(pressure-capacity_share)/(1-capacity_share)))
    return fraction*missed*payload/(hw["dram_bytes_s"]/1e6)


def predict(spec,path=None):
    if (spec.get("boundary")!="physical_sparse_core" or set(spec)-{
        "family","boundary","rows","valid_keys","distinct_kv_rows","shuffled","target_spec","layout","page_size"}):
        raise ValueError("requires explicit uniform-valid-count prepared DSA sparse core")
    n=integer(spec["rows"],"rows");k=integer(spec["valid_keys"],"valid_keys")
    distinct=integer(spec["distinct_kv_rows"],"distinct_kv_rows")
    shuffle=spec.get("shuffled",False)
    if type(shuffle) is not bool or not k<=distinct<=n*k:raise ValueError("invalid physical rows or permutation")
    if n>148 or k>2048:return dict(status="unsupported",reason="prepared sparse core envelope 148 queries, 2048 slots")
    base=read_profile("dsa_portable.json");sku,hw=dsa_portable.resolve(base,spec.get("target_spec","b200"))
    p=read_profile("dsa_reuse.json",path)
    if p["kind"]!="dsa_physical_reuse":raise ValueError("wrong physical reuse profile")
    # Use the shared-latent kernel as the overlap baseline. The additional
    # exposed service is independently measured on the resource worker.
    anchor=dsa_portable.simulate([k]*n,k,0. if shuffle else 1.,base["targets"]["b200"],hw,base["parameters"])
    def penalty(d):return exposed_service(n,k,d,hw,p["resident_fraction"],p["exposed_fraction"])
    extra=max(0.,penalty(distinct)-penalty(k))
    return dict(status="estimated",family="dsa",route="flash_mla_sparse_fwd",boundary="physical_sparse_core",
                target_spec=sku,latency_us=anchor["attention_us"]+extra,distinct_kv_rows=distinct,
                service_us=dict(shared_attention=anchor["attention_us"],exposed_kv_refill=extra),
                profile_id=p["id"],base_profile_id=base["id"],new_calibrated_parameters=2,
                scope="fixed 128 query heads, BF16 latent 576 and V=512, supplied physical indices, no remap")
