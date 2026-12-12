"""V4.1 FlashMLA prepared decode with MXFP8 SWA and NVFP4 compressed KV."""
from math import ceil
from attention_sim.hardware.loader import load,read_profile
from attention_sim.paths.deepseek_v4.prepared_decode import demands, shape
from attention_sim.problem import integer


def predict(spec,base_path=None,profile_path=None):
    if spec.get("family")!="deepseek_v41":
        raise ValueError("expected DeepSeek V4.1")
    s=dict(spec,family="deepseek_v4",variant="swa")
    ratio=s.pop("compress_ratio")
    if type(ratio) is not int or ratio not in (0,1,2):
        raise ValueError("V4.1 uses SWA, C1 or C2 here")
    k=integer(s.pop("topk",512),"topk")
    target=s.pop("target_spec","b200")
    _,past=shape(s)
    if k not in (128,512,1024,2048) or len(past)>128 or max(past)>=1048576:
        return dict(status="unsupported",reason="unsupported topk, batch or context")
    p=read_profile("v4_decode.json",profile_path); base=load(base_path)
    if p["base_id"]!=base["id"]:
        raise ValueError("incompatible fixed-kernel profile")
    platform=read_profile("dsa_portable.json")
    tgt=platform["targets"].get(target)
    if tgt is None:
        raise ValueError("unknown SM100 target")
    src=platform["targets"]["b200"]
    window=[min(n+1,128) for n in past]
    count=[min((n+1)//ratio,k) if ratio else 0 for n in past]
    rates=p["packed_bytes_per_us"]
    requested=sum(window)*528+sum(count)*288
    bw=(tgt["dram_bytes_s"]/src["dram_bytes_s"] if requested>tgt["l2_bytes"] else tgt["sm"]/src["sm"])
    effective={"swa":rates["swa"]*584/528*bw,"hca":rates["hca"]*584/288*bw}
    route,splits,main,merge=demands(window,count,k if ratio else 0,tgt["sm"],effective)
    # Tile rate at equal issued BF16 work per head, normalized per target SM.
    main[1]*=(src["dense_bf16_flops_s"]/src["sm"])/(tgt["dense_bf16_flops_s"]/tgt["sm"])
    pars=platform["parameters"]
    stages=dict(sparse_attention=sum(x*y for x,y in zip(main,p[route],strict=True)),
                combine=sum(x*y for x,y in zip(merge,p["merge"],strict=True)) if route=="split" else 0.,
                map_indices=pars["map_start_us"]+len(past)*ceil(k/1024)/pars["map_rows_us"] if ratio else 0.)
    return dict(status="estimated",family="deepseek_v41",boundary="core",target_spec=target,
                latency_us=sum(stages.values()),service_us=stages,route=route,splits_per_request=splits,
                selected_entries=count,window_entries=window,packed_read_bytes=requested,profile_id=p["id"],
                new_calibrated_parameters=0,scope="prepared layer-local indices, fresh SWA, fixed FlashMLA")
