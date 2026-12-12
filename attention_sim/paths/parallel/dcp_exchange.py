"""NVLink collective service interpolated between independently measured payloads."""
from math import log2
from attention_sim.hardware.loader import read_profile
from attention_sim.paths.parallel import dcp


def predict(s,path=None):
    result=dcp.predict(s,path)
    if result["status"]!="estimated":return result
    p=read_profile("dcp_exchange.json")
    points=p["samples"]
    payload=result["send_buffer_bytes"]
    if payload<=points[0][0]:
        exchange=points[0][1]
    else:
        pair=next(((a,b) for a,b in zip(points,points[1:]) if payload<=b[0]),(points[-2],points[-1]))
        a,b=pair
        exchange=a[1]+(b[1]-a[1])*log2(payload/a[0])/log2(b[0]/a[0])
    stages=dict(result["service_us"],exchange=exchange)
    return dict(result,service_us=stages,latency_us=sum(stages.values()),exchange_profile_id=p["id"],
                calibrated_active=result["calibrated_active"]-2+(1 if payload<=points[0][0] else 2))
