"""Observe detached CUTLASS phases without changing the timed baseline kernels."""

from pathlib import Path
import re


def _read(source, build, name):
    target = build / "collective" / name
    target.parent.mkdir(exist_ok=True)
    return target, (target if target.exists() else source / "collective" / name).read_text()


def _timed(stage, statement, lane="(threadIdx.x & 31) == 0"):
    return (
        "{ auto at = attention_probe::timestamp(); " + statement +
        f" if (attention_probe::selected() && ({lane})) "
        f"attention_probe::record(attention_probe::{stage}, at); }}"
    )


def instrument(text, source, build, route, *, isolate_mma):
    name = (
        "sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp" if route == "prefill"
        else "sm100_fmha_gen_mainloop_warpspecialized.hpp"
    )
    target, mainloop = _read(source, build, name)
    if isolate_mma:
        mainloop, count = re.subn(
            r"gemm_(?:reset_)?zero_acc\(mma_(qk|pv_ts),[^;]+;",
            lambda m: f"attention_probe::mma(attention_probe::"
            f"{'Qk' if m[1] == 'qk' else 'Pv'}, [&] {{ {m[0]} }});",
            mainloop,
        )
        if count != 8:
            raise ValueError(f"unexpected MMA call sites: {count}")
    load = "copy(tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADrS);"
    score = mainloop.index(load)
    mainloop = mainloop[:score] + _timed(
        "ScoreRead", load + ' asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");',
    ) + mainloop[score + len(load):]
    anchor = "    if constexpr (need_apply_mask)"
    if anchor not in mainloop:
        anchor = "    ElementQK old_row_max = 0,"
    soft = mainloop.index(anchor, score)
    mainloop = mainloop[:soft] + "    auto online_begin = attention_probe::timestamp();\n" + mainloop[soft:]
    release = "pipeline_s.consumer_release(pipeline_s_consumer_state);"
    at = mainloop.index(release, soft) + len(release)
    mainloop = mainloop[:at] + """
    if (attention_probe::selected() && (threadIdx.x & 31) == 0)
      attention_probe::record(attention_probe::OnlineToP, online_begin);
    auto stats_begin = attention_probe::timestamp();
""" + mainloop[at:]
    end = mainloop.index("    if (final_call)", at)
    mainloop = mainloop[:end] + """
    if (attention_probe::selected() && (threadIdx.x & 31) == 0)
      attention_probe::record(attention_probe::FinalStats, stats_begin);
""" + mainloop[end:]
    wait = "pipeline_kv.consumer_wait(pipeline_kv_consumer_state);"
    mainloop = mainloop.replace(wait, _timed("KvWait", wait))
    loader_name = f"sm100_fmha_load_{'tma' if route == 'prefill' else 'cpasync'}_warpspecialized.hpp"
    target.write_text(mainloop.replace(f'#include "collective/{loader_name}"', f'#include "{loader_name}"'))
    target = build / "collective" / loader_name
    loader = (source / "collective" / loader_name).read_text()
    if route == "prefill":
        loader, count = re.subn(
            r"copy\(params\.tma_load_[kv]\.with[^;]+;",
            lambda m: _timed("CopyIssue", m[0], "true"), loader,
        )
    else:
        anchor = "pipeline_kv.producer_acquire(state);"
        loader = loader.replace(anchor, anchor + "\n      auto copy_begin = attention_probe::timestamp();")
        marker = "\n    };"
        count = 0
        for key in ("load_k", "load_v"):
            end = loader.index(marker, loader.index(f"auto {key} ="))
            loader = loader[:end] + """
      if (attention_probe::selected() && (threadIdx.x & 31) == 0)
        attention_probe::record(attention_probe::CopyIssue, copy_begin);
""" + loader[end:]
            count += 1
    if count != (4 if route == "prefill" else 2):
        raise ValueError(f"unexpected copy call sites: {count}")
    target.write_text(loader)
    text = text.replace('    std::cout << "samples_us";',
                        '    attention_probe::reset();\n    std::cout << "samples_us";', 1)
    text = text.replace("    std::sort(samples.begin(), samples.end());",
                        "    attention_probe::print();\n    std::sort(samples.begin(), samples.end());", 1)
    return Path(__file__).with_suffix(".inc").read_text() + "\n" + text
