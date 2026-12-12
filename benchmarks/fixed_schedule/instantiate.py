"""Specialize pinned CUTLASS example 77 without modifying the source checkout."""

import sys
import re
from pathlib import Path

target_name, source, destination = sys.argv[1:]
route = target_name.split("_")[0]
build = Path(destination).parent
build.mkdir(parents=True, exist_ok=True)
text = Path(source).read_text()
if route == "prefill":
    begin = text.index("  auto with_mask =")
    end = text.index("#endif", begin)
    text = (
        text[:begin]
        + """
  if (options.d != 128 || !options.causal || options.causal_q_begin ||
      options.persistent || options.varlen) return 2;
  FwdRunner<false, Shape<_256,_128,_128>, void, CausalMask<false>,
            Option<Tag::kIsPersistent, false_type>> runner;
  print_result("bf16 causal 256x128 individual", runner.run(options, hw_info), true);
"""
        + text[end:]
    )
else:
    # Upstream chooses the KV buffer depth for 8-bit operands.
    header = Path("collective/sm100_fmha_gen_mainloop_warpspecialized.hpp")
    original = (Path(source).parent / header).read_text()
    formula = "StageCountKV = 256 * 11 / get<1>(TileShape{})"
    assert original.count(formula) == 1
    target = Path(destination).parent / header
    target.parent.mkdir(exist_ok=True)
    wide = target_name.startswith(("decode_wide_", "decode_fp8_"))
    target.write_text(original.replace(formula, f"StageCountKV = {2 if wide else 8}"))
    begin = text.index("  if (options.d == 128)", text.index("#define RUN("))
    end = text.index("#endif", begin)
    text = (
        text[:begin]
        + """
  if (options.d != 128 || !options.cache_only || options.varlen) return 2;
  RUN(UMMA_I, 128, 64, 128, 1, 1, 1);
"""
        + text[end:]
    )
    if wide:
        text = text.replace("RUN(UMMA_I, 128, 64, 128, 1, 1, 1);", "RUN(UMMA_I, 128, 256, 128, 1, 1, 1);")
    text = text.replace(
        "using Element = cutlass::float_e5m2_t;", "using Element = cutlass::bfloat16_t;"
    )
text = text.replace(
    "using Element = cutlass::half_t;", "using Element = cutlass::bfloat16_t;"
)
text = text.replace(
    "using ElementOut = cutlass::half_t;", "using ElementOut = cutlass::bfloat16_t;"
)
assert "using Element = cutlass::bfloat16_t;" in text
if "_fp8_" in target_name:
    text = text.replace("using Element = cutlass::bfloat16_t;", "using Element = cutlass::float_e4m3_t;")
    text = text.replace("bf16 causal 256x128 individual", "e4m3 causal 256x128 individual")
text = text.replace("main_single(argc, args);", "return main_single(argc, args);")
if target_name.endswith(("_pipe", "_common")):
    # AB07 compound: emit a bounded BF16 operand from QK, without mask,
    # exponentiation, row reductions or online normalization.
    suffix = (
        "gen_mainloop_warpspecialized"
        if route == "decode"
        else "fwd_mainloop_tma_warpspecialized"
    )
    header = Path("collective") / f"sm100_fmha_{suffix}.hpp"
    local = build / header
    original = (
        local if local.exists() and route == "decode" else Path(source).parent / header
    ).read_text()
    start = original.index("    if constexpr (need_apply_mask)")
    end = original.index("    Tensor tTMEM_STOREVrS", start)
    original = (
        original[:start]
        + """
    ElementQK old_row_max = 0, row_max_safe = 0;
    row_max = 0;
"""
        + original[end:]
    )
    start = original.index("      float2 in = make_float2(", start)
    end = original.index("      Array<ElementQK, kConversionsPerStep> in_conv;", start)
    original = original[:start] + original[end:]
    start = original.index("    ElementQK acc_scale =", start)
    end = original.index("    if (final_call)", start)
    original = original[:start] + "    row_sum = 1;\n" + original[end:]
    local.parent.mkdir(exist_ok=True)
    local.write_text(original)
start = text.index("    cudaEvent_t events[2];")
start = text.index("\n    }", start) + len("\n    }")
end = text.index(
    "    double flops;" if route == "prefill" else "    double bytes;", start
)
timer = Path(__file__).with_name("graph_timer.inc").read_text()
if target_name.endswith("_resource_counters"):
    timer = timer.replace(
        "      check(cudaEventRecord(events[0], stream));",
        """      if (!i) { check(cudaStreamSynchronize(stream)); check(cudaProfilerStart()); }
      check(cudaEventRecord(events[0], stream));""",
        1,
    )
    timer = timer.replace(
        "      check(cudaEventSynchronize(events[1]));",
        "      check(cudaEventSynchronize(events[1]));\n      if (!i) check(cudaProfilerStop());",
        1,
    )
text = text[:start] + "\n" + timer + "\n" + text[end:]
if target_name.endswith(("_stats", "_common")):
    suffix = (
        "gen_mainloop_warpspecialized"
        if route == "decode"
        else "fwd_mainloop_tma_warpspecialized"
    )
    header = Path("collective") / f"sm100_fmha_{suffix}.hpp"
    local = build / header
    original = (
        local
        if local.exists() and (route == "decode" or target_name.endswith("_common"))
        else Path(source).parent / header
    ).read_text()
    # Isolate QK -> row stats -> TMEM handoff. Preserve producer V traffic and
    # barrier arrivals. No P*V instruction, no access to uninitialized O.
    original, count = re.subn(
        r"gemm_(?:reset_)?zero_acc\(mma_pv_ts,[^;]+;", "/* omitted PV */", original
    )
    assert count == 4, count
    original, count = re.subn(
        r"copy\(tiled_tmem_load, tTMEM_LOADtO[^,]*, ([A-Za-z0-9_]+)\);",
        r"fill(\1, 1.0f);",
        original,
    )
    assert count in (2, 3), count
    local.parent.mkdir(exist_ok=True)
    local.write_text(original)
entry = "int main(int argc, char const **args) {"
if target_name.endswith("_resource_counters"):
    text = "#include <cuda_profiler_api.h>\n" + text
elif "_resource_" in target_name:
    from resource_probe import instrument

    text = instrument(text, Path(source).parent, build, route,
                      isolate_mma=target_name.endswith("_pipe"))
text = text.replace(
    "using namespace cute;",
    Path(__file__).with_name("eviction.inc").read_text() + "\nusing namespace cute;",
    1,
)
text = text.replace(
    entry, entry + "\n" + Path(__file__).with_name("batch_main.inc").read_text()
)
Path(destination).write_text("#include <sstream>\n" + text)
