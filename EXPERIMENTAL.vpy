import dataclasses
import datetime
from fractions import Fraction
import inspect
import os
import time
import traceback
import vapoursynth as vs

core = vs.core
_UV_KW = {}

# === Quick Config (Adaptive Hybrid v16.48.12: Golden 4.26 + Fixed AdaptiveGov/ShotProfiles + Golden Ink-Only Lock) ===
StaticRifeMaxH = 832                # 1472x832 (mod-64, 1.2247 MP) -> 0-drop headroom beside Anime4K on 6 GB VRAM
GpuBudgetMPs = 48.0                 # 48.0 * 0.98 = 47.04 MP/s -> keeps 3s budget governor active cleanly
Static2s = "full"                   # "full" (3 inf: 0.25,0.5,0.75) | "balanced" (2 inf) | "half" (1 inf) | "off"
Static3s = "F5"                     # "F5" (5 inf: 1/6,2/6,0.5,4/6,5/6) | "R4" (4 inf: 0.2,0.4,0.6,0.8) | "H2" (2 inf) | "off"
TsukeMode = "S4"                    # "S4" (4 inf: [0, 0.5(+1), 0, 0.25(+2), 0.5(+1), 0.75(+1)]) | "F5" (5 inf)
PlainPan3Mode = "duty"              # "duty" (first-pan F + 1/N F + R) | "steady" (pure R, 0 F/R pulse) | "full" (pure F)
LimbRestrain = 0.50                 # 0.50 = golden 426 default; set 1.0 (uniform t) if testing UseNeoRIFE=True
StaticLockMode = "both"             # "off" | "main" | "static" | "both"
StaticLockStyle = "golden"          # "golden" (fast binary ink-only MaskedMerge; prevents soft-lock double hands & drops)
AdaptiveGov = True                  # True: cadence confidence + hysteresis memory choose F5 vs R4 cleanly at cel boundary
ShotProfiles = True                 # True: classify 0=Hold/Cut, 1=Acting, 2=Pan, 3=Action1s, 4=FX
DiagHUD = False                     # True: live zero-GIL self-diagnosing OSD + StaticLock pixel-lock % (LKAverage)
TsukeDebug = False                  # True: appends detailed detector/mask props when DiagHUD or TsukeDebug is on
DebugLog = True
LogPath = r"C:\Users\PC\Downloads\rife_debug.log"

# --- Hybrid Model & NeoRIFE Settings ---
ModelID = 426                       # RIFE 4.26 (occlusion-gated -> cleanly separates moving limbs across detailed static faces)
FallbackModelID = 4251
UseNeoRIFE = True                  # False = RIFEMerge(426) on both lanes; True = NeoRIFE ONNX on NeoRIFELanes
NeoRIFELanes = "static"             # "static" | "main" | "both" | "off" (used only when UseNeoRIFE=True)
NeoRIFEPath = r"vs-plugins\models\55ai\NeoRIFE_v1_5_fp16_nogate.onnx"
NeoRIFEInvertT = False              # flips NeoRIFE mask only (post-limb-restraint); RIFEMerge fallback is uninverted

# --- Adaptive Governor & Guard Knobs ---
FadeGuard = False                   # False prevents brightness-shifting pans from dropping pan cadence (True enables IsFade guard)
FlashCopy = False                   # False prevents white anime impacts/effects from stuttering with 24fps source copies
BlurSpikeMinCov = 0.0               # 0.0 keeps subtle 1.0x-1.5x localized acting active (0.002+ suppresses weak acting into dup holds)
SubIgnoreBottomPct = 0.0            # 0.0 = full frame; set 0.06 only if hardsubbed karaoke/captions cause false triggers

RifeMaxH = 1080
MainLaneImpl = "merge"
StaticMaxH = 960
StaticScale = 1.0
AlignMod64 = True
PreserveAspectInInference = True
Force8BitOutput = False
OutputDither = "auto"

BudgetHeadroom = 0.98
Budget3sGuard = True                # governor: F5 over budget -> tsuke S(4) | plain Pan3 F/R duty | non-pan R(4)
Budget2sGuard = "tsuke"             # "tsuke" | "all" | True | False
ConfF5Min = 0.45                    # AdaptiveGov: CadenceConf attack floor to run F(5) instead of R(4)
ConfF5ActingMin = 0.55              # AdaptiveGov + ShotProfiles: tighter F(5) floor when plateau line-boil > CloseupRawThresh
ConfF5ExitMin = 0.62                # Temporal Confidence Memory: hysteresis bar before recovering R(4) -> F(5)
R4Exact = False                     # False = golden uniform [0.2,0.4,0.6,0.8] R4 slots (True causes 0->0->1/3 2x speed-jump)
FXCopySig = False                   # False = never copy FX frames (prevents false 0.2s copy stalls on uneven acting steps)
Force3sGovernor = True              # True: 3s governor active beside Anime4K so sustained F(5) never runs uncapped
PanSustainMPs = 40.0                # sustained static-lane MP/s allowed on 3s pans under forced governor
GovStdDuty = 0                      # 0 = steady uniform R(4) on 3s acting holds (prevents 1-in-3 F5<->R4 cadence flips)
MainDwell = True                    # True: isolated 1-frame main-lane picks fall to static lane (stops dual-engine hitches)

RestrainDiv = 8
RestrainD0 = 16
RestrainD1 = 64
RestrainPanCoverage = 0.25

StaticLockTol = 3.5                 # 8-bit luma tolerance to count stationary ink between A and B
StaticLockEdge = 12.0               # 8-bit luma edge contrast threshold to target lineart
StaticLockChroma = True             # lock U/V under the same stationary-ink predicate
MainEdgeSharpen = 0.0
StaticEdgeSharpen = 0.10

VSThreads = 8                       # 8 avoids excess threads parking on two single-stream TRT engines
VSCacheMB = 1536
UseTrtRtx = False
MainNumStreams = 1
StaticNumStreams = 1
MainCudaGraph = "auto"              # "auto" (True for mod-64 426, False for 4251/NeoRIFE main on 6 GB VRAM) | True | False
StaticCudaGraph = True
WorkspaceMB = 256
BuilderOptLevel = 4
TilingOptLevel = 0
L2LimitForTiling = -1
MaxAuxStreams = 0
UseTF32 = True
UseFP16 = True
StaticShape = True
ShortPath = True
MainResizer = "Spline36"
StaticDownResizer = "CatmullRom"
StaticUpResizer = "CatmullRom"
ChromaKernel = "catmull"

# --- Golden 128x72 Detector Thresholds (identical to v16.48.1-426) ---
StaticThresh = 0.0075
MoveThresh = 0.0075
ActiveStaticThresh = 0.0038
CloseupRawThresh = 0.0095
CloseupBlurFloor = 0.0025
Bridge4s = True
MainRunThresh = 0.052
MainMotionThresh = 0.075
DupMaxStep = 0.125
OrbitMaxStep = 0.135
PanStepMinCov = 0.14
SceneChangeThresh = 0.145
PanInertiaThresh = 0.055
HardCutThresh = 0.220
OrbitCutCeiling = 0.300
UseSCDetect = True
SCDetectThresh = 0.14
StrictCadenceOnly = True
AntiPingPong1s = True
SkipStaticRife = True
PanRouteToStatic = True
PanMinCoverage = 0.25
PanHysteresisCov = 0.18
PanPixThresh = 0.012
PanMinDiff = 0.012
CloseupCov = 0.14
CloseupDiff = 0.015
OrbitStepCadence = True
TsukePanCadence = True
TsukePulseRatio = 1.30
TsukePulseGap = 0.004
TsukeBaseMin = 0.004
TsukeSteady = 0.50
TsukeParallax = True

EngineCacheDir = os.path.join(
    os.environ.get("LOCALAPPDATA", os.path.dirname(os.path.abspath(__file__))),
    "vsmlrt_trt_cache",
)


def _log(msg: str):
    if not DebugLog:
        return
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    try:
        with open(LogPath, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] {msg}\n")
    except Exception:
        pass


def _init_log():
    if not DebugLog:
        return
    try:
        os.makedirs(os.path.dirname(LogPath), exist_ok=True)
        with open(LogPath, "w", encoding="utf-8") as f:
            now = datetime.datetime.now()
            f.write(f"RIFE DEBUG LOG v16.48.12-AdaptiveHybrid (Golden 4.26 + Fixed AdaptiveGov + Golden Lock)  {now.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"[{now.strftime('%H:%M:%S')}] script file: {globals().get('__file__')}\n")
            f.write(f"[{now.strftime('%H:%M:%S')}] {core.version()}\n")
    except Exception:
        pass


def _accepted_keys(fn):
    keys = set()
    try:
        if dataclasses.is_dataclass(fn):
            keys.update(f.name for f in dataclasses.fields(fn))
        else:
            for name, param in inspect.signature(fn).parameters.items():
                if param.kind == inspect.Parameter.VAR_KEYWORD:
                    return None
                elif param.kind != inspect.Parameter.VAR_POSITIONAL:
                    keys.add(name)
    except (TypeError, ValueError):
        return None
    return keys or None


def _filter_kwargs(fn, kwargs: dict) -> dict:
    allowed = _accepted_keys(fn)
    if allowed is None:
        return kwargs
    return {k: v for k, v in kwargs.items() if k in allowed}


def _call_filtered(fn, *args, **kwargs):
    return fn(*args, **_filter_kwargs(fn, kwargs))


def _resolve_onnx_path(rel_or_abs: str):
    p = os.path.expanduser(rel_or_abs)
    if os.path.isabs(p) and os.path.isfile(p):
        return p
    here = os.path.dirname(os.path.abspath(globals().get("__file__", ".")))
    cur = here
    for _ in range(8):
        cand = os.path.join(cur, rel_or_abs)
        if os.path.isfile(cand):
            return cand
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    fallback_abs = os.path.join(r"C:\Users\PC\Downloads\mpv-cHiDeNoise-AI_3_8", rel_or_abs)
    if os.path.isfile(fallback_abs):
        return fallback_abs
    return None


def _scaled_dims(w: int, h: int, max_h: int, align64: bool):
    if max_h <= 0 or h <= max_h:
        return (w - (w % 2), h - (h % 2))
    th = float(max_h)
    tw = w * th / h
    if align64:
        return (max(64, int(round(tw / 64.0)) * 64), max(64, int(round(th / 64.0)) * 64))
    return (max(64, int(round(tw / 2.0)) * 2), max(64, int(round(th / 2.0)) * 2))


def _padded_mp(wh, align: int = 64):
    pw = -(-wh[0] // align) * align
    ph = -(-wh[1] // align) * align
    return pw * ph / 1e6


def _fit_dims_even(src_w: int, src_h: int, canvas_w: int, canvas_h: int, preserve: bool = True):
    if not preserve:
        return (canvas_w - (canvas_w % 2), canvas_h - (canvas_h % 2))
    if min(src_w, src_h, canvas_w, canvas_h) <= 0:
        raise ValueError("Aspect-fit dimensions must be positive")
    scale = min(canvas_w / float(src_w), canvas_h / float(src_h))
    fit_w = max(2, min(canvas_w - (canvas_w % 2), int(round(src_w * scale / 2.0)) * 2))
    fit_h = max(2, min(canvas_h - (canvas_h % 2), int(round(src_h * scale / 2.0)) * 2))
    return (fit_w, fit_h)


def _canvas_borders(fit_wh, canvas_wh):
    dw = canvas_wh[0] - fit_wh[0]
    dh = canvas_wh[1] - fit_wh[1]
    if dw < 0 or dh < 0:
        raise ValueError(f"Content {fit_wh} exceeds inference canvas {canvas_wh}")
    left = dw // 2
    top = dh // 2
    return (left, top, dw - left, dh - top)


def _pad_to_canvas(clip, canvas_w: int, canvas_h: int, borders):
    left, top, right, bottom = borders
    if not any(borders):
        return clip
    if clip.width + left + right != canvas_w or clip.height + top + bottom != canvas_h:
        raise ValueError("Padding geometry does not match requested inference canvas")
    return core.resize.Point(
        clip,
        width=canvas_w,
        height=canvas_h,
        src_left=-left,
        src_top=-top,
        src_width=canvas_w,
        src_height=canvas_h,
    )


def _crop_borders(clip, borders):
    left, top, right, bottom = borders
    if not any(borders):
        return clip
    return core.std.Crop(clip, left=left, top=top, right=right, bottom=bottom)


def _pad_mod(clip, pad_w: int, pad_h: int):
    if pad_w == 0 and pad_h == 0:
        return clip
    pw = clip.width + pad_w
    ph = clip.height + pad_h
    return core.resize.Point(
        clip, width=pw, height=ph, src_left=0, src_top=0, src_width=pw, src_height=ph
    )


def _crop_mod(clip, pad_w: int, pad_h: int):
    if pad_w == 0 and pad_h == 0:
        return clip
    return core.std.Crop(clip, right=pad_w, bottom=pad_h)


def _resize_clip(clip, width, height, fmt, resizer, matrix_in_s=None, matrix_s=None, dither_type=None):
    kwargs = {"width": width, "height": height, "format": fmt}
    if matrix_in_s is not None:
        kwargs["matrix_in_s"] = matrix_in_s
    if matrix_s is not None:
        kwargs["matrix_s"] = matrix_s
    if dither_type is not None:
        kwargs["dither_type"] = dither_type
    kwargs.update(_UV_KW)
    if clip.width == width and clip.height == height:
        return core.resize.Bilinear(clip, **kwargs)
    if resizer == "Bilinear":
        return core.resize.Bilinear(clip, **kwargs)
    if resizer == "Lanczos":
        return core.resize.Lanczos(clip, filter_param_a=3, **kwargs)
    if resizer == "CatmullRom":
        return core.resize.Bicubic(clip, filter_param_a=0.0, filter_param_b=0.5, **kwargs)
    if resizer == "Bicubic":
        return core.resize.Bicubic(clip, **kwargs)
    return core.resize.Spline36(clip, **kwargs)


def _apply_luma_recovery(clip, strength: float):
    if strength <= 0.0:
        return clip
    expr_y = (
        f"x[0,-1] n! x[0,1] s! x[-1,0] w! x[1,0] e! "
        f"x n@ min s@ min w@ min e@ min lo! "
        f"x n@ max s@ max w@ max e@ max hi! "
        f"x dup n@ s@ + w@ + e@ + 0.25 * - {strength:.4f} * + "
        f"lo@ max hi@ min"
    )
    return core.akarin.Expr(clips=[clip], expr=[expr_y, "", ""])


def _shift_forward(clip, n: int):
    length = clip.num_frames
    if n <= 0 or length <= 1:
        return clip
    if n >= length:
        return clip[-1] * length
    return clip[n:] + clip[-1] * n


def _shift_backward(clip, n: int):
    length = clip.num_frames
    if n <= 0 or length <= 1:
        return clip
    if n >= length:
        return clip[0] * length
    return clip[0] * n + clip[:-n]


def _audit_config(
    raw_use_neo, neo_lanes, neo_onnx, has_vs_inf, use_neo_any, use_neo_main, use_neo_static, neo_invert_t,
    model_id, stat_wh, stat_align, gov3_on, mode2, mode3,
    plain_pan3_mode, budget_2s_guard, tsuke_on, limb_restrain,
    bridge_4s, strict_cadence, skip_static_rife, anti_pingpong_1s,
    pan_route_static, main_cuda_graph, static_cuda_graph,
    static_lock_mode, static_lock_style, blur_min_cov, diag_hud, adaptive_gov, shot_profiles,
    force_gov3=False, duty_3s=0, pan_cap=0.0, std_duty=0, main_dwell=False,
):
    notes = []
    if raw_use_neo and neo_lanes == "off":
        notes.append("CONFLICT: UseNeoRIFE=True ignored because NeoRIFELanes='off'.")
    elif raw_use_neo and not has_vs_inf:
        notes.append("CONFLICT: UseNeoRIFE=True disabled because vsmlrt.inference is missing.")
    elif raw_use_neo and not neo_onnx:
        notes.append(f"FALLBACK: NeoRIFE ONNX not found; static lane switches to RIFEMerge({model_id}) padded mod-{stat_align}.")
    if neo_invert_t and not use_neo_any:
        notes.append("REDUNDANT: NeoRIFEInvertT=True has no effect when NeoRIFE is inactive (RIFEMerge ignores invert_t).")
    if use_neo_static and (mode2 != "off" or mode3 != "off"):
        notes.append("GHOST_RISK: NeoRIFE_nogate lacks occlusion gating and can double-layer subtle hand/limb motion; UseNeoRIFE=False uses RIFEMerge(426).")
    if use_neo_static and limb_restrain < 1.0 and (mode2 != "off" or mode3 != "off"):
        notes.append("GHOST_RISK: LimbRestrain < 1.0 with NeoRIFE_nogate feeds non-uniform t(x,y) and can split/ghost limbs; 1.0 recommended.")
    if gov3_on and mode3 == "F5":
        notes.append(
            f"GOV3: active (forced={force_gov3}) pan cap={pan_cap:.2f} inf/draw @ {stat_wh[0]}x{stat_wh[1]} (mod{stat_align}); "
            f"pans F-duty 1/{duty_3s if duty_3s > 0 else 'off'} ({plain_pan3_mode}), "
            f"std holds F5 1/{std_duty if (shot_profiles and std_duty > 0) else 'off'}, rest R(4)."
        )
    if mode3 != "F5" and plain_pan3_mode != "steady":
        notes.append(f"REDUNDANT: PlainPan3Mode={plain_pan3_mode!r} only triggers when Static3s='F5' and 3s governor intervenes.")
    if not tsuke_on and budget_2s_guard == "tsuke":
        notes.append("DORMANT: Budget2sGuard='tsuke' has no target while TsukePanCadence=False.")
    if limb_restrain < 1.0 and mode2 == "off" and mode3 == "off":
        notes.append("REDUNDANT: LimbRestrain < 1.0 is inactive when Static2s='off' and Static3s='off'.")
    if bridge_4s and not strict_cadence:
        notes.append("DISABLED: Bridge4s=True is gated off while StrictCadenceOnly=False.")
    if not skip_static_rife and anti_pingpong_1s:
        notes.append("INTERACTION: SkipStaticRife=False pushes static holds through static RIFE even when UseMain1s=0.")
    if pan_route_static and mode2 == "off" and mode3 == "off":
        notes.append("CONFLICT: PanRouteToStatic=True cannot route pans to static because Static2s and Static3s are 'off'.")
    if main_cuda_graph and (model_id == 4251 or use_neo_main):
        notes.append("VRAM_RISK: MainCudaGraph=True with 4251/NeoRIFE main can exhaust 6 GB VRAM graph pool at 1080p alongside static graphs.")
    if not static_cuda_graph:
        notes.append("PERF_NOTE: StaticCudaGraph=False adds kernel launch overhead on frequent 2s/3s static evaluations.")
    if static_lock_mode != "off" and static_lock_style != "golden":
        notes.append(f"GHOST_RISK: StaticLockStyle={static_lock_style!r} locks flat fills; 'golden' ink-only MaskedMerge prevents double-layered hands.")
    if blur_min_cov > 0.0:
        notes.append(f"ACTING_RISK: BlurSpikeMinCov={blur_min_cov:.4f} can suppress subtle 1.0x-1.5x limb acting into dup holds.")
    if static_lock_mode == "off" and diag_hud:
        notes.append("DIAG_NOTE: StaticLockMode='off' -> HUD LKAverage will stay at 0.0%.")
    if not adaptive_gov:
        notes.append("MODE_NOTE: AdaptiveGov=False -> fixed threshold cadence selection only.")
    if not shot_profiles:
        notes.append("MODE_NOTE: ShotProfiles=False -> shot personality classifier bypassed.")
    if force_gov3 and not gov3_on:
        notes.append("DORMANT: Force3sGovernor=True inactive (needs Budget3sGuard=True, an F5 cadence, and PanSustainMPs < F(5) cost).")
    if gov3_on and plain_pan3_mode == "duty" and duty_3s <= 0:
        notes.append("OVERRIDE: PlainPan3Mode='duty' degraded to steady R(4) (PanSustainMPs leaves <= 4 inf/draw).")
    if gov3_on and std_duty > 0 and not shot_profiles:
        notes.append("DORMANT: GovStdDuty needs ShotProfiles=True (ShotID 1) -> std holds stay R(4) under the governor.")
    if main_dwell:
        notes.append("MAIN_DWELL: active (isolated 1-frame main-lane picks drop to static unless neighbored or IsFast=1).")
    return notes


core.num_threads = VSThreads
core.max_cache_size = VSCacheMB
_init_log()

try:
    import vsmlrt

    os.makedirs(EngineCacheDir, exist_ok=True)

    if ChromaKernel == "catmull":
        try:
            _probe = core.std.BlankClip(width=64, height=64, format=vs.YUV420P8, length=1)
            _uv = dict(resample_filter_uv="bicubic", filter_param_a_uv=0.0, filter_param_b_uv=0.5)
            core.resize.Bicubic(_probe, width=64, height=64, format=vs.YUV420P8, **_uv)
            _UV_KW.update(_uv)
            _log("chroma kernel: Catmull-Rom (b=0, c=0.5)")
        except Exception:
            _log("chroma kernel option not supported, using default")

    _MODES_2S = ("full", "balanced", "half", "off")
    _MODES_3S = ("F5", "R4", "H2", "off")
    _MODES_TSUKE = ("S4", "F5")
    _MODES_PAN3 = ("duty", "steady", "full")
    _MODES_2S_GUARD = ("tsuke", "all", True, False)
    _MODES_NEO = ("static", "main", "both", "off")
    _MODES_LOCK = ("off", "main", "static", "both")
    _MODES_LOCK_STYLE = ("golden",)

    mode2 = Static2s
    mode3 = Static3s
    tsuke_mode = "S4" if TsukeMode == "S" else TsukeMode
    if mode2 not in _MODES_2S:
        raise ValueError(f"Static2s must be one of {_MODES_2S}, got {Static2s!r}")
    if mode3 not in _MODES_3S:
        raise ValueError(f"Static3s must be one of {_MODES_3S}, got {Static3s!r}")
    if tsuke_mode not in _MODES_TSUKE:
        raise ValueError(f"TsukeMode must be one of {_MODES_TSUKE}, got {TsukeMode!r}")
    if PlainPan3Mode not in _MODES_PAN3:
        raise ValueError(f"PlainPan3Mode must be one of {_MODES_PAN3}, got {PlainPan3Mode!r}")
    if Budget2sGuard not in _MODES_2S_GUARD:
        raise ValueError(f"Budget2sGuard must be one of {_MODES_2S_GUARD}, got {Budget2sGuard!r}")
    if NeoRIFELanes not in _MODES_NEO:
        raise ValueError(f"NeoRIFELanes must be one of {_MODES_NEO}, got {NeoRIFELanes!r}")
    if StaticLockMode not in _MODES_LOCK:
        raise ValueError(f"StaticLockMode must be one of {_MODES_LOCK}, got {StaticLockMode!r}")
    if StaticLockStyle not in _MODES_LOCK_STYLE:
        raise ValueError(f"StaticLockStyle must be one of {_MODES_LOCK_STYLE}, got {StaticLockStyle!r}")
    if MainLaneImpl not in ("merge", "rife"):
        raise ValueError(f"MainLaneImpl must be 'merge' or 'rife', got {MainLaneImpl!r}")

    _raw_use_neo = bool(UseNeoRIFE)
    if UseNeoRIFE and NeoRIFELanes == "off":
        UseNeoRIFE = False
    if UseNeoRIFE and NeoRIFELanes in ("main", "both") and MainLaneImpl != "merge":
        raise ValueError("NeoRIFELanes='main'/'both' requires MainLaneImpl='merge'")

    has_akarin = hasattr(core, "akarin")
    has_trt = hasattr(core, "trt")
    has_trt_rtx = hasattr(core, "trt_rtx")
    _log(f"plugins: akarin={has_akarin}, trt={has_trt}, trt_rtx={has_trt_rtx}")
    if not has_akarin or (not has_trt and not has_trt_rtx):
        raise RuntimeError(f"Missing required plugin(s): akarin={has_akarin}, trt={has_trt}, trt_rtx={has_trt_rtx}")

    src_clip = video_in
    if Force8BitOutput:
        target_fmt = vs.YUV420P8
    elif src_clip.format.bits_per_sample >= 10:
        target_fmt = vs.YUV420P10
    else:
        target_fmt = vs.YUV420P8

    out_dither = OutputDither if OutputDither != "auto" else ("none" if target_fmt == vs.YUV420P10 else "ordered")

    if src_clip.format.id != target_fmt:
        src_clip = core.resize.Bilinear(
            src_clip,
            format=target_fmt,
            dither_type="ordered" if (target_fmt == vs.YUV420P8 and src_clip.format.bits_per_sample > 8) else "none",
        )

    src_w, src_h = src_clip.width, src_clip.height
    matrix_name = "709" if src_h >= 600 else "170m"

    src_fps = (
        Fraction(src_clip.fps_num, src_clip.fps_den)
        if src_clip.fps_num > 0 and src_clip.fps_den > 0
        else Fraction(24000, 1001)
    )
    out_fps = (src_fps * 2).limit_denominator(1000000)
    fps_f = float(src_fps)

    if StaticScale != 1.0:
        _log(f"StaticScale={StaticScale} ignored: vsmlrt raises 'not supported' for scale != 1.0 on RIFE >= 4.7; using 1.0")
        StaticScale = 1.0

    _neo_onnx_path = _resolve_onnx_path(NeoRIFEPath) if UseNeoRIFE else None
    _has_vs_inf = hasattr(vsmlrt, "inference")
    _use_neo_main = bool(UseNeoRIFE and NeoRIFELanes in ("both", "main") and _neo_onnx_path and _has_vs_inf)
    _use_neo_static = bool(UseNeoRIFE and NeoRIFELanes in ("both", "static") and _neo_onnx_path and _has_vs_inf)
    _main_align = 64 if _use_neo_main else (128 if ModelID == 4251 else 64)
    _stat_align = 64 if _use_neo_static else (128 if ModelID == 4251 else 64)

    per_draw_2s = {"full": 3, "balanced": 2, "half": 1, "off": 0}
    per_draw_3s = {"F5": 5, "R4": 4, "H2": 2, "off": 0}
    infs_main = fps_f
    infs_2s = per_draw_2s[mode2] * fps_f / 2.0
    _tsuke_inf3 = (4 if tsuke_mode == "S4" else 5) if (mode3 != "off" and TsukePanCadence) else 0
    infs_3s = max(per_draw_3s[mode3], _tsuke_inf3) * fps_f / 3.0
    worst_static = max(infs_2s, infs_3s, 1.0)

    budget = GpuBudgetMPs * BudgetHeadroom
    _cands = [h for h in (1080, 960, 896, 832, 768, 704, 640) if h <= StaticMaxH] or [640]

    def _auto_static_h():
        for hh in _cands:
            if _padded_mp(_scaled_dims(src_w, src_h, hh, AlignMod64), _stat_align) * worst_static <= budget:
                return hh
        return _cands[-1]

    static_h = StaticRifeMaxH if StaticRifeMaxH > 0 else _auto_static_h()
    rife_wh = _scaled_dims(src_w, src_h, RifeMaxH, AlignMod64)
    stat_wh = _scaled_dims(src_w, src_h, static_h, AlignMod64)
    main_fit_wh = _fit_dims_even(src_w, src_h, rife_wh[0], rife_wh[1], PreserveAspectInInference)
    main_borders = _canvas_borders(main_fit_wh, rife_wh)

    _stat_mp = _padded_mp(stat_wh, _stat_align)
    _inf3_cap = budget / max(_stat_mp * (fps_f / 3.0), 1e-6)
    _inf2_cap = budget / max(_stat_mp * (fps_f / 2.0), 1e-6)
    _f3_fits = (_inf3_cap >= 5.0)
    _f2_fits = (_inf2_cap >= 3.0)
    _pan_cap = min(_inf3_cap, PanSustainMPs / max(_stat_mp * (fps_f / 3.0), 1e-6)) if Force3sGovernor else _inf3_cap
    _duty_3s = 0 if (not Budget3sGuard or _pan_cap >= 5.0 or _pan_cap <= 4.0) else max(2, int(-(-1.0 // (_pan_cap - 4.0))))
    _duty_2s = 0 if (not Budget2sGuard or _f2_fits or mode2 != "full") else max(1, int(1.0 // (3.0 - _inf2_cap)))
    _wants_f5 = (mode3 == "F5") or (mode3 != "off" and TsukePanCadence and tsuke_mode == "F5")
    _gov3_on = bool(Budget3sGuard and _wants_f5 and _pan_cap < 5.0)

    _main_cuda_graph = (ModelID == 426 and not _use_neo_main) if MainCudaGraph == "auto" else bool(MainCudaGraph)

    _log(f"source -> {src_w}x{src_h} {src_clip.format.name} {src_clip.num_frames} frames @ {fps_f:.3f} fps | hybrid model={ModelID} fallback={FallbackModelID} use_neo={UseNeoRIFE}")
    _log(f"aspect-fit main content={main_fit_wh[0]}x{main_fit_wh[1]} canvas={rife_wh[0]}x{rife_wh[1]} (pad mod{_main_align}) borders L/T/R/B={main_borders}")
    _log(
        f"knobs: 2s={mode2} 3s={mode3} tsuke={tsuke_mode} adaptive={AdaptiveGov} shots={ShotProfiles} "
        f"hud={DiagHUD} lock={StaticLockMode}:{StaticLockStyle}(tol={StaticLockTol},edge={StaticLockEdge},chroma={StaticLockChroma}) "
        f"guards=(fade={FadeGuard},flash={FlashCopy},blurCov={BlurSpikeMinCov},sub={SubIgnoreBottomPct}) | "
        f"budget {GpuBudgetMPs:.1f} x {BudgetHeadroom:.2f} = {budget:.1f} MP/s"
    )
    _log(f"lane 1s  RIFE      {rife_wh[0]}x{rife_wh[1]} (mod{_main_align}) {infs_main:5.1f} inf/s = {_padded_mp(rife_wh, _main_align) * infs_main:5.1f} MP/s")
    _log(f"lane 2s  Static    {stat_wh[0]}x{stat_wh[1]} (mod{_stat_align}) {infs_2s:5.1f} inf/s = {_stat_mp * infs_2s:5.1f} MP/s [{mode2}]")
    _log(f"lane 3s  Static    {stat_wh[0]}x{stat_wh[1]} (mod{_stat_align}) {infs_3s:5.1f} inf/s = {_stat_mp * infs_3s:5.1f} MP/s [{mode3}/tsuke={tsuke_mode}]")

    if _gov3_on:
        _duty_desc = (
            f"F first-pan + duty 1/{_duty_3s} + R" if (PlainPan3Mode == "duty" and _duty_3s > 0)
            else ("pure F (forced)" if PlainPan3Mode == "full" else "pure R (steady)")
        )
        _log(f"3s governor: forced={Force3sGovernor} pan cap={_pan_cap:.2f} (hw {_inf3_cap:.2f}) inf/draw @ {stat_wh[0]}x{stat_wh[1]} (mod{_stat_align}) | tsuke=S(4) | Pan3={_duty_desc} | std F5 1/{GovStdDuty if ShotProfiles else 0} | static=R(4)")
    elif Budget3sGuard and _wants_f5:
        _log(f"3s governor: F(5) fits budget (cap={_inf3_cap:.2f} inf/draw), standing aside")
    if _duty_2s > 0:
        _log(f"2s governor: cap={_inf2_cap:.2f} inf/draw -> S2(tsuke)/R2(plain) duty 1/{_duty_2s} [{Budget2sGuard}]")
    _mp_of = lambda inf, per: inf * (fps_f / per) * _stat_mp
    if mode3 == "R4":
        _a3_plain = 4.0
    elif mode3 == "H2":
        _a3_plain = 2.0
    elif mode3 == "off":
        _a3_plain = 0.0
    else:
        _a3_plain = 5.0 if (not _gov3_on or PlainPan3Mode == "full") else 4.0 + (1.0 / _duty_3s if (PlainPan3Mode == "duty" and _duty_3s > 0) else 0.0)
    _a3_tsuke = 0.0 if mode3 == "off" else (4.0 if (tsuke_mode == "S4" or _gov3_on) else 5.0)
    _std_f = bool(PlainPan3Mode == "duty" and _duty_3s > 0 and ShotProfiles and GovStdDuty > 0)
    _a3_std = 5.0 if (not _gov3_on or PlainPan3Mode == "full") else ((4.0 + 1.0 / GovStdDuty) if _std_f else 4.0)
    _a2_tsuke = per_draw_2s[mode2] - ((1.0 / _duty_2s) if _duty_2s > 0 else 0.0)
    _a2_plain = per_draw_2s[mode2] if Budget2sGuard in ("tsuke", False) else _a2_tsuke
    _classes = {
        "3s plain-Pan3": _mp_of(_a3_plain, 3.0),
        "3s tsuke": _mp_of(_a3_tsuke, 3.0),
        "3s std-hold": _mp_of(_a3_std, 3.0),
        "2s tsuke": _mp_of(_a2_tsuke, 2.0),
        "2s plain": _mp_of(_a2_plain, 2.0),
    }
    _log("steady-state MP/s @ %dx%d: " % (stat_wh[0], stat_wh[1]) + " | ".join(f"{k} {v:.1f}" for k, v in _classes.items()) + f" (ceiling {budget:.1f})")

    backend_ns = getattr(vsmlrt, "BackendV2", vsmlrt.Backend)
    if UseTrtRtx and has_trt_rtx and hasattr(backend_ns, "TRT_RTX"):
        TRTBackend = backend_ns.TRT_RTX
        backend_name = "TRT_RTX"
    else:
        TRTBackend = backend_ns.TRT
        backend_name = "TRT"

    def _trt_kwargs(num_streams, cuda_graph):
        return _filter_kwargs(
            TRTBackend,
            dict(
                device_id=0,
                num_streams=num_streams,
                fp16=UseFP16,
                force_fp16=UseFP16,
                output_format=1,
                use_cuda_graph=cuda_graph,
                use_cublas=False,
                use_cudnn=False,
                static_shape=StaticShape,
                tf32=UseTF32,
                short_path=ShortPath,
                workspace=WorkspaceMB,
                builder_optimization_level=BuilderOptLevel,
                tiling_optimization_level=TilingOptLevel,
                l2_limit_for_tiling=L2LimitForTiling,
                max_aux_streams=MaxAuxStreams,
                engine_folder=EngineCacheDir,
                use_edge_mask_convolutions=True,
                use_jit_convolutions=True,
            ),
        )

    trt_main_kwargs = _trt_kwargs(MainNumStreams, _main_cuda_graph)
    trt_static_kwargs = _trt_kwargs(StaticNumStreams, StaticCudaGraph)
    _log(f"backend={backend_name} main={trt_main_kwargs}")
    _log(f"backend={backend_name} static={trt_static_kwargs}")
    if UseNeoRIFE:
        _log(f"NeoRIFE: lanes={NeoRIFELanes} invert_t={NeoRIFEInvertT} (RIFEMerge fallback is uninverted) path={_neo_onnx_path or 'NOT FOUND (falling back to ModelID)'}")
    else:
        _log(f"NeoRIFE OFF -> using occlusion-gated RIFEMerge({ModelID}) on static lane @ {stat_wh[0]}x{stat_wh[1]} (mod{_stat_align})")

    def _new_backend(kwargs):
        return TRTBackend(**kwargs)

    def _run_lane_interp(tag, clip_a, clip_b, mask, trt_kwargs, scale, use_neo):
        node = None
        impl = f"RIFEMerge({ModelID})"
        if use_neo:
            try:
                _t0 = time.perf_counter()
                _neo_mask = core.akarin.Expr([mask], "1.0 x -") if NeoRIFEInvertT else mask
                _log(f"building {tag} NeoRIFE node via vsmlrt.inference @ {clip_a.width}x{clip_a.height} (invert_t={NeoRIFEInvertT}, force_fp16=False)...")
                node = vsmlrt.inference(
                    clips=[clip_a, clip_b, _neo_mask],
                    network_path=_neo_onnx_path,
                    input_name="input",
                    backend=_new_backend(_filter_kwargs(TRTBackend, {**trt_kwargs, "force_fp16": False})),
                )
                if node is not None:
                    impl = "NeoRIFE"
                    _log(f"{tag} {impl} node created OK in {time.perf_counter() - _t0:.2f}s (GIL-free)")
            except Exception:
                _log(f"WARNING: {tag} NeoRIFE FAILED, falling back to RIFEMerge({ModelID}):\n" + traceback.format_exc())
                node = None
        if node is None:
            _models = [ModelID] if FallbackModelID in (None, ModelID) else [ModelID, FallbackModelID]
            for _mi, _mid in enumerate(_models):
                try:
                    _t0 = time.perf_counter()
                    _log(f"building {tag} RIFEMerge({_mid}) node @ {clip_a.width}x{clip_a.height}...")
                    node = _call_filtered(
                        vsmlrt.RIFEMerge,
                        clipa=clip_a,
                        clipb=clip_b,
                        mask=mask,
                        scale=scale,
                        model=_mid,
                        backend=_new_backend(trt_kwargs),
                        video_player=True,
                        _implementation=2,
                    )
                    impl = f"RIFEMerge({_mid})"
                    if _mi > 0:
                        _log(f"WARNING: {tag} primary model {ModelID} failed; running fallback {impl} instead!")
                    _log(f"{tag} {impl} node created OK in {time.perf_counter() - _t0:.2f}s (GIL-free)")
                    break
                except Exception:
                    _log(f"{tag} RIFEMerge({_mid}) FAILED:\n" + traceback.format_exc())
                    if _mi == len(_models) - 1:
                        raise
        return node, impl

    src_2x = core.std.AssumeFPS(
        core.std.Interleave([src_clip, src_clip]),
        fpsnum=out_fps.numerator,
        fpsden=out_fps.denominator,
    )
    target_len = src_2x.num_frames

    src_rife_rgbh = _resize_clip(
        src_clip, main_fit_wh[0], main_fit_wh[1], vs.RGBH, MainResizer, matrix_in_s=matrix_name, dither_type="none"
    )
    src_rife_rgbh = _pad_to_canvas(src_rife_rgbh, rife_wh[0], rife_wh[1], main_borders)
    rife_2x_rgbh = None
    _main_impl = f"RIFE({ModelID})"
    if MainLaneImpl == "merge":
        try:
            m_pad_w = (-rife_wh[0]) % _main_align
            m_pad_h = (-rife_wh[1]) % _main_align
            m_src_pad = _pad_mod(src_rife_rgbh, m_pad_w, m_pad_h)
            m_a = core.std.Interleave([m_src_pad, m_src_pad])
            m_next = _shift_forward(m_src_pad, 1)
            m_b = core.std.Interleave([m_next, m_next])
            m_mask = core.std.BlankClip(m_src_pad, format=vs.GRAYH, color=0.5, length=target_len)
            m_node, _main_impl = _run_lane_interp("main", m_a, m_b, m_mask, trt_main_kwargs, 1.0, _use_neo_main)
            rife_2x_rgbh = _crop_mod(m_node, m_pad_w, m_pad_h)
        except Exception:
            _log(f"WARNING: main {_main_impl} FAILED, falling back to RIFE(multi=2):\n" + traceback.format_exc())
            _main_impl = f"RIFE({ModelID})"
            rife_2x_rgbh = None
    if rife_2x_rgbh is None:
        _log("building main RIFE(multi=2) node...")
        rife_2x_rgbh = _call_filtered(
            vsmlrt.RIFE,
            src_rife_rgbh,
            multi=2,
            model=ModelID,
            backend=_new_backend(trt_main_kwargs),
            video_player=True,
            _implementation=2,
        )
        _log("main RIFE node created OK")

    if rife_2x_rgbh.num_frames < target_len:
        rife_2x_rgbh = rife_2x_rgbh + rife_2x_rgbh[-1] * (target_len - rife_2x_rgbh.num_frames)
    elif rife_2x_rgbh.num_frames > target_len:
        rife_2x_rgbh = rife_2x_rgbh[:target_len]
    rife_2x_rgbh = _crop_borders(rife_2x_rgbh, main_borders)

    # --- Golden 128x72 Detector (+ Optional Fade/Flash & Blur-Spike Gates) ---
    det_y = core.std.ShufflePlanes(src_clip, 0, vs.GRAY)
    sub_crop = min(max(0, (int(src_h * SubIgnoreBottomPct) // 2) * 2), max(0, src_h - 64))
    det_src = core.std.Crop(det_y, bottom=sub_crop) if sub_crop > 0 else det_y
    det_unblur = core.resize.Bilinear(det_src, width=128, height=72, format=vs.GRAYS)
    det_base = core.std.BoxBlur(det_unblur, hradius=1, vradius=1)
    det_next = _shift_forward(det_base, 1)
    det_lum = core.std.PlaneStats(det_base, prop="L")
    det_mean = core.std.PlaneStats(det_base, det_next, prop="D")
    det_mean = core.akarin.PropExpr(
        clips=[det_mean, det_lum, _shift_forward(det_lum, 1)],
        dict=lambda: dict(DDiff="x.DDiff", LShift="y.LAverage z.LAverage - abs"),
    )
    det_mean_m1 = _shift_backward(det_mean, 1)
    det_mean_p1 = _shift_forward(det_mean, 1)

    det_diff = core.akarin.Expr(clips=[det_base, det_next], expr="x y - abs")
    det_blk = core.std.PlaneStats(det_diff, prop="B")
    det_raw_diff = core.akarin.Expr(clips=[det_unblur, _shift_forward(det_unblur, 1)], expr="x y - abs")
    det_raw_blk = core.std.PlaneStats(det_raw_diff, prop="R")
    det_cov = core.std.PlaneStats(
        core.akarin.Expr(clips=[det_diff], expr=f"x {PanPixThresh:.6f} > 1 0 ?"),
        prop="P",
    )
    det_mcov = (
        core.std.PlaneStats(core.akarin.Expr(clips=[det_diff], expr=f"x {StaticThresh:.6f} > 1 0 ?"), prop="MC")
        if BlurSpikeMinCov > 0.0 else None
    )

    has_sc_detect = bool(UseSCDetect and hasattr(core, "misc") and hasattr(core.misc, "SCDetect"))
    det_sc = None
    if has_sc_detect:
        try:
            det_sc = core.misc.SCDetect(
                core.resize.Bilinear(det_src, width=128, height=72, format=vs.GRAY8),
                threshold=SCDetectThresh,
            )
            _log(f"structural scene cut guard: misc.SCDetect(threshold={SCDetectThresh:.2f}) active")
        except Exception:
            has_sc_detect = False
            _log("misc.SCDetect failed, using akarin cut guard:\n" + traceback.format_exc())

    det_mean_m2 = _shift_backward(det_mean, 2)
    det_mean_m3 = _shift_backward(det_mean, 3)
    det_mean_p2 = _shift_forward(det_mean, 2)
    det_mean_p3 = _shift_forward(det_mean, 3)

    if det_mcov is not None:
        _weak_blur = f"x.BMax {StaticThresh:.6f} > z.MCAverage {BlurSpikeMinCov:.6f} >= x.BMax {StaticThresh * 1.5:.6f} > + 0 > *"
    else:
        _weak_blur = f"x.BMax {StaticThresh:.6f} >"
    det_raw = core.akarin.PropExpr(
        clips=[det_blk, det_raw_blk, det_mcov] if det_mcov is not None else [det_blk, det_raw_blk],
        dict=lambda: dict(
            RawMot=f"{_weak_blur} y.RMax {CloseupRawThresh:.6f} > x.BMax {CloseupBlurFloor:.6f} > * + 0 >",
            RMax="y.RMax",
        ),
    )
    raw_m1 = _shift_backward(det_raw, 1)
    raw_m2 = _shift_backward(det_raw, 2)
    raw_p1 = _shift_forward(det_raw, 1)
    raw_p2 = _shift_forward(det_raw, 2)

    det_prev_mot = core.akarin.PropExpr(
        clips=[det_mean_m1, det_mean_m2, det_mean_m3, raw_m1, raw_m2, det_raw],
        dict=lambda: dict(
            PrevMot=f"x.DDiff {PanInertiaThresh:.6f} >= y.DDiff {PanInertiaThresh:.6f} >= + z.DDiff {PanInertiaThresh:.6f} >= + 0 >",
            PrevRawMot="a.RawMot b.RawMot + 0 >",
            Prev1Mot="a.RawMot",
            CurRawMot="c.RawMot",
            CurRMax="c.RMax",
        ),
    )
    det_next_mot = core.akarin.PropExpr(
        clips=[det_mean_p1, det_mean_p2, det_mean_p3, raw_p1, raw_p2],
        dict=lambda: dict(
            NextMot=f"x.DDiff {PanInertiaThresh:.6f} >= y.DDiff {PanInertiaThresh:.6f} >= + z.DDiff {PanInertiaThresh:.6f} >= + 0 >",
            NextRawMot="a.RawMot b.RawMot + 0 >",
        ),
    )

    _inertia_cad = "a.PrevMot b.NextMot *"
    if has_sc_detect:
        _sc_flag = "c._SceneChangeNext 0 > 1 0 ?"
        _is_cut = f"x.DDiff {SceneChangeThresh:.6f} >= {_sc_flag} 1 {_inertia_cad} - + 0 > * x.DDiff {OrbitCutCeiling:.6f} >= + 0 >"
        _not_cut = f"1 {_is_cut} -"
    else:
        _soft_block = f"x.DDiff {SceneChangeThresh:.6f} >= 1 {_inertia_cad} - *"
        _not_cut = f"x.DDiff {HardCutThresh:.6f} < 1 {_soft_block} - *"

    _near_mot = "a.PrevRawMot b.NextRawMot + 0 >"
    _eff_static = f"{_near_mot} {ActiveStaticThresh:.6f} {StaticThresh:.6f} ?"
    _eff_move = f"{_near_mot} {ActiveStaticThresh:.6f} {MoveThresh:.6f} ?"
    _step_limit = f"z.PAverage {PanStepMinCov:.4f} >= {OrbitMaxStep:.6f} {DupMaxStep:.6f} ?"

    _lum_ratio = "x.LShift x.DDiff 0.004 max /"
    _is_fade = f"x.DDiff 0.008 >= {_lum_ratio} 0.75 >= * z.PAverage 0.20 >= *" if FadeGuard else "0"
    _is_flash = f"x.DDiff 0.045 >= {_lum_ratio} 0.75 >= *" if FlashCopy else "0"

    det = core.akarin.PropExpr(
        clips=[det_mean, det_blk, det_cov, det_prev_mot, det_next_mot, det_sc] if has_sc_detect else [det_mean, det_blk, det_cov, det_prev_mot, det_next_mot],
        dict=lambda: dict(
            IsDup=f"y.BMax {_eff_static} <= 1 a.CurRawMot - * 1 0 ?",
            IsMove=f"y.BMax {_eff_move} > a.CurRawMot + 0 > {_not_cut} * 1 0 ?",
            IsStep=f"y.BMax {_eff_static} > a.CurRawMot + 0 > x.DDiff {_step_limit} <= * {_not_cut} * 1 0 ?",
            IsOrbBig=f"y.BMax {_eff_static} > a.CurRawMot + 0 > x.DDiff {_step_limit} > * z.PAverage {PanStepMinCov:.4f} >= * {_not_cut} * 1 0 ?",
            IsRun1s=f"y.BMax {_eff_static} > a.CurRawMot + 0 > {_not_cut} * x.DDiff {MainRunThresh:.6f} > * 1 0 ?",
            IsFast=f"y.BMax {_eff_static} > a.CurRawMot + 0 > {_not_cut} * x.DDiff {MainMotionThresh:.6f} > * 1 0 ?",
            PanRaw=f"y.BMax {_eff_static} > a.CurRawMot + 0 > {_not_cut} * z.PAverage {PanMinCoverage:.4f} >= * x.DDiff {PanMinDiff:.6f} >= * 1 {_is_fade} - * 1 {_is_flash} - * 1 0 ?",
            IsFade=f"{_is_fade} {_is_flash} + 0 >",
            IsFlash=_is_flash,
            Prev1Mot="a.Prev1Mot",
            PanCov="z.PAverage",
            DDiff="x.DDiff",
            BMax="y.BMax",
            RMax="a.CurRMax",
            NotCut=_not_cut,
        ),
    )

    tsuke_on = False
    if TsukePanCadence:
        try:
            _tmx = "y.DDiff z.DDiff max"
            _bmx = "y.BMax z.BMax max"
            _tp_global = f"x.DDiff {_tmx} {TsukePulseRatio:.4f} * > x.DDiff {_tmx} - {TsukePulseGap:.6f} >= *"
            _tp_cu = f"x.BMax {_bmx} 1.45 * > x.BMax {_bmx} - 0.012 >= * x.PanCov {CloseupCov:.4f} >= *"
            _tp = (
                f"{_tp_global} {_tp_cu} + 0 > "
                f"y.DDiff z.DDiff min {TsukeBaseMin:.6f} >= * "
                f"x.DDiff {SceneChangeThresh:.6f} <= * x.NotCut *"
            )
            t1 = core.akarin.PropExpr(
                clips=[det, _shift_backward(det, 1), _shift_forward(det, 1)],
                dict=lambda: dict(TP=_tp, TD="x.DDiff"),
            )
            _st = lambda u, v: f"{u} {v} - abs {TsukeSteady:.4f} {u} {v} max * <="
            _p3 = (
                "x.TP 1 y.TP - * 1 z.TP - * 1 a.TP - * 1 b.TP - * c.TP * d.TP * "
                f"{_st('z.TD', 'b.TD')} * {_st('y.TD', 'a.TD')} *"
            )
            _p2 = f"x.TP 1 y.TP - * 1 z.TP - * a.TP * b.TP * {_st('y.TD', 'z.TD')} *"
            t2 = core.akarin.PropExpr(
                clips=[t1, _shift_backward(t1, 1), _shift_forward(t1, 1), _shift_backward(t1, 2),
                       _shift_forward(t1, 2), _shift_backward(t1, 3), _shift_forward(t1, 3)],
                dict=lambda: dict(TP3=_p3, TP2=_p2),
            )
            _step3 = "x.TP3 x.TP c.TP3 d.TP3 + 0 > * + 0 >"
            _step2 = "x.TP2 x.TP a.TP2 b.TP2 + 0 > * + 0 >"
            _low3 = "1 x.TP - y.TP3 b.TP3 + a.TP3 + z.TP3 + 0 > *"
            _low2 = "1 x.TP - y.TP2 z.TP2 + 0 > *"
            t3 = core.akarin.PropExpr(
                clips=[t2, _shift_backward(t2, 1), _shift_forward(t2, 1), _shift_backward(t2, 2),
                       _shift_forward(t2, 2), _shift_backward(t2, 3), _shift_forward(t2, 3)],
                dict=lambda: dict(
                    MixStep=f"{_step3} {_step2} + 0 > 1 0 ?",
                    MixDup=f"{_low3} {_low2} + 0 > 1 0 ?",
                    TsukeMix=f"{_step3} {_step2} + {_low3} + {_low2} + 0 > 1 0 ?",
                ),
            )
            det = core.akarin.PropExpr(
                clips=[det, t3],
                dict=lambda: dict(
                    IsDup="x.IsDup y.MixDup + 0 > 1 y.MixStep - * 1 0 ?",
                    IsStep="y.MixDup 0 x.IsStep y.MixStep + 0 > ?",
                    TsukeMix="y.TsukeMix",
                ),
            )
            tsuke_on = True
            _log(f"Tsuke-pan mixed-cadence detector active (mode={tsuke_mode}, PanCov>={CloseupCov:.2f} gated)")
        except Exception:
            _log("Tsuke-pan detector FAILED, continuing without it:\n" + traceback.format_exc())

    _audit_notes = _audit_config(
        _raw_use_neo, NeoRIFELanes, _neo_onnx_path, _has_vs_inf, (_use_neo_main or _use_neo_static), _use_neo_main, _use_neo_static, NeoRIFEInvertT,
        ModelID, stat_wh, _stat_align, _gov3_on, mode2, mode3,
        PlainPan3Mode, Budget2sGuard, tsuke_on, LimbRestrain,
        Bridge4s, StrictCadenceOnly, SkipStaticRife, AntiPingPong1s,
        PanRouteToStatic, _main_cuda_graph, StaticCudaGraph,
        StaticLockMode, StaticLockStyle, BlurSpikeMinCov, DiagHUD, AdaptiveGov, ShotProfiles,
        force_gov3=Force3sGovernor, duty_3s=_duty_3s, pan_cap=_pan_cap, std_duty=GovStdDuty, main_dwell=MainDwell,
    )
    for _n in _audit_notes:
        _log(f"AUDIT {_n}")
    if not _audit_notes:
        _log("AUDIT OK: 0 knob conflicts or redundant settings detected")

    det_m1 = _shift_backward(det, 1)
    det_m2 = _shift_backward(det, 2)
    det_m3 = _shift_backward(det, 3)
    det_m4 = _shift_backward(det, 4)
    det_p1 = _shift_forward(det, 1)
    det_p2 = _shift_forward(det, 2)

    r3_on = "0" if mode3 == "off" else "1"
    r2_on = "0" if mode2 == "off" else "1"
    static_active = (mode2 != "off" or mode3 != "off")

    s3_0 = "1 y.IsDup - *" if StrictCadenceOnly else ""
    s3_1 = "1 z.IsDup - *" if StrictCadenceOnly else ""
    s3_2 = "1 c.IsDup - *" if StrictCadenceOnly else ""
    oc_on = "1" if OrbitStepCadence else "0"
    _r3_0_base = f"{r3_on} {s3_0} x.IsDup * a.IsDup * b.IsStep *".strip()
    _r3_1_base = f"{r3_on} N 0 > * {s3_1} y.IsDup * x.IsDup * a.IsStep *".strip()
    _r3_2_base = f"{r3_on} N 1 > * {s3_2} z.IsDup * y.IsDup * x.IsStep *".strip()
    if Bridge4s and StrictCadenceOnly:
        _r3_0_expr = f"{_r3_0_base} {r3_on} N 1 > * 1 z.IsDup - * y.IsDup * x.IsDup * a.IsDup * b.IsStep * + 0 >"
        _r3_1_expr = f"{_r3_1_base} {r3_on} N 2 > * 1 c.IsDup - * z.IsDup * y.IsDup * x.IsDup * a.IsStep * + 0 >"
        _r3_2_expr = f"{_r3_2_base} {r3_on} N 3 > * 1 d.IsDup - * c.IsDup * z.IsDup * y.IsDup * x.IsStep * + 0 >"
    else:
        _r3_0_expr = _r3_0_base
        _r3_1_expr = _r3_1_base
        _r3_2_expr = _r3_2_base

    # CadenceConf (0.0..1.0): plateau stability + step-to-plateau SNR + gated grid periodicity
    _plat_score = f"1 x.BMax a.BMax max {StaticThresh * 1.5:.6f} / - 0 max 1 min"
    _plat_dd = "x.DDiff a.DDiff max"
    _snr_score = f"b.NotCut 1 {_plat_dd} b.DDiff 0.008 max / 2.5 * - 0 max 1 min *"
    _on_grid = "y.NotCut y.IsStep * 0 >"
    _grid_score = f"{_on_grid} 1 b.DDiff y.DDiff - abs b.DDiff y.DDiff max 0.012 max / 0.45 * - 0 max 1 min 0.90 ?"
    _cad_conf_expr = f"{_plat_score} 0.45 * {_snr_score} 0.55 * + {_grid_score} * 0 max 1 min"
    _step_jit = "b.DDiff y.DDiff - abs b.DDiff y.DDiff max 0.012 max /"
    _cel_rmax = "x.RMax y.RMax max a.RMax max b.RMax max"
    _fx_step_expr = (
        f"{_on_grid} b.DDiff 0.020 > * {_cel_rmax} 0.040 >= * "
        f"{_step_jit} 0.35 > * x.PanCov 0.45 < *" + (" 1 x.TsukeMix - *" if tsuke_on else "")
    )

    meta_1x = core.akarin.PropExpr(
        clips=[det, det_m1, det_m2, det_p1, det_p2, det_m3, det_m4],
        dict=lambda: dict(
            R3_0=_r3_0_expr,
            R3_1=_r3_1_expr,
            R3_2=_r3_2_expr,
            CadenceConf=_cad_conf_expr,
            FXStepSig=_fx_step_expr,
            PlatRMax="x.RMax a.RMax max",
            Pan3=(
                f"b.PanCov {PanMinCoverage:.4f} >= b.DDiff {PanMinDiff:.6f} >= * "
                f"b.PanCov {CloseupCov:.4f} >= b.DDiff {CloseupDiff:.6f} >= * + "
                f"b.BMax 0.045 >= b.PanCov {CloseupCov:.4f} >= * + 0 > "
                f"1 x.IsFade - * 1 b.IsFade - *"
            ),
            TsukeHold=("x.TsukeMix y.TsukeMix z.TsukeMix a.TsukeMix b.TsukeMix + + + + 0 > x.NotCut * 1 x.IsFade - *" if tsuke_on else "0"),
            IsPanHold=(
                f"x.PanRaw y.PanRaw a.PanRaw + 0 > x.NotCut * x.PanCov {PanHysteresisCov:.4f} >= * x.DDiff {PanMinDiff:.6f} >= * +"
                + (" x.TsukeMix y.TsukeMix z.TsukeMix a.TsukeMix b.TsukeMix + + + + 0 > x.NotCut * +" if tsuke_on else "")
                + " 0 > 1 x.IsFade - *"
            ),
            IsFlash="x.IsFlash",
            B2_1=f"{oc_on} N 0 > * {s3_1} y.IsDup * x.IsOrbBig *" + (" 1 y.TsukeMix - * 1 x.TsukeMix - *" if tsuke_on else ""),
            B3_1=f"{oc_on} N 0 > * {s3_1} y.IsDup * x.IsDup * a.IsOrbBig *" + (" 1 y.TsukeMix - * 1 x.TsukeMix - * 1 a.TsukeMix - *" if tsuke_on else ""),
            B3_2=f"{oc_on} N 1 > * {s3_2} z.IsDup * y.IsDup * x.IsOrbBig *" + (" 1 z.TsukeMix - * 1 y.TsukeMix - * 1 x.TsukeMix - *" if tsuke_on else ""),
            TsukeMix=("x.TsukeMix" if tsuke_on else "0"),
            RMax="x.RMax",
        ),
    )

    s2_0 = "1 y.IsDup - *" if StrictCadenceOnly else ""
    s2_1 = "1 a.IsDup - *" if StrictCadenceOnly else ""
    _raw_main1s = "y.IsRun1s x.IsRun1s * x.IsRun1s z.IsRun1s * + y.IsFast z.IsFast * x.IsMove * + x.IsFast + 0 >"
    _use_main1s_expr = f"x.IsPanHold 0 {_raw_main1s} ?" if PanRouteToStatic else _raw_main1s

    if ShotProfiles:
        _fx_sig = "x.FXStepSig"
        _pan_sig = "x.IsPanHold x.PanCov 0.22 >= x.DDiff 0.010 >= * y.DDiff z.DDiff min 0.004 >= * + 0 >"
        _hold_cut_sig = "1 x.NotCut - x.IsDup y.IsDup * z.IsDup * + 0 >"
        _std3_sig = "x.IsMove x.R3_0 + x.R3_1 + x.R3_2 + 0 >"
        _shot_id_expr = (
            f"{_hold_cut_sig} 0 "
            f"{_pan_sig} 2 "
            f"{_fx_sig} 4 "
            f"{_use_main1s_expr} 3 "
            f"{_std3_sig} 1 0 ? ? ? ? ?"
        )
    else:
        _shot_id_expr = "0"

    meta_1x = core.akarin.PropExpr(
        clips=[meta_1x, det_m1, det_p1, det_m2],
        dict=lambda: dict(
            R2_0=f"{r2_on} x.R3_0 x.R3_1 + x.R3_2 + 0 = * {s2_0} x.IsDup * z.IsStep *".strip(),
            R2_1=f"{r2_on} x.R3_0 x.R3_1 + x.R3_2 + 0 = * N 0 > * {s2_1} y.IsDup * x.IsStep *".strip(),
            UseMain1s=_use_main1s_expr,
            ShotID=_shot_id_expr,
        ),
    )

    # Pass 2b: Temporal Confidence Memory across adjacent 3s cel holds
    _m1_1x = _shift_backward(meta_1x, 1)
    _m2_1x = _shift_backward(meta_1x, 2)
    _m3_1x = _shift_backward(meta_1x, 3)
    _m4_1x = _shift_backward(meta_1x, 4)

    _cut_clear3 = "x.NotCut y.NotCut * z.NotCut * a.NotCut *"
    _cut_clear4 = f"{_cut_clear3} b.NotCut *"
    _use_a3 = f"{_cut_clear3} a.R3_0 *"
    _use_b4 = f"{_cut_clear4} 1 a.R3_0 - * b.R3_0 *"
    _has_prev3 = f"{_use_a3} {_use_b4} + 0 >"
    _prev3_conf = f"{_use_a3} a.CadenceConf b.CadenceConf ?"
    _conf_mem_expr = f"{_has_prev3} x.CadenceConf 0.65 * {_prev3_conf} 0.35 * + x.CadenceConf ?" if AdaptiveGov else "x.CadenceConf"
    _conf_bad = f"x.CadenceConf {ConfF5Min:.4f} <" if AdaptiveGov else "0"
    _acting_bad = f"x.ShotID 1 = x.PlatRMax {CloseupRawThresh:.6f} > * x.CadenceConf {ConfF5ActingMin:.4f} < *" if (ShotProfiles and AdaptiveGov) else "0"
    _raw_bad_expr = f"{_conf_bad} {_acting_bad} + 0 >" if mode3 == "F5" else "0"

    meta_1x = core.akarin.PropExpr(
        clips=[meta_1x, _m1_1x, _m2_1x, _m3_1x, _m4_1x],
        dict=lambda: dict(
            ConfMem=_conf_mem_expr,
            RawBadR4=_raw_bad_expr,
        ),
    )

    # Pass 3: Hysteresis-stabilized Q3R / Q3S + ForcedR4Why
    _m1_1x = _shift_backward(meta_1x, 1)
    _m2_1x = _shift_backward(meta_1x, 2)
    _m3_1x = _shift_backward(meta_1x, 3)
    _m4_1x = _shift_backward(meta_1x, 4)
    _no_recent_2s = "y.R2_0 y.R2_1 + z.R2_0 + z.R2_1 + 0 ="

    _a_was_bad = f"a.RawBadR4 a.ConfMem {ConfF5ExitMin:.4f} < + 0 >"
    _b_was_bad = f"b.RawBadR4 b.ConfMem {ConfF5ExitMin:.4f} < + 0 >"
    _prev3_bad = f"{_use_a3} {_a_was_bad} * {_use_b4} {_b_was_bad} * + 0 >"
    _mem_hold_r4 = (
        f"{_prev3_bad} x.ConfMem {ConfF5ExitMin:.4f} < x.CadenceConf {ConfF5ExitMin:.4f} < + 0 > *"
        if (AdaptiveGov and mode3 == "F5") else "0"
    )
    _force_r4 = f"x.RawBadR4 {_mem_hold_r4} + 0 >"
    _adaptive_why = f"x.RawBadR4 1 {_mem_hold_r4} 4 0 ? ?"

    _q3s_expr = "x.TsukeHold" if (tsuke_on and (tsuke_mode == "S4" or _gov3_on) and mode3 not in ("off", "H2")) else "0"
    if mode3 == "R4":
        _q3r_expr = "1 x.TsukeHold -" if _q3s_expr != "0" else "1"
        _forced_why_expr = "0"
    elif mode3 == "F5" and _gov3_on:
        if PlainPan3Mode == "full":
            _q3r_expr = "0"
            _forced_why_expr = "0"
        elif PlainPan3Mode == "steady" or _duty_3s <= 0:
            _q3r_expr = "1 x.TsukeHold -" if tsuke_on else "1"
            _forced_why_expr = "1 x.TsukeHold - 2 *" if _q3s_expr != "0" else "2"
        else:
            _pan_keep_f = f"1 a.R3_0 - N 3 / floor {_duty_3s} % 0 = + 0 >"
            _keep_pan = f"x.R3_0 x.Pan3 * {_pan_keep_f} * {_no_recent_2s} * 1 {_force_r4} - *"
            if ShotProfiles and GovStdDuty > 0:
                _keep_std = f"x.R3_0 1 x.Pan3 - * x.ShotID 1 = * N 3 / floor {GovStdDuty} % 0 = * {_no_recent_2s} * 1 {_force_r4} - *"
                _keep_f3 = f"{_keep_pan} {_keep_std} + 0 >"
            else:
                _keep_f3 = _keep_pan
            _q3r_expr = f"1 x.TsukeHold - 1 {_keep_f3} - *"
            _forced_why_expr = f"1 x.TsukeHold - {_keep_f3} 0 {_force_r4} {_adaptive_why} 2 ? ? *"
    elif mode3 == "F5" and (AdaptiveGov or ShotProfiles):
        _q3r_expr = f"1 x.TsukeHold - {_force_r4} *" if _q3s_expr != "0" else _force_r4
        _forced_why_expr = f"1 x.TsukeHold - {_adaptive_why} *" if _q3s_expr != "0" else _adaptive_why
    else:
        _q3r_expr = "0"
        _forced_why_expr = "0"

    _q2_hit = f"z.R2_0 N 2 / floor {_duty_2s} % 0 = *"
    _q2s_expr = f"x.TsukeHold {_q2_hit} *" if (_duty_2s > 0 and tsuke_on) else "0"
    _q2r_expr = f"1 x.TsukeHold - {_q2_hit} *" if (_duty_2s > 0 and Budget2sGuard != "tsuke") else "0"

    meta_1x = core.akarin.PropExpr(
        clips=[meta_1x, _m1_1x, _m2_1x, _m3_1x, _m4_1x],
        dict=lambda: dict(
            Q3S=_q3s_expr,
            Q3R=_q3r_expr,
            Q2S=_q2s_expr,
            Q2R=_q2r_expr,
            ForcedR4Why=_forced_why_expr,
        ),
    )

    _m1_1x = _shift_backward(meta_1x, 1)
    _m2_1x = _shift_backward(meta_1x, 2)
    _tk_on = "1" if (TsukeParallax and tsuke_on) else "0"
    meta_1x = core.akarin.PropExpr(
        clips=[meta_1x, _m1_1x, _m2_1x],
        dict=lambda: dict(
            Run3S="x.R3_0 x.Q3S * x.R3_1 y.Q3S * + x.R3_2 z.Q3S * + 0 >",
            Run3R="x.R3_0 x.Q3R * x.R3_1 y.Q3R * + x.R3_2 z.Q3R * + 0 >",
            Run2S="x.R2_0 x.Q2S * x.R2_1 y.Q2S * + 0 >",
            Run2R="x.R2_0 x.Q2R * x.R2_1 y.Q2R * + 0 >",
            RunTk=f"{_tk_on} x.R3_0 x.TsukeHold * x.R3_1 y.TsukeHold * + x.R3_2 z.TsukeHold * + x.R2_0 x.TsukeHold * + x.R2_1 y.TsukeHold * + 0 > *",
            RunR4Why="x.R3_0 x.ForcedR4Why x.R3_1 y.ForcedR4Why x.R3_2 z.ForcedR4Why 0 ? ? ?",
            RunFX=("x.R3_0 x.ShotID 4 = * x.R3_1 y.ShotID 4 = * + x.R3_2 z.ShotID 4 = * + 0 >" if (ShotProfiles and FXCopySig) else "0"),
            LatchedConf="x.R3_1 y.CadenceConf x.R3_2 z.CadenceConf x.CadenceConf ? ?",
            LatchedConfMem="x.R3_1 y.ConfMem x.R3_2 z.ConfMem x.ConfMem ? ?",
            LatchedShot="x.R3_1 y.ShotID x.R3_2 z.ShotID x.ShotID ? ?",
        ),
    )

    if MainDwell and static_active:
        meta_1x = core.akarin.PropExpr(
            clips=[meta_1x, _shift_backward(meta_1x, 1), _shift_forward(meta_1x, 1)],
            dict=lambda: dict(UseMain1s="x.UseMain1s y.UseMain1s z.UseMain1s + x.IsFast + 0 > *"),
        )

    meta_2x = core.std.Interleave([meta_1x, meta_1x])

    if SkipStaticRife:
        odd_fallback = "x.UseMain1s 1 x.IsMove 2 0 ? ?" if (AntiPingPong1s and static_active) else "x.IsMove 1 0 ?"
    else:
        odd_fallback = (
            "x.UseMain1s 1 x.IsMove x.IsDup + 0 > 2 0 ? ?"
            if (AntiPingPong1s and static_active)
            else "x.IsMove x.IsDup + 0 > 1 0 ?"
        )

    c31 = 1 if mode3 in ("F5", "R4") else 0
    c32 = c31
    h31 = 1 if mode3 == "H2" else 0
    h32 = h31
    c20 = 1 if mode2 == "full" else 0
    c21 = 1 if mode2 in ("full", "balanced") else 0
    h21 = 1 if mode2 == "half" else 0

    _c30_full = "1 x.Run3R - x.Run3S + 0 >" if (mode3 in ("F5", "R4")) else "0"
    any_odd = "x.R3_0 x.R3_1 + x.R3_2 + x.R2_0 x.R2_1 + + 0 >"
    comp_odd = f"x.R3_0 {_c30_full} * x.R3_1 {c31} * + x.R3_2 {c32} * + x.R2_0 {c20} * 1 x.Run2R - * + x.R2_1 {c21} * + 0 >"
    hold_odd = f"x.R3_1 {h31} * x.R3_2 {h32} * + x.R2_1 {h21} * + 0 >"
    odd_tail = f"x.B3_1 5 {odd_fallback} ?"
    odd_pick = f"{any_odd} {comp_odd} 2 {hold_odd} 3 0 ? ? {odd_tail} ?"
    even_merge = "x.R3_1 1 x.Run3S - * x.R3_2 + x.R2_1 1 x.Run2S - * + 0 >"
    even_pick = f"{even_merge} 2 x.B2_1 x.B3_2 + 0 > 4 0 ? ?"
    _fx_copy = "x.RunFX x.IsFlash + 0 >"
    _rife_pick_expr = f"{_fx_copy} 0 N 2 % {odd_pick} {even_pick} ? ?"

    _oft_a_raw = (
        "x.RunTk 0 "
        "x.R3_1 1 x.Run3S - * x.R3_2 2 x.Run3S - * + x.R2_1 1 x.Run2S - * + "
        "?"
    )
    _oft_b_raw = "x.R3_0 N 2 % * 1 x.Run3S - * 2 x.R3_1 x.R2_0 N 2 % * 1 x.Run2S - * + 0 > 1 0 ? ?"

    _mask_odd_r = "x.R3_2 6 x.R3_1 0 0 ? ?" if R4Exact else "x.R3_2 10 x.R3_1 8 0 ? ?"
    _mask_odd_s = "x.R3_2 2 x.R3_1 1 0 ? ?"
    _mask_odd_f = "x.R3_2 6 x.R3_0 3 x.R2_1 1 x.Run2S - * x.Run2R 12 2 ? x.R2_0 1 x.Run2S - * 1 0 ? ? ? ?"
    _mask_odd_raw = f"x.Run3R {_mask_odd_r} x.Run3S {_mask_odd_s} {_mask_odd_f} ? ?"

    _mask_even_r = "x.R3_2 12 x.R3_1 11 0 ? ?" if R4Exact else "x.R3_2 9 x.R3_1 7 0 ? ?"
    _mask_even_f = "x.R3_2 5 x.R3_1 4 x.R2_1 x.Run2R * 11 0 ? ? ?"
    _mask_even_raw = f"x.Run3R {_mask_even_r} x.Run3S 0 {_mask_even_f} ? ?"

    _diag_model_expr = f"{_rife_pick_expr} p! p@ 0 = 0 p@ 1 = 1 2 ? ?"
    _in_3s = "x.R3_0 x.R3_1 + x.R3_2 + 0 >"
    _in_2s = "x.R2_0 x.R2_1 + 0 >"
    _diag_cad_expr = (
        f"{_rife_pick_expr} p! "
        f"p@ 0 = 0 "
        f"p@ 1 = 1 "
        f"p@ 4 >= 7 "
        f"p@ 3 = 6 "
        f"x.Run3S 0 > 5 "
        f"x.Run3R 0 > 4 "
        f"{_in_3s} 3 "
        f"{_in_2s} 2 8 ? ? ? ? ? ? ? ?"
    )
    _diag_gov_expr = (
        f"1 x.NotCut - 5 "
        f"{_fx_copy} 4 "
        f"x.Run3S x.Run2S + 0 > 2 "
        f"x.RunR4Why 2 = x.Run2R + 0 > 1 "
        f"x.RunR4Why 1 = 3 "
        f"x.RunR4Why 4 = 6 0 ? ? ? ? ? ?"
    )
    _diag_reject_expr = (
        f"{_fx_copy} 3 "
        f"x.Run3S 0 > 4 "
        f"x.RunR4Why 2 = 2 "
        f"x.RunR4Why 1 = 1 "
        f"x.RunR4Why 4 = 6 "
        f"x.IsPanHold x.UseMain1s 0 = * 5 0 ? ? ? ? ? ?"
    )

    meta_2x = core.akarin.PropExpr(
        clips=[meta_2x],
        dict=lambda: dict(
            RifeMergeAOft=f"{_oft_a_raw} 0 max 2 min",
            RifeMergeBOft=f"{_oft_b_raw} 0 max 2 min",
            RifeMergeMaskIdx=f"N 2 % {_mask_odd_raw} {_mask_even_raw} ? 0 max 12 min",
            RifePick=_rife_pick_expr,
            DiagShot="x.LatchedShot",
            DiagCadence=_diag_cad_expr,
            DiagReject=_diag_reject_expr,
            DiagGov=_diag_gov_expr,
            DiagModel=_diag_model_expr,
            CadenceConf="x.LatchedConf",
            ConfMem="x.LatchedConfMem",
            OutputParity="N 2 %",
            IsMove="x.IsMove",
            OddAny=any_odd,
            OddComposite=comp_odd,
            OddHold=hold_odd,
            OddFallback=odd_fallback,
            EvenMerge=even_merge,
            EvenOrbit="x.B2_1 x.B3_2 + 0 >",
        ),
    )

    timesteps = [0.5, 0.25, 0.75, 1.0 / 6.0, 2.0 / 6.0, 4.0 / 6.0, 5.0 / 6.0, 0.2, 0.4, 0.6, 0.8, 1.0 / 3.0, 2.0 / 3.0]

    restrain_on = bool(LimbRestrain < 1.0 and static_active)
    prx_a = prx_b = None
    if restrain_on:
        try:
            prx = core.resize.Bilinear(
                det_y,
                width=max(16, src_w // RestrainDiv),
                height=max(16, src_h // RestrainDiv),
                format=vs.GRAY8,
            )
            prx_m1 = _shift_backward(prx, 1)
            prx_m2 = _shift_backward(prx, 2)
            prx_a = core.akarin.Select(
                clip_src=[core.std.Interleave([prx, prx]), core.std.Interleave([prx_m1, prx_m1]), core.std.Interleave([prx_m2, prx_m2])],
                prop_src=[meta_2x],
                expr="x.RifeMergeAOft",
            )
            prx_shifted = [core.std.Interleave([_shift_forward(prx, k), _shift_forward(prx, k)]) for k in (1, 2, 3)]
            prx_b = core.akarin.Select(clip_src=prx_shifted, prop_src=[meta_2x], expr="x.RifeMergeBOft")
        except Exception:
            _log("limb-restraint proxies FAILED, restraint disabled:\n" + traceback.format_exc())
            restrain_on = False

    _limb_diag = {}

    def _restrain_mask(merge_mask, pw_, ph_):
        gain = 255.0 / max(1.0, float(RestrainD1 - RestrainD0))
        lm0 = core.akarin.Expr([prx_a, prx_b], f"x y - abs {float(RestrainD0):.1f} - {gain:.4f} * 0 max 255 min")
        cov = core.std.PlaneStats(lm0, prop="C")
        lm = core.std.BoxBlur(core.std.Maximum(lm0), hradius=2, vradius=2)
        _limb_diag["cov"] = cov
        _limb_diag["lm"] = core.std.PlaneStats(lm, prop="M")
        t_lo = core.akarin.Select(
            clip_src=[core.std.BlankClip(lm, format=vs.GRAYH, color=t, length=target_len) for t in timesteps],
            prop_src=[meta_2x],
            expr="x.RifeMergeMaskIdx",
        )
        r_lo = core.akarin.Expr(
            [t_lo, lm],
            f"y 255 / {1.0 - LimbRestrain:.4f} * w! x dup * 3 2 x * - * x - w@ * x +",
            format=vs.GRAYH,
        )
        restrained = core.resize.Bilinear(r_lo, width=pw_, height=ph_)
        return core.akarin.Select(
            clip_src=[restrained, merge_mask],
            prop_src=[cov, meta_2x],
            expr=f"y.TsukeHold y.Run3S + y.Run2S + 0 > x.CAverage {RestrainPanCoverage:.4f} > + 0 > 1 0 ?",
        )

    def _build_static_lane(tag, wh):
        w_, h_ = wh
        fit_wh = _fit_dims_even(src_w, src_h, w_, h_, PreserveAspectInInference)
        aspect_borders = _canvas_borders(fit_wh, (w_, h_))
        pad_w = (-w_) % _stat_align
        pad_h = (-h_) % _stat_align
        pw_, ph_ = w_ + pad_w, h_ + pad_h

        rgbh = _resize_clip(
            src_clip, fit_wh[0], fit_wh[1], vs.RGBH, StaticDownResizer, matrix_in_s=matrix_name, dither_type="none"
        )
        rgbh = _pad_to_canvas(rgbh, w_, h_, aspect_borders)
        rgbh_pad = _pad_mod(rgbh, pad_w, pad_h)

        s0_2x = core.std.Interleave([rgbh_pad, rgbh_pad])
        sm1_p = _shift_backward(rgbh_pad, 1)
        sm2_p = _shift_backward(rgbh_pad, 2)
        sm1_2x = core.std.Interleave([sm1_p, sm1_p])
        sm2_2x = core.std.Interleave([sm2_p, sm2_p])
        s1_p = _shift_forward(rgbh_pad, 1)
        s2_p = _shift_forward(rgbh_pad, 2)
        s3_p = _shift_forward(rgbh_pad, 3)
        s1_2x = core.std.Interleave([s1_p, s1_p])
        s2_2x = core.std.Interleave([s2_p, s2_p])
        s3_2x = core.std.Interleave([s3_p, s3_p])

        merge_a = core.akarin.Select(clip_src=[s0_2x, sm1_2x, sm2_2x], prop_src=[meta_2x], expr="x.RifeMergeAOft")
        merge_b = core.akarin.Select(clip_src=[s1_2x, s2_2x, s3_2x], prop_src=[meta_2x], expr="x.RifeMergeBOft")
        mask_clips = [core.std.BlankClip(rgbh_pad, format=vs.GRAYH, color=t, length=target_len) for t in timesteps]
        merge_mask = core.akarin.Select(clip_src=mask_clips, prop_src=[meta_2x], expr="x.RifeMergeMaskIdx")
        if restrain_on:
            try:
                merge_mask = _restrain_mask(merge_mask, pw_, ph_)
                _log(f"limb restraint x{LimbRestrain:.2f} active on {tag} lane")
            except Exception:
                _log("limb-restraint mask FAILED, using plain timesteps:\n" + traceback.format_exc())

        node, static_impl = _run_lane_interp(tag, merge_a, merge_b, merge_mask, trt_static_kwargs, StaticScale, _use_neo_static)
        node = _crop_mod(node, pad_w, pad_h)
        node = _crop_borders(node, aspect_borders)
        _log(f"{tag} {static_impl} cropped back to {fit_wh[0]}x{fit_wh[1]}")

        yuv = _resize_clip(
            node, src_w, src_h, target_fmt, StaticUpResizer, matrix_s=matrix_name, dither_type=out_dither
        )
        yuv = _apply_luma_recovery(yuv, StaticEdgeSharpen)
        return core.std.AssumeFPS(yuv, fpsnum=out_fps.numerator, fpsden=out_fps.denominator), static_impl

    lane_h_list = [static_h] + [h for h in (1080, 960, 896, 832, 768, 704, 640) if h < static_h]
    merge_yuv = src_2x
    _static_impl = "OFF"
    if static_active:
        for _i, _h in enumerate(lane_h_list):
            _wh = _scaled_dims(src_w, src_h, _h, AlignMod64)
            try:
                merge_yuv, _static_impl = _build_static_lane("2s/3s", _wh)
                stat_wh = _wh
                break
            except Exception:
                _log(f"static lane @ {_wh[0]}x{_wh[1]} FAILED:\n" + traceback.format_exc())
                if _i == len(lane_h_list) - 1:
                    raise
        if stat_wh != _scaled_dims(src_w, src_h, static_h, AlignMod64):
            _log(f"static lane fell back to {stat_wh[0]}x{stat_wh[1]}")
    else:
        _log("static lane disabled (Static2s='off', Static3s='off')")

    rife_2x_yuv = _resize_clip(
        rife_2x_rgbh, src_w, src_h, target_fmt, MainResizer, matrix_s=matrix_name, dither_type=out_dither
    )
    rife_2x_yuv = _apply_luma_recovery(rife_2x_yuv, MainEdgeSharpen)
    rife_2x_yuv = core.std.AssumeFPS(rife_2x_yuv, fpsnum=out_fps.numerator, fpsden=out_fps.denominator)

    def _lock_pair(interp_clip, anchor_clip, ya_clip, yb_clip, interleave_1x: bool, measure_lk: bool, fade_gate=None):
        _bits = src_clip.format.bits_per_sample
        _scale = float(1 << max(0, _bits - 8))
        _peak = (1 << _bits) - 1
        _tol = StaticLockTol * _scale
        _edge = StaticLockEdge * _scale
        _expr = (
            f"x y - abs {_tol:.4f} <= "
            f"x[-1,-1] x[0,-1] + x[1,-1] + x[-1,0] + x + x[1,0] + x[-1,1] + x[0,1] + x[1,1] + 9 / x - abs {_edge:.4f} > "
            f"* {_peak} 0 ?"
        )
        _mask = core.akarin.Expr([ya_clip, yb_clip], _expr)
        if interleave_1x:
            _mask = core.std.Interleave([_mask, _mask])
        _planes = [0, 1, 2] if StaticLockChroma else [0]
        _locked = core.std.MaskedMerge(interp_clip, anchor_clip, _mask, planes=_planes, first_plane=True)
        if fade_gate is not None:
            _locked = core.akarin.Select(
                clip_src=[_locked, interp_clip],
                prop_src=[fade_gate],
                expr="x.IsFade x.IsPanHold x.PanCov 0.5 >= * + 0 >",
            )
        if measure_lk:
            _lk_src = core.akarin.Expr([_mask], f"x {_peak} /", format=vs.GRAYS)
            if fade_gate is not None:
                _lk_src = core.akarin.Select(
                    clip_src=[_lk_src, core.std.BlankClip(_lk_src, color=0.0)],
                    prop_src=[fade_gate],
                    expr="x.IsFade x.IsPanHold x.PanCov 0.5 >= * + 0 >",
                )
            _lk_stat = core.std.PlaneStats(_lk_src, prop="LK")
            _locked = core.std.CopyFrameProps(_locked, _lk_stat, props=["LKAverage"])
        return core.std.AssumeFPS(_locked, fpsnum=out_fps.numerator, fpsden=out_fps.denominator)

    _measure_lk = bool(DiagHUD or TsukeDebug)
    _main_locked = False
    _stat_locked = False
    if StaticLockMode != "off":
        if StaticLockMode in ("main", "both"):
            try:
                rife_2x_yuv = _lock_pair(
                    rife_2x_yuv,
                    src_2x,
                    det_y,
                    _shift_forward(det_y, 1),
                    interleave_1x=True,
                    measure_lk=_measure_lk,
                    fade_gate=meta_2x,
                )
                _main_locked = True
            except Exception:
                _log("StaticLock(main) FAILED, continuing unlocked:\n" + traceback.format_exc())
        if static_active and StaticLockMode in ("static", "both"):
            try:
                _y0_2x = core.std.Interleave([det_y, det_y])
                _y1_p = _shift_forward(det_y, 1)
                _y1_2x = core.std.Interleave([_y1_p, _y1_p])
                _src_m1 = _shift_backward(src_clip, 1)
                _src_m2 = _shift_backward(src_clip, 2)
                _src_m1_2x = core.std.Interleave([_src_m1, _src_m1])
                _src_m2_2x = core.std.Interleave([_src_m2, _src_m2])
                _ym1 = _shift_backward(det_y, 1)
                _ym2 = _shift_backward(det_y, 2)
                _ym1_2x = core.std.Interleave([_ym1, _ym1])
                _ym2_2x = core.std.Interleave([_ym2, _ym2])
                _y2_p = _shift_forward(det_y, 2)
                _y3_p = _shift_forward(det_y, 3)
                _y2_2x = core.std.Interleave([_y2_p, _y2_p])
                _y3_2x = core.std.Interleave([_y3_p, _y3_p])
                _stat_anchor_2x = core.std.AssumeFPS(
                    core.akarin.Select(clip_src=[src_2x, _src_m1_2x, _src_m2_2x], prop_src=[meta_2x], expr="x.RifeMergeAOft"),
                    fpsnum=out_fps.numerator,
                    fpsden=out_fps.denominator,
                )
                _stat_ya = core.akarin.Select(clip_src=[_y0_2x, _ym1_2x, _ym2_2x], prop_src=[meta_2x], expr="x.RifeMergeAOft")
                _stat_yb = core.akarin.Select(clip_src=[_y1_2x, _y2_2x, _y3_2x], prop_src=[meta_2x], expr="x.RifeMergeBOft")
                merge_yuv = _lock_pair(
                    merge_yuv,
                    _stat_anchor_2x,
                    _stat_ya,
                    _stat_yb,
                    interleave_1x=False,
                    measure_lk=_measure_lk,
                    fade_gate=meta_2x,
                )
                _stat_locked = True
            except Exception:
                _log("StaticLock(static) FAILED, continuing unlocked:\n" + traceback.format_exc())
        _log(f"static lock active: mode={StaticLockMode}:{StaticLockStyle} tol={StaticLockTol} edge={StaticLockEdge} chroma={StaticLockChroma} wide-pan bypass=on")

    _src_diag_2x = core.std.SetFrameProps(src_2x, LKAverage=0.0) if _measure_lk else src_2x
    _main_mux = rife_2x_yuv if (not _measure_lk or _main_locked) else core.std.SetFrameProps(rife_2x_yuv, LKAverage=0.0)
    _stat_mux = merge_yuv if (not _measure_lk or _stat_locked) else core.std.SetFrameProps(merge_yuv, LKAverage=0.0)

    merge_prev_yuv = _src_diag_2x
    if h21 or h31 or h32:
        merge_prev_yuv = core.std.AssumeFPS(
            _shift_backward(_stat_mux, 1), fpsnum=out_fps.numerator, fpsden=out_fps.denominator
        )
    merge_next1_yuv = merge_next2_yuv = _src_diag_2x
    if OrbitStepCadence:
        merge_next1_yuv = core.std.AssumeFPS(
            _shift_forward(_stat_mux, 1), fpsnum=out_fps.numerator, fpsden=out_fps.denominator
        )
        merge_next2_yuv = core.std.AssumeFPS(
            _shift_forward(_stat_mux, 2), fpsnum=out_fps.numerator, fpsden=out_fps.denominator
        )
    select_clips = [_src_diag_2x, _main_mux, _stat_mux, merge_prev_yuv, merge_next1_yuv, merge_next2_yuv]

    out_clip = core.akarin.Select(
        clip_src=select_clips,
        prop_src=[meta_2x],
        expr="x.RifePick",
    )
    out_clip = core.std.AssumeFPS(out_clip, fpsnum=out_fps.numerator, fpsden=out_fps.denominator)

    if (DiagHUD or TsukeDebug) and hasattr(core, "text"):
        try:
            _hud_props = [
                "DiagShot", "DiagCadence", "DiagReject", "DiagGov", "DiagModel",
                "CadenceConf", "ConfMem", "LKAverage",
                "DDiff", "BMax", "RMax", "PanCov", "RifePick",
                "RifeMergeAOft", "RifeMergeBOft", "RifeMergeMaskIdx",
                "R3_0", "R3_1", "R3_2", "R2_0", "R2_1", "Run3R", "Run3S", "OutputParity",
            ]
            if TsukeDebug and tsuke_on:
                _hud_props = _hud_props + [
                    "IsMove", "Q3S", "Q3R", "Q2S", "Q2R", "ForcedR4Why", "RunR4Why", "RunFX",
                    "Run2S", "Run2R", "RunTk", "B2_1", "B3_1", "B3_2",
                    "OddAny", "OddComposite", "OddHold", "OddFallback", "EvenMerge", "EvenOrbit",
                    "TsukeMix", "TsukeHold", "Pan3", "IsPanHold", "IsFlash", "UseMain1s",
                    "IsDup", "IsStep", "IsOrbBig", "IsFast", "NotCut",
                ]
            _hud_props = list(dict.fromkeys(_hud_props))
            _copy_props = [p for p in _hud_props if p != "LKAverage"]
            out_clip = core.std.CopyFrameProps(out_clip, meta_2x, props=_copy_props)
            if "cov" in _limb_diag and "lm" in _limb_diag:
                out_clip = core.std.CopyFrameProps(out_clip, _limb_diag["cov"], props=["CAverage"])
                out_clip = core.std.CopyFrameProps(out_clip, _limb_diag["lm"], props=["MAverage"])
                _hud_props = _hud_props + ["CAverage", "MAverage"]
            out_clip = core.text.FrameProps(out_clip, props=_hud_props, alignment=7)
            if DiagHUD and hasattr(core.text, "Text"):
                _legend = (
                    f"ADAPTIVE HYBRID v16.48.12 | main={_main_impl} static={_static_impl}({stat_wh[0]}x{stat_wh[1]}) | audit={len(_audit_notes)} notes\n"
                    f"Shot: 0=Hold/Cut 1=3sStd 2=Pan 3=Action1s 4=JitterFX | Model: 0=Copy 1=Main 2=Static\n"
                    f"Cad:  0=Copy 1=1sMain 2=2s 3=F5 4=R4 5=S4 6=H2 7=Orbit 8=StatHold | LKAverage=LockMaskFrac\n"
                    f"Gov:  0=None 1=Budg 2=Tsuke 3=Conf 4=FXCopy 5=Cut 6=MemHold | Rej: 0=None 1=LowConf 2=Budg 3=FXCopy 4=Tsuke 5=1sPan 6=MemHold"
                )
                out_clip = core.text.Text(out_clip, text=_legend, alignment=1)
        except Exception:
            _log("diag/tsuke HUD overlay FAILED:\n" + traceback.format_exc())

    out_clip = core.std.SetFrameProps(out_clip, _DurationNum=out_fps.denominator, _DurationDen=out_fps.numerator)
    out_clip.set_output()
    _log(
        f"pipeline ready -> {out_clip.width}x{out_clip.height} {out_clip.format.name} "
        f"@ {out_fps.numerator}/{out_fps.denominator} fps | impl main={_main_impl} static={_static_impl} | "
        f"static lane {stat_wh[0]}x{stat_wh[1]} (pad mod{_stat_align}) | adaptive={AdaptiveGov} shots={ShotProfiles} "
        f"audit={len(_audit_notes)} | limb restraint {'x%.2f' % LimbRestrain if restrain_on else 'off'} | "
        f"tsuke={tsuke_mode if tsuke_on else 'off'} | lock={StaticLockMode}:{StaticLockStyle}{'+uv' if (StaticLockMode != 'off' and StaticLockChroma) else ''} | hud={DiagHUD}"
    )
except Exception:
    _log("INIT ERROR:\n" + traceback.format_exc())
    raise