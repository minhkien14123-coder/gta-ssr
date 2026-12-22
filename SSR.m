//
//  ssr.m — dựng lại từ SSR.dylib (arm64). Screen-space reflection / mặt đường ướt cho game Metal.
//  Đây là mã viết lại từ mã máy: logic và hằng số bám theo bản gốc,
//  tên biến cục bộ và chú thích là đặt mới. Shader Metal lấy nguyên văn từ dylib.
//
//  Build (macOS + Xcode):
//    xcrun -sdk iphoneos clang -arch arm64 -dynamiclib -fobjc-arc -O2 -miphoneos-version-min=13.0 \
//      -framework Foundation -framework UIKit -framework Metal -framework QuartzCore \
//      -install_name @rpath/SSR.dylib -o SSR.dylib ssr.m
//

#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#import <os/lock.h>
#include <math.h>
#include <unistd.h>

// Giọt mưa bám màn hình: 1 = bật (bản này để thưa), 0 = TẮT.
#define SSR_ENABLE_DROPS 1

// Độ nét phản chiếu khi trời mưa: 0 = nhoè như bản gốc, 1 = soi gương.
#define SSR_RAIN_SHARP 0.6f

// ---------------------------------------------------------------------------
// Tham số truyền vào shader (140 byte, khớp struct trong Metal)
// ---------------------------------------------------------------------------
typedef struct {
    float nearZ, farZ, tanHalfFovY, aspect;
    uint32_t reversedZ, maxSteps;
    float maxDistance, fadeDistance, thickness, intensity, f0, carMinN;
    uint32_t frameIndex;
    float roadMaxRefl, time, rain, roadRough, puddleAmount, wetDark, wetContrast;
    float carMaxN, dropStrength, puddleMaxRefl, blurBase, blurDist, streak, maxLod;
    float dropDensity, flashAmt, destreak, destreakR, sparkle, dropEdge, drain, sharp;
} SSRParams;
_Static_assert(sizeof(SSRParams) == 140, "SSRParams layout");

#define PROBE_W 96
#define PROBE_H 54
#define PROBE_N (PROBE_W * PROBE_H)

// ---------------------------------------------------------------------------
// Biến toàn cục
// ---------------------------------------------------------------------------
static int      gRainMode    = 0;       // 0 = tự động, 1 = bật, 2 = tắt
static float    gDrainTime   = 4.5f;
static float    gSharpMax    = 1.0f;
static float    gSharp       = 1.0f;
static uint32_t gSteps       = 64;
static BOOL     gDropsUser   = YES;
static float    gDropDensity = 0.7f;
static float    gDropEdge    = 0.3f;
static float    gThrE        = 0.0085f;
static float    gThrT        = 0.2f;
static float    gBaseE       = 0.006f;

static id<MTLDevice>               gDev;
static id<MTLComputePipelineState> gPSO, gPSODrops, gPSOProbe;
static id<MTLTexture>              gScratch, gScratch2, gDepthCopy;
static NSMutableArray             *gCand, *gCandRev;   // depth texture ứng viên + cờ reversed-Z
static id<MTLBuffer>               gProbeBuf[3];
static NSDate                     *gIniDate;

static os_unfair_lock gLock = OS_UNFAIR_LOCK_INIT;
static char       kDrawKey;
static uint32_t   gFrame;
static double     gLastTime;
static BOOL       gAutoRaining;
static float      gDrainHold;       // thời gian chờ trước khi giọt bắt đầu trôi
static float      gRainAmt, gDrain, gDestreak;
static BOOL       gThermalSkip, gHavePrev;
static uint32_t   gDrawW, gDrawH;
static BOOL       gMetalHooked;
static float      gPrevE[PROBE_N];

// trạng thái dò mưa tự động
static float  gAvgE, gAvgT, gBaseL;
static double gOnSince, gLastSeen, gLastProbeLog, gProbeStart, gBlockUntil;

static IMP orig_setFBO, orig_nextDrawable, orig_rce, orig_commit,
           orig_present, orig_presentAt, orig_presentAfter;

static NSString *const kShaderSource =
@"#include <metal_stdlib>\n"
 "using namespace metal;\n"
 "struct SSRParams { float nearZ; float farZ;"
 " float tanHalfFovY; float aspect; uint reversedZ;"
 " uint maxSteps; float maxDistance; float fadeDistance;"
 " float thickness; float intensity; float f0;"
 " float carMinN; uint frameIndex; float roadMaxRefl;"
 " float time; float rain; float roadRough;"
 " float puddleAmount; float wetDark; float wetContrast;"
 " float carMaxN; float dropStrength; float puddleMaxRefl;"
 " float blurBase; float blurDist; float streak;"
 " float maxLod; float dropDensity; float flashAmt;"
 " float destreak; float destreakR; float sparkle;"
 " float dropEdge; float drain; float sharp;"
 " }; struct DropOut { float2 off; float mask;"
 " float trail; float spec; float rim; }; constant float2 kTaps[8] = {"
 " float2(1.0f, 0.0f), float2(-1.0f, 0.0f), float2(0.0f, 1.0f), float2(0.0f, -1.0f), float2(0.7071f, 0.7071f), "
 "float2(-0.7071f, 0.7071f), float2(0.7071f, -0.7071f), float2(-0.7071f, -0.7071f) }"
 "; float luma(float3 c) { return dot(c, float3(0.299f, 0.587f, 0.114f));"
 " } float hash11(float x) { x = fract(x * 0.1031f);"
 " x *= x + 33.33f; x *= x + x; return fract(x);"
 " } float hash21(float2 p) { p = fract(p * float2(123.34f, 456.21f));"
 " p += dot(p, p + float2(45.32f)); return fract(p.x * p.y);"
 " } float3 hash32(float2 p) { float3 q = fract(float3(p.xyx) * float3(0.1031f, 0.1030f, 0.0973f));"
 " q += dot(q, q.yxz + float3(33.33f)); return fract((q.xxy + q.yzz) * q.zyx);"
 " } float vnoise(float2 p) { float2 i = floor(p);"
 " float2 f = fract(p); f = f * f * (3.0f - 2.0f * f);"
 " float a = hash21(i); float b = hash21(i + float2(1.0f, 0.0f));"
 " float c = hash21(i + float2(0.0f, 1.0f));"
 " float d = hash21(i + float2(1.0f, 1.0f));"
 " return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);"
 " } float fbm(float2 p, int oct) { float s = 0.0f;"
 " float a = 0.5f; for (int i = 0; i < oct;"
 " ++i) { s += a * vnoise(p); p = p * 2.03f + float2(17.1f, 9.2f);"
 " a *= 0.5f; } return s; } float linDepth(float z, constant SSRParams &p) {"
 " float zz = (p.reversedZ != 0u) ? (1.0f - z) : z;"
 " return (p.nearZ * p.farZ) / max(p.farZ - zz * (p.farZ - p.nearZ), 1e-5f);"
 " } bool isSky(float z, constant SSRParams &p) {"
 " return (p.reversedZ != 0u) ? (z <= 1e-6f) : (z >= 0.999999f);"
 " } float fetchDepth(depth2d<float, access::read> d, float2 uv) {"
 " float2 sz = float2(float(d.get_width()), float(d.get_height()));"
 " float2 c = clamp(uv * sz, float2(0.0f), sz - float2(1.0f));"
 " return d.read(uint2(c)); } float3 viewPos(float2 uv, float L, constant SSRParams &p) {"
 " float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);"
 " float tx = p.tanHalfFovY * p.aspect; return float3(ndc.x * tx * L, ndc.y * p.tanHalfFovY * L, -L);"
 " } float3 posAt(depth2d<float, access::read> d, float2 uv, constant SSRParams &p) {"
 " float2 u = clamp(uv, float2(0.0f), float2(1.0f));"
 " return viewPos(u, linDepth(fetchDepth(d, u), p), p);"
 " } float rayDiff(float3 O, float3 R, float t, depth2d<float, access::read> d, constant SSRParams &p, thread "
 "float2 &uvOut, thread bool &valid) { float3 Q = O + R * t;"
 " float L = -Q.z; valid = false; uvOut = float2(0.0f);"
 " if (L < p.nearZ) return -1.0f; float tx = p.tanHalfFovY * p.aspect;"
 " float2 ndc = float2(Q.x / (L * tx), Q.y / (L * p.tanHalfFovY));"
 " uvOut = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);"
 " if (uvOut.x < 0.0f || uvOut.y < 0.0f || uvOut.x >= 1.0f || uvOut.y >= 1.0f) return -1.0f;"
 " valid = true; return L - linDepth(fetchDepth(d, uvOut), p);"
 " } float3 gatherRefl(texture2d<float, access::sample> src, float2 hitUV, float radPx, float stretch, float "
 "jit, constant SSRParams &p) { constexpr sampler smp(coord::normalized, address::clamp_to_edge, filter::linear, "
 "mip_filter::linear); float2 inv = 1.0f / float2(float(src.get_width()), float(src.get_height()));"
 " float lod = clamp(log2(max(radPx * sqrt(stretch) * 0.6f, 1.0f)), 0.0f, p.maxLod);"
 " float3 acc = float3(0.0f); float wsum = 0.0f;"
 " for (int i = 0; i < 8; ++i) { float fi = (float(i) + 0.5f) / 8.0f;"
 " float r = sqrt(fi); float a = float(i) * 2.39996323f + jit * 6.2831853f;"
 " float2 o = float2(cos(a) * r, sin(a) * r * stretch) * radPx;"
 " float w = 1.0f - 0.5f * fi; acc += src.sample(smp, hitUV + o * inv, level(lod)).rgb * w;"
 " wsum += w; } return acc / wsum; } kernel void ssr(texture2d<float, access::sample> src [[texture(0)]], depth2d<float, "
 "access::read> depth [[texture(1)]], texture2d<float, access::write> dst [[texture(2)]], constant SSRParams "
 "&p [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {"
 " uint W = src.get_width(); uint H = src.get_height();"
 " if (gid.x >= W || gid.y >= H) return; float2 size = float2(float(W), float(H));"
 " float2 uv = (float2(gid) + 0.5f) / size;"
 " float4 base = src.read(gid); dst.write(base, gid);"
 " float2 dsz = float2(float(depth.get_width()), float(depth.get_height()));"
 " float2 uvD = (floor(clamp(uv * dsz, float2(0.0f), dsz - float2(1.0f))) + 0.5f) / dsz;"
 " float z0 = fetchDepth(depth, uvD); if (isSky(z0, p)) return;"
 " float2 dt = 1.0f / dsz; float L0 = linDepth(z0, p);"
 " float3 P0 = viewPos(uvD, L0, p); float3 Pr = posAt(depth, uvD + float2(dt.x, 0.0f), p);"
 " float3 Pl = posAt(depth, uvD - float2(dt.x, 0.0f), p);"
 " float3 Pd = posAt(depth, uvD + float2(0.0f, dt.y), p);"
 " float3 Pu = posAt(depth, uvD - float2(0.0f, dt.y), p);"
 " float lim = -0.9f * p.farZ; if (Pr.z < lim || Pl.z < lim || Pd.z < lim || Pu.z < lim) return;"
 " float dzxR = fabs(Pr.z - P0.z); float dzxL = fabs(P0.z - Pl.z);"
 " float dzyD = fabs(Pd.z - P0.z); float dzyU = fabs(P0.z - Pu.z);"
 " float edgeJ = 0.14f * L0 + 0.08f; if (min(dzxR, dzxL) > edgeJ || min(dzyD, dzyU) > edgeJ) return;"
 " float3 dx = (dzxR < dzxL) ? (Pr - P0) : (P0 - Pl);"
 " float3 dy = (dzyD < dzyU) ? (Pd - P0) : (P0 - Pu);"
 " float qEps = 2.0e-4f * L0 + 1.0e-4f; bool stairX = (min(dzxR, dzxL) < qEps) && (max(dzxR, dzxL) > 8.0f * "
 "qEps); bool stairY = (min(dzyD, dzyU) < qEps) && (max(dzyD, dzyU) > 8.0f * qEps);"
 " bool scaled = (fabs(dsz.x - size.x) > 0.5f) || (fabs(dsz.y - size.y) > 0.5f);"
 " if (stairX || stairY || scaled) { float2 d4 = dt * 4.0f;"
 " float3 Pr4 = posAt(depth, uvD + float2(d4.x, 0.0f), p);"
 " float3 Pl4 = posAt(depth, uvD - float2(d4.x, 0.0f), p);"
 " float3 Pd4 = posAt(depth, uvD + float2(0.0f, d4.y), p);"
 " float3 Pu4 = posAt(depth, uvD - float2(0.0f, d4.y), p);"
 " float curveTol = 0.05f * L0 + 0.1f; bool wideOK = (Pr4.z > lim) && (Pl4.z > lim) && (Pd4.z > lim) && (Pu4.z "
 "> lim) && (fabs(Pr4.z + Pl4.z - 2.0f * P0.z) < curveTol) && (fabs(Pd4.z + Pu4.z - 2.0f * P0.z) < curveTol);"
 " if (wideOK) { dx = Pr4 - Pl4; dy = Pd4 - Pu4;"
 " } else if (!scaled) { return; } } float3 nraw = cross(dy, dx);"
 " float nlen = length(nraw); if (nlen < 1e-8f) return;"
 " float3 N = nraw / nlen; float3 V = normalize(P0);"
 " if (dot(N, -V) < 0.0f) N = -N; float ny = N.y;"
 " float roadHigh = smoothstep(p.carMaxN - 0.05f, p.carMaxN + 0.05f, ny);"
 " float paintMid = (1.0f - smoothstep(p.carMaxN - 0.08f, p.carMaxN + 0.05f, ny)) * smoothstep(-0.55f, -0.18f, "
 "ny) * 0.90f + smoothstep(p.carMinN, p.carMinN + 0.08f, ny) * (1.0f - roadHigh);"
 " float lumB = luma(base.rgb); float mx = max(base.r, max(base.g, base.b));"
 " float mn = min(base.r, min(base.g, base.b));"
 " float satur = (mx - mn) / max(mx, 1e-3f);"
 " float roadness = (1.0f - smoothstep(0.20f, 0.40f, satur)) * (1.0f - smoothstep(0.45f, 0.75f, lumB));"
 " float roadW = roadHigh * roadness; float paintW = saturate(paintMid + roadHigh * (1.0f - roadness) * 0.35f);"
 " float neutralPaint = 1.0f - smoothstep(0.10f, 0.25f, satur);"
 " float midTonePaint = smoothstep(0.08f, 0.22f, lumB) * (1.0f - smoothstep(0.58f, 0.78f, lumB));"
 " float silverMask = saturate(paintW) * neutralPaint * midTonePaint;"
 " float neutralLuma = luma(base.rgb); float3 neutralSilver = mix(base.rgb, float3(neutralLuma), 0.18f);"
 " neutralSilver = min(neutralSilver * 1.10f + float3(0.008f), float3(1.0f));"
 " base.rgb = mix(base.rgb, neutralSilver, silverMask);"
 " if (silverMask > 0.001f) dst.write(base, gid);"
 " if (roadW + paintW < 0.01f) return; float2 wp = float2(P0.x, P0.z);"
 " float darkness = 1.0f - smoothstep(0.06f, 0.35f, lumB);"
 " float lowN = fbm(wp * 0.40f + float2(3.1f, 7.7f), 4);"
 " float mval = 0.55f * darkness + 0.75f * lowN;"
 " float thr = mix(1.05f, 0.45f, saturate(p.puddleAmount));"
 " float puddle = smoothstep(thr - 0.10f, thr + 0.10f, mval);"
 " float wetK = roadW * mix(1.0f, 1.25f, puddle);"
 " float3 c = base.rgb * (1.0f - p.wetDark * wetK);"
 " c = max((c - float3(0.20f)) * (1.0f + p.wetContrast * wetK) + float3(0.20f), float3(0.0f));"
 " float3 wetBase = c; if (roadW > 0.01f) dst.write(float4(wetBase, base.a), gid);"
 " float rough = roadW * (1.0f - puddle); float distFadeN = 1.0f - smoothstep(18.0f, 70.0f, L0);"
 " float3 Nr = N; if (roadW > 0.01f) { uint xl = (gid.x > 0u) ? gid.x - 1u : 0u;"
 " uint xr = min(gid.x + 1u, W - 1u); uint yu = (gid.y > 0u) ? gid.y - 1u : 0u;"
 " uint yd = min(gid.y + 1u, H - 1u); float gx = luma(src.read(uint2(xr, gid.y)).rgb) - luma(src.read(uint2(xl, "
 "gid.y)).rgb); float gy = luma(src.read(uint2(gid.x, yd)).rgb) - luma(src.read(uint2(gid.x, yu)).rgb);"
 " float2 gradTex = float2(gx, gy); float2 fp = wp * 14.0f;"
 " float eps = 0.05f; float h0 = fbm(fp, 4);"
 " float2 gradN = float2(fbm(fp + float2(eps, 0.0f), 4) - h0, fbm(fp + float2(0.0f, eps), 4) - h0) / eps;"
 " float2 g = gradTex * 3.0f + gradN * 0.35f;"
 " float amp = min(p.roadRough * 0.6f * rough * distFadeN, 0.05f) + min(0.05f * puddle * roadW, 0.010f);"
 " amp *= mix(1.0f, 0.30f, p.sharp); float contrastL = length(gradTex) / (lumB + 0.06f);"
 " float spark = smoothstep(0.30f, 0.90f, contrastL) * rough * distFadeN * p.sparkle * (1.0f - smoothstep(0.25f, "
 "0.60f, lumB)); if (spark > 0.001f) { constexpr sampler smpK(coord::normalized, address::clamp_to_edge, filter::linear, "
 "mip_filter::linear); float kLod = min(4.0f, p.maxLod);"
 " float3 skc = (src.sample(smpK, float2(0.25f, 0.06f), level(kLod)).rgb + src.sample(smpK, float2(0.50f, 0.06f), "
 "level(kLod)).rgb + src.sample(smpK, float2(0.75f, 0.06f), level(kLod)).rgb) / 3.0f;"
 " skc = max(mix(skc, float3(luma(skc)), 0.5f), float3(0.30f));"
 " wetBase += skc * spark * 0.8f; dst.write(float4(wetBase, base.a), gid);"
 " } float3 upv = (fabs(N.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);"
 " float3 T = normalize(cross(upv, N)); float3 B = cross(N, T);"
 " Nr = normalize(N + (T * g.x + B * g.y) * amp);"
 " } float3 R = reflect(V, Nr); if (R.z > -0.02f) return;"
 " float dirFade = smoothstep(0.02f, 0.25f, -R.z);"
 " float surfFade = 1.0f - smoothstep(p.maxDistance, p.maxDistance * 2.5f, L0);"
 " float cosT = saturate(dot(Nr, -V)); float F = p.f0 + (1.0f - p.f0) * pow(1.0f - cosT, 5.0f);"
 " F += paintW * 0.055f; float steepK = mix(0.5f, 1.0f, smoothstep(0.20f, 0.30f, ny));"
 " float surfW = roadW * mix(1.0f, 1.3f, puddle) + paintW * 0.9f * steepK;"
 " if (F * p.intensity * surfW * dirFade * surfFade < 0.002f) return;"
 " float jitter = fract(52.9829189f * fract(dot(float2(gid) + float(p.frameIndex % 64u) * 5.588238f, float2(0.06711056f, "
 "0.00583715f)))); float3 O = P0 + N * (0.01f * L0 + 0.02f);"
 " float stepLen = max(0.035f, L0 * 0.009f) * (0.35f + 1.0f * jitter);"
 " float t = 0.0f; float prevT = 0.0f; bool hit = false;"
 " float2 hitUV = float2(0.0f); float hitT = 0.0f;"
 " for (uint i = 0u; i < p.maxSteps; ++i) {"
 " prevT = t; t += stepLen; stepLen *= 1.045f;"
 " if (t > p.maxDistance) break; float2 uvQ;"
 " bool ok; float diff = rayDiff(O, R, t, depth, p, uvQ, ok);"
 " if (!ok) break; float thick = p.thickness + stepLen * 0.75f;"
 " if (diff > 0.0f && diff < thick) { float lo = prevT;"
 " float hi = t; for (int j = 0; j < 5; ++j) {"
 " float mid = 0.5f * (lo + hi); float2 uvM;"
 " bool okM; float dm = rayDiff(O, R, mid, depth, p, uvM, okM);"
 " if (okM && dm > 0.0f) hi = mid; else lo = mid;"
 " } float2 uvH; bool okH; float finalDiff = rayDiff(O, R, hi, depth, p, uvH, okH);"
 " float hitTolerance = max(p.thickness * 1.5f, 0.06f);"
 " if (okH && finalDiff > 0.0f && finalDiff < hitTolerance) {"
 " hit = true; hitUV = uvH; hitT = hi; } break;"
 " } } float3 refl = float3(0.0f); float strength = 0.0f;"
 " float roadCap = mix(p.roadMaxRefl, 0.60f, p.sharp);"
 " float puddleCap = mix(p.puddleMaxRefl, 0.88f, p.sharp);"
 " float paintCap = mix(0.42f, 0.78f, p.sharp);"
 " float maxStr = mix(mix(roadCap, puddleCap, puddle * roadW), paintCap, saturate(paintW));"
 " float fineN = fbm(wp * 2.3f + float2(11.7f, 4.3f), 3);"
 " float damp = mix(mix(0.30f, 0.80f, p.sharp), 1.0f, smoothstep(0.30f, 0.70f, 0.6f * lowN + 0.4f * fineN));"
 " damp = mix(damp, 1.0f, puddle); float roadK = mix(1.0f, mix(0.5f, 0.95f, p.sharp), saturate(roadW * (1.0f "
 "- puddle))); float baseStr = min(saturate(F * p.intensity * surfW * roadK * mix(1.0f, damp, roadW)), maxStr) "
 "* dirFade * surfFade; float nearK = 0.0f;"
 " float puddleNearK = 0.0f; if (hit) { float objectNear = 1.0f - smoothstep(8.0f, mix(32.0f, 70.0f, p.sharp), "
 "hitT); nearK = objectNear * saturate(roadW) * (1.0f - puddle);"
 " puddleNearK = objectNear * saturate(roadW) * puddle;"
 " float2 e2 = min(hitUV, float2(1.0f) - hitUV);"
 " float edgeFade = smoothstep(0.0f, 0.10f, min(e2.x, e2.y));"
 " float distFade = 1.0f - smoothstep(p.fadeDistance, p.maxDistance, hitT * mix(1.0f, 0.6f, p.sharp));"
 " float dampN = mix(damp, 1.0f, nearK); float roadKN = mix(roadK, 1.0f, nearK);"
 " float capN = mix(maxStr, puddleCap, max(nearK, puddleNearK));"
 " float baseN = min(saturate(F * p.intensity * surfW * roadKN * mix(1.0f, dampN, roadW)), capN) * dirFade "
 "* surfFade; baseN *= mix(1.0f, 1.18f, puddleNearK);"
 " strength = baseN * edgeFade * distFade;"
 " if (strength <= 0.002f) return; float pk = saturate(paintW);"
 " float rr = (mix(p.blurBase, 1.5f, pk) + mix(p.blurDist, 0.12f, pk) * hitT) * size.y * 0.002f;"
 " rr *= mix(1.0f, 0.14f, puddle * roadW);"
 " rr *= mix(1.0f, 0.30f, nearK); rr *= mix(1.0f, 0.38f, saturate(paintW));"
 " rr *= 1.0f + 0.6f * rough * (1.0f - nearK) * p.roadRough;"
 " rr *= mix(1.0f, 0.16f, p.sharp); rr = clamp(rr, 1.0f, 56.0f);"
 " float stretch = 1.0f + (p.streak - 1.0f) * roadW * (1.0f - 0.85f * puddle) * (1.0f - 0.85f * nearK) * (1.0f "
 "- 0.85f * p.sharp); refl = gatherRefl(src, hitUV, rr, stretch, jitter, p);"
 " } else { float skyAmt = roadW * mix(0.40f, 1.0f, puddle);"
 " if (skyAmt < 0.05f || R.y < 0.12f) return;"
 " float skyY = 0.06f * size.y; constexpr sampler smpS(coord::normalized, address::clamp_to_edge, filter::linear, "
 "mip_filter::linear); float skLod = min(4.0f, p.maxLod);"
 " float3 sk = src.sample(smpS, float2(0.25f, 0.06f), level(skLod)).rgb + src.sample(smpS, float2(0.50f, 0.06f), "
 "level(skLod)).rgb + src.sample(smpS, float2(0.75f, 0.06f), level(skLod)).rgb;"
 " refl = sk / 3.0f; strength = baseStr * 0.55f * skyAmt * smoothstep(0.12f, 0.40f, R.y);"
 " if (strength <= 0.002f) return; } float rl = luma(refl);"
 " float glint = smoothstep(0.65f, 1.10f, rl);"
 " refl *= 1.0f + 2.4f * glint * rough; strength = saturate(strength * (1.0f + 0.9f * glint * rough));"
 " float rlum = luma(refl); float3 reflRoad = mix(float3(rlum), refl, 0.80f) * mix(0.85f, 1.0f, glint);"
 " refl = mix(refl, reflRoad, saturate(rough) * (1.0f - 0.85f * nearK));"
 " strength *= 1.0f - 0.35f * (1.0f - glint) * rough * (1.0f - nearK) * (1.0f - p.sharp);"
 " dst.write(float4(mix(wetBase, refl, strength), base.a), gid);"
 " } float slideX(float y, float r1, float r3) {"
 " return 0.5f + (r1 - 0.5f) * 0.3f + 0.07f * sin(y * 5.0f + r3 * 6.283f) + 0.02f * sin(y * 17.0f + r1 * 9.0f);"
 " } DropOut slideLayer(float2 st, float t, float cols, float seed, float density) {"
 " DropOut o; o.off = float2(0.0f); o.mask = 0.0f;"
 " o.trail = 0.0f; o.spec = 0.0f; o.rim = 0.0f;"
 " float2 sc = float2(st.x * cols, st.y * cols * 0.5f);"
 " sc.y += hash11(floor(sc.x) + seed * 13.7f) * 20.0f;"
 " float2 id = floor(sc); float2 l = float2(fract(sc.x), fract(sc.y) * 2.0f);"
 " float3 r = hash32(id + float2(seed * 17.3f, seed * 5.1f));"
 " if (r.x > density) return o; float R0 = 0.11f + 0.07f * r.y;"
 " float life = fract(t * (0.035f + 0.05f * r.y) + r.z);"
 " float s = saturate(life + 0.035f * sin(life * 34.0f + r.z * 6.283f));"
 " float py = mix(0.35f, 1.65f, s); float grow = smoothstep(0.0f, 0.06f, life) * (1.0f - smoothstep(0.93f, "
 "1.0f, life)); float rad = R0 * grow; if (rad < 0.012f) return o;"
 " float tf = 1.0f - smoothstep(0.85f, 1.0f, life);"
 " float3 L = normalize(float3(-0.5f, -0.6f, 0.62f));"
 " float px = slideX(py, r.y, r.z); float2 dv = l - float2(px, py);"
 " float dd = length(dv * float2(1.0f, 0.85f)) / rad;"
 " float2 nn = dv / rad; float nl = length(nn);"
 " if (nl > 1.0f) nn /= nl; nl = min(nl, 1.0f);"
 " float hz = sqrt(max(0.0f, 1.0f - nl * nl));"
 " float m = 1.0f - smoothstep(0.80f, 1.0f, dd);"
 " o.mask = m; o.off = -nn * (rad / cols) * 1.7f * m;"
 " o.spec = pow(saturate(dot(normalize(float3(nn, hz)), L)), 60.0f) * m;"
 " o.rim = smoothstep(0.6f, 1.0f, nl) * m;"
 " if (l.y < py && l.y > 0.35f) { float t01 = (l.y - 0.35f) / max(py - 0.35f, 0.02f);"
 " float xt = slideX(l.y, r.y, r.z); float cd = l.x - xt;"
 " float w = R0 * mix(0.10f, 0.42f, t01); float tm = (1.0f - smoothstep(0.3f * w, w, fabs(cd))) * smoothstep(0.0f, "
 "0.3f, t01) * tf; o.trail = tm; o.off.x += -(cd / max(w, 1e-3f)) * tm * (w / cols) * 0.4f;"
 " float rowsN = 9.0f; float rowId = floor(l.y * rowsN);"
 " float3 hb = hash32(float2(rowId + id.x * 31.0f + seed * 3.0f, id.y * 17.0f + 5.0f));"
 " if (hb.x > 0.4f) { float by = (rowId + 0.25f + 0.5f * hb.y) / rowsN;"
 " if (by < py - 0.6f * R0 && by > 0.4f) {"
 " float br = max(R0 * (0.14f + 0.16f * hb.z) * tf, 1e-3f);"
 " float2 bp = float2(slideX(by, r.y, r.z) + (hb.z - 0.5f) * R0 * 0.9f, by);"
 " float2 bv = l - bp; float bm = 1.0f - smoothstep(0.7f, 1.0f, length(bv) / br);"
 " if (bm > 0.0f) { float2 bn = bv / br; float bl = length(bn);"
 " if (bl > 1.0f) bn /= bl; bl = min(bl, 1.0f);"
 " float bh = sqrt(max(0.0f, 1.0f - bl * bl));"
 " o.off += -bn * (br / cols) * 1.7f * bm;"
 " o.mask = max(o.mask, bm); o.spec = max(o.spec, pow(saturate(dot(normalize(float3(bn, bh)), L)), 60.0f) * "
 "bm); o.rim = max(o.rim, smoothstep(0.6f, 1.0f, bl) * bm);"
 " } } } } return o; } DropOut staticLayer(float2 st, float t, float cols, float seed, float density, float "
 "sz) { DropOut o; o.off = float2(0.0f); o.mask = 0.0f;"
 " o.trail = 0.0f; o.spec = 0.0f; o.rim = 0.0f;"
 " float2 sc = st * cols; float2 id = floor(sc);"
 " float2 l = fract(sc); float3 r = hash32(id + float2(seed * 11.1f, seed * 3.7f));"
 " if (r.x > density) return o; float life = 0.5f + 0.5f * sin(t * (0.04f + 0.08f * r.y) * 6.283f + r.z * 6.283f);"
 " float vis = 0.8f + 0.2f * smoothstep(0.2f, 0.55f, life);"
 " float shake = pow(saturate(sin(t * 1.3f + r.x * 60.0f)), 6.0f);"
 " float2 jit = 0.04f * shake * float2(sin(t * 45.0f + r.y * 50.0f), cos(t * 39.0f + r.z * 50.0f));"
 " float2 pos = float2(0.5f) + (r.yz - 0.5f) * 0.35f + jit;"
 " float rad = sz * (0.45f + 0.55f * r.z) * vis;"
 " if (rad < 0.01f) return o; float2 dv = l - pos;"
 " float2 nn = dv / rad; float nl = length(nn);"
 " float m = 1.0f - smoothstep(0.80f, 1.0f, nl);"
 " if (nl > 1.0f) nn /= nl; nl = min(nl, 1.0f);"
 " float hz = sqrt(max(0.0f, 1.0f - nl * nl));"
 " float3 L = normalize(float3(-0.5f, -0.6f, 0.62f));"
 " o.mask = m; o.off = -nn * (rad / cols) * 1.7f * m;"
 " o.spec = pow(saturate(dot(normalize(float3(nn, hz)), L)), 60.0f) * m;"
 " o.rim = smoothstep(0.6f, 1.0f, nl) * m;"
 " return o; } kernel void ssr_probe(texture2d<float, access::sample> src [[texture(0)]], device float *outE "
 "[[buffer(1)]], constant SSRParams &p [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {"
 " if (gid.x >= 96u || gid.y >= 54u) return;"
 " float2 uv = (float2(gid) + 0.5f) / float2(96.0f, 54.0f);"
 " float e = 0.0f; bool hud = (uv.x < 0.24f && uv.y > 0.78f) || (uv.y < 0.10f && uv.x > 0.78f) || (uv.y > 0.86f "
 "&& uv.x > 0.70f); if (!hud) { constexpr sampler s2(coord::normalized, address::clamp_to_edge, filter::linear);"
 " float2 size = float2(float(src.get_width()), float(src.get_height()));"
 " float rpx = max(2.0f, p.destreakR * size.y);"
 " float2 o = float2(rpx) / size; float2 od = o * 0.7071f;"
 " float lc = luma(src.sample(s2, uv, level(0.0f)).rgb);"
 " float lL = luma(src.sample(s2, uv + float2(-o.x, 0.0f), level(0.0f)).rgb);"
 " float lR = luma(src.sample(s2, uv + float2( o.x, 0.0f), level(0.0f)).rgb);"
 " float lU = luma(src.sample(s2, uv + float2(0.0f, -o.y), level(0.0f)).rgb);"
 " float lD = luma(src.sample(s2, uv + float2(0.0f, o.y), level(0.0f)).rgb);"
 " float a1 = luma(src.sample(s2, uv + float2(-od.x, -od.y), level(0.0f)).rgb);"
 " float a2 = luma(src.sample(s2, uv + float2( od.x, od.y), level(0.0f)).rgb);"
 " float b1 = luma(src.sample(s2, uv + float2( od.x, -od.y), level(0.0f)).rgb);"
 " float b2 = luma(src.sample(s2, uv + float2(-od.x, od.y), level(0.0f)).rgb);"
 " float bg = min(min(max(lL, lR), max(lU, lD)), min(max(a1, a2), max(b1, b2)));"
 " e = clamp(lc - bg, 0.0f, 0.35f); } outE[gid.y * 96u + gid.x] = e;"
 " constexpr sampler s0(coord::normalized, address::clamp_to_edge, filter::linear);"
 " outE[96u * 54u + gid.y * 96u + gid.x] = luma(src.sample(s0, uv, level(0.0f)).rgb);"
 " } float3 destreakRain(texture2d<float, access::sample> src, float2 uv, float2 size, float3 c, constant SSRParams "
 "&p) { if (p.destreak < 0.01f) return c; constexpr sampler s2(coord::normalized, address::clamp_to_edge, filter::linear);"
 " float rpx = max(2.0f, p.destreakR * size.y);"
 " float2 o = float2(rpx) / size; float2 od = o * 0.7071f;"
 " float3 L = src.sample(s2, uv + float2(-o.x, 0.0f), level(0.0f)).rgb;"
 " float3 R = src.sample(s2, uv + float2( o.x, 0.0f), level(0.0f)).rgb;"
 " float3 U = src.sample(s2, uv + float2(0.0f, -o.y), level(0.0f)).rgb;"
 " float3 D = src.sample(s2, uv + float2(0.0f, o.y), level(0.0f)).rgb;"
 " float3 UL = src.sample(s2, uv + float2(-od.x, -od.y), level(0.0f)).rgb;"
 " float3 DR = src.sample(s2, uv + float2( od.x, od.y), level(0.0f)).rgb;"
 " float3 UR = src.sample(s2, uv + float2( od.x, -od.y), level(0.0f)).rgb;"
 " float3 DL = src.sample(s2, uv + float2(-od.x, od.y), level(0.0f)).rgb;"
 " float3 bg = min(min(max(L, R), max(U, D)), min(max(UL, DR), max(UR, DL)));"
 " float3 diff = max(c - bg, float3(0.0f));"
 " float gate = 1.0f - smoothstep(0.22f, 0.45f, luma(diff));"
 " return c - diff * (p.destreak * gate); }"
 " kernel void ssr_drops(texture2d<float, access::sample> src [[texture(0)]], texture2d<float, access::write> "
 "dst [[texture(1)]], constant SSRParams &p [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {"
 " uint W = dst.get_width(); uint H = dst.get_height();"
 " if (gid.x >= W || gid.y >= H) return; float2 size = float2(float(W), float(H));"
 " float2 uv = (float2(gid) + 0.5f) / size;"
 " constexpr sampler smp(coord::normalized, address::clamp_to_edge, filter::linear);"
 " float4 base = src.sample(smp, uv, level(0.0f));"
 " float edge = 1.0f; if (p.dropEdge > 0.01f) {"
 " float ex = fabs(uv.x - 0.5f) * 2.0f; edge = smoothstep(p.dropEdge, min(p.dropEdge + 0.22f, 0.99f), ex);"
 " if (edge < 0.01f) { dst.write(float4(destreakRain(src, uv, size, base.rgb, p), base.a), gid);"
 " return; } } float gl = 0.0f; for (int i = 0;"
 " i < 3; ++i) { for (int j = 0; j < 3; ++j) {"
 " float2 q = float2(0.2f + 0.3f * float(i), 0.2f + 0.3f * float(j));"
 " gl += luma(src.sample(smp, q, level(0.0f)).rgb);"
 " } } gl /= 9.0f; float drn = saturate(p.drain);"
 " float front = mix(-0.15f, 1.25f, drn); float clearK = smoothstep(front - 0.12f, front + 0.12f, uv.y);"
 " float vis = p.dropStrength * saturate(p.rain) * (1.0f - smoothstep(0.55f, 0.85f, gl)) * edge * clearK;"
 " if (vis < 0.01f) { dst.write(float4(destreakRain(src, uv, size, base.rgb, p), base.a), gid);"
 " return; } float night = 1.0f - smoothstep(0.20f, 0.60f, gl);"
 " float asp = size.x / size.y; float2 st = float2(uv.x * asp, uv.y - drn * drn * 1.8f);"
 " float t = p.time + drn * 3.0f; float dd = p.dropDensity;"
 " DropOut a = slideLayer(st, t, 9.0f, 1.0f, 0.040f * dd);"
 " DropOut b = slideLayer(st, t, 22.0f, 2.0f, 0.080f * dd);"
 " DropOut c = staticLayer(st, t, 34.0f, 3.0f, 0.08f * dd, 0.19f);"
 " DropOut d = staticLayer(st, t, 60.0f, 4.0f, 0.13f * dd, 0.22f);"
 " DropOut e = staticLayer(st, t, 110.0f, 5.0f, 0.16f * dd, 0.20f);"
 " float2 off = a.off + b.off + c.off + d.off + e.off;"
 " float m = max(max(max(a.mask, b.mask), max(c.mask, d.mask)), e.mask);"
 " float trail = max(a.trail, b.trail); trail = max(trail, drn * 0.6f * m);"
 " float spec = max(max(max(a.spec, b.spec), max(c.spec, d.spec)), e.spec);"
 " float rim = max(max(max(a.rim, b.rim), max(c.rim, d.rim)), e.rim);"
 " float2 offS = float2(off.x / asp, off.y) * vis;"
 " float2 suv = uv + offS; float3 col = src.sample(smp, suv, level(0.0f)).rgb;"
 " col = destreakRain(src, suv, size, col, p);"
 " float2 px = 1.0f / size; float3 blur = (col + src.sample(smp, suv + float2(px.x * 3.0f, 0.0f), level(0.0f)).rgb "
 "+ src.sample(smp, suv - float2(px.x * 3.0f, 0.0f), level(0.0f)).rgb + src.sample(smp, suv + float2(0.0f, "
 "px.y * 3.0f), level(0.0f)).rgb + src.sample(smp, suv - float2(0.0f, px.y * 3.0f), level(0.0f)).rgb) / 5.0f;"
 " col = mix(col, blur * 0.93f, saturate(trail * (1.0f - m) * 0.8f * vis));"
 " col *= 1.0f - rim * 0.22f * vis; col *= 1.0f + 0.04f * m * vis;"
 " col += float3(spec * vis * (0.30f + 0.90f * night + 2.5f * p.flashAmt));"
 " float fl = p.flashAmt; if (fl > 0.001f) {"
 " float3 tint = float3(0.78f, 0.86f, 1.0f);"
 " col = col * (1.0f + 0.9f * fl) + tint * 0.10f * fl * (0.4f + night);"
 " col += tint * 0.12f * fl * smoothstep(0.55f, 0.0f, uv.y);"
 " } dst.write(float4(col, base.a), gid); }";

// ---------------------------------------------------------------------------
// Log: NSLog + Documents/ssr.log
// ---------------------------------------------------------------------------
static dispatch_queue_t logQueue(void) {
    static dispatch_queue_t q;
    static dispatch_once_t o;
    dispatch_once(&o, ^{ q = dispatch_queue_create("ssr.log", NULL); });
    return q;
}

static NSString *logPath(void) {
    static NSString *p;
    static dispatch_once_t o;
    dispatch_once(&o, ^{
        NSString *dir = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES).firstObject
                        ?: NSTemporaryDirectory();
        p = [dir stringByAppendingPathComponent:@"ssr.log"];
    });
    return p;
}

static void SSRLog(NSString *fmt, ...) NS_FORMAT_FUNCTION(1, 2);
static void SSRLog(NSString *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    NSString *msg = [[NSString alloc] initWithFormat:fmt arguments:ap];
    va_end(ap);
    NSLog(@"[SSR] %@", msg);

    dispatch_async(logQueue(), ^{
        static NSDateFormatter *df;
        static BOOL checkedSize;
        if (!df) {
            df = [NSDateFormatter new];
            [df setDateFormat:@"yyyy-MM-dd HH:mm:ss.SSS"];
        }
        NSFileManager *fm = [NSFileManager defaultManager];
        NSString *path = logPath();
        if (!checkedSize) {
            checkedSize = YES;
            NSDictionary *a = [fm attributesOfItemAtPath:path error:nil];
            if ([a fileSize] > 0x100000) [fm removeItemAtPath:path error:nil];
        }
        NSString *line = [NSString stringWithFormat:@"%@ %@\n", [df stringFromDate:[NSDate date]], msg];
        NSData *data = [line dataUsingEncoding:NSUTF8StringEncoding];
        if ([fm fileExistsAtPath:path]) {
            NSFileHandle *h = [NSFileHandle fileHandleForWritingAtPath:path];
            if (h) {
                [h seekToEndOfFile];
                [h writeData:data];
                [h closeFile];
            }
        } else {
            [data writeToFile:path atomically:NO];
        }
    });
}

// ---------------------------------------------------------------------------
// Nút đổi chế độ mưa (bản gốc có class này nhưng không nơi nào tạo nút)
// ---------------------------------------------------------------------------
@interface SSRToggle : NSObject
+ (void)tap:(UIButton *)sender;
@end

@implementation SSRToggle
+ (void)tap:(UIButton *)sender {
    gRainMode = (int)((uint32_t)(gRainMode + 1) % 3);
    NSString *title = gRainMode == 0 ? @"MƯA: TỰ ĐỘNG" : (gRainMode == 1 ? @"MƯA: BẬT" : @"MƯA: TẮT");
    [sender setTitle:title forState:UIControlStateNormal];
    SSRLog(@"nút mưa: mode=%d (0=tự động, 1=bật, 2=tắt)", gRainMode);
}
@end

// ---------------------------------------------------------------------------
// Tiện ích
// ---------------------------------------------------------------------------
static BOOL hookMethod(Class cls, SEL sel, IMP repl, IMP *orig) {
    Method m = class_getInstanceMethod(cls, sel);
    if (!m) {
        SSRLog(@"swizzle thất bại: -[%s %s] không tồn tại", class_getName(cls), sel_getName(sel));
        return NO;
    }
    IMP cur = method_getImplementation(m);
    if (cur != repl) {
        *orig = cur;
        method_setImplementation(m, repl);
    }
    return YES;
}

static id<MTLComputePipelineState> makePSO(id<MTLLibrary> lib, NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        SSRLog(@"LỖI: không tìm thấy hàm kernel \"%@\" trong library", name);
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [gDev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        SSRLog(@"LỖI tạo MTLComputePipelineState \"%@\": %@ (code %ld)\n%@",
               name, err.localizedDescription, (long)err.code, err.userInfo);
        return nil;
    }
    SSRLog(@"Pipeline \"%@\" OK. maxThreads=%lu execWidth=%lu", name,
           (unsigned long)pso.maxTotalThreadsPerThreadgroup, (unsigned long)pso.threadExecutionWidth);
    return pso;
}

static id<MTLTexture> makeScratch(MTLPixelFormat fmt, NSUInteger w, NSUInteger h,
                                  MTLTextureUsage usage, BOOL mipmapped) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                 width:w
                                                                                height:h
                                                                             mipmapped:mipmapped];
    d.usage = usage;
    d.storageMode = MTLStorageModePrivate;
    return [gDev newTextureWithDescriptor:d];
}

static BOOL sameSizeAndFormat(id<MTLTexture> a, id<MTLTexture> b) {
    return a && a.width == b.width && a.height == b.height && a.pixelFormat == b.pixelFormat;
}

// depth phải cùng tỉ lệ khung và có độ phân giải 0.25x – 2x so với drawable
static BOOL depthSizeMatches(NSUInteger dw, NSUInteger dh, NSUInteger w, NSUInteger h) {
    if (!dw || !dh || !w || !h) return NO;
    double ar = (double)w / (double)h;
    double diff = fabs((double)dw / (double)dh - ar) / ar;
    double scale = (double)dw / (double)w;
    return diff <= 0.04 && scale >= 0.25 && scale <= 2.0;
}

static float clampf(float v, float lo, float hi) { return fmaxf(v > hi ? hi : v, lo); }

// ---------------------------------------------------------------------------
// ssr.ini (cùng thư mục với ssr.log), đọc lại khi file thay đổi
// ---------------------------------------------------------------------------
static void ssrReloadConfig(void) {
    NSString *path = [[logPath() stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"ssr.ini"];
    NSString *text = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil];
    if (!text) {
        static dispatch_once_t once;
        dispatch_once(&once, ^{
            SSRLog(@"không có ssr.ini tại %@ (dùng mặc định rain=%.2f density=%.2f flash=%d)",
                   path, gRainAmt, gDropDensity, 0);
        });
        return;
    }
    NSDate *mod = [[[NSFileManager defaultManager] attributesOfItemAtPath:path error:nil] fileModificationDate];
    if (mod && gIniDate && [mod isEqualToDate:gIniDate]) return;
    gIniDate = mod;

    static dispatch_once_t once;
    dispatch_once(&once, ^{ SSRLog(@"đã đọc ssr.ini tại %@", path); });

    NSCharacterSet *nl = [NSCharacterSet newlineCharacterSet];
    for (NSString *raw in [text componentsSeparatedByCharactersInSet:nl]) {
        NSString *l = [raw stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
        if ([l hasPrefix:@"rain="]) {
            NSString *v = [[l substringFromIndex:5] lowercaseString];
            if ([v hasPrefix:@"auto"]) gRainMode = 0;
            else gRainMode = v.floatValue > 0.01f ? 1 : 2;
        } else if ([l hasPrefix:@"auto_e="]) {
            gThrE = [l substringFromIndex:7].floatValue;
        } else if ([l hasPrefix:@"auto_t="]) {
            gThrT = [l substringFromIndex:7].floatValue;
        } else if ([l hasPrefix:@"edge="]) {
            gDropEdge = clampf([l substringFromIndex:5].floatValue, 0.0f, 0.9f);
        } else if ([l hasPrefix:@"density="]) {
            gDropDensity = clampf([l substringFromIndex:8].floatValue, 0.0f, 3.0f);
        } else if ([l hasPrefix:@"destreak="]) {
            gDestreak = clampf([l substringFromIndex:9].floatValue, 0.0f, 1.0f);
        } else if ([l hasPrefix:@"drain="]) {
            gDrainTime = clampf([l substringFromIndex:6].floatValue, 1.0f, 15.0f);
        } else if ([l hasPrefix:@"sharp="]) {
            gSharpMax = clampf([l substringFromIndex:6].floatValue, 0.0f, 1.0f);
        } else if ([l hasPrefix:@"drops="]) {
            gDropsUser = [l substringFromIndex:6].floatValue > 0.5f;
        }
        // "flash=" có được kiểm tra trong bản gốc nhưng không làm gì
    }
}

// ---------------------------------------------------------------------------
// Dò mưa tự động: phân tích ảnh probe 96x54 sau khi GPU chạy xong
// ---------------------------------------------------------------------------
static void processProbe(uint32_t idx) {
    id<MTLBuffer> buf = gProbeBuf[idx];
    if (!buf) return;
    const float *p = (const float *)buf.contents;
    BOOL hadPrev = gHavePrev;
    double sumE = 0, sumD = 0, sumL = 0;
    for (int i = 0; i < PROBE_N; i++) {
        float v = p[i];
        if (hadPrev) sumD += fabsf(v - gPrevE[i]);
        sumE += v;
        sumL += p[PROBE_N + i];
        gPrevE[i] = v;
    }
    gHavePrev = YES;
    float E = (float)(sumE / PROBE_N);
    float L = (float)(sumL / PROBE_N);
    float T = hadPrev ? (float)(sumD / PROBE_N) / (E + 0.004f) : 0.0f;

    gAvgE += (E - gAvgE) * 0.08f;
    gAvgT += (T - gAvgT) * 0.08f;

    double now = CACurrentMediaTime();
    float base = gBaseL;
    if (gProbeStart == 0) {
        gProbeStart = now;
        base = L;
    }
    if (fabsf(L - base) > 0.08f) gBlockUntil = now + 3.0;   // cảnh đổi sáng đột ngột
    gBaseL = base + (L - base) * 0.05f;

    BOOL warm = (now - gProbeStart) > 6.0;
    BOOL ok = (now <= gBlockUntil) ? NO : warm;

    if (!gAutoRaining && gAvgT < 0.075f && fabsf(L - gBaseL) < 0.025f) {
        gBaseE += (gAvgE - gBaseE) * 0.008f;
        gBaseE = fmaxf(gBaseE, 0.0035f);
        if (gBaseE > 0.012f) gBaseE = 0.012f;
    }

    float enterE = fmaxf(gThrE * 0.88f, gBaseE + 0.0018f);
    float holdE  = fmaxf(gBaseE + 0.0012f, 0.007f);
    BOOL enter = gAvgE > enterE && !(gAvgT <= fmaxf(gThrT * 0.24f, 0.04f)) && ok;
    BOOL hold  = gAvgE > holdE && gAvgT > 0.045f;

    if (gAutoRaining ? hold : enter) {
        if (gOnSince == 0) gOnSince = now;
        gLastSeen = now;
        if (!gAutoRaining && now - gOnSince > 1.4) gAutoRaining = YES;
    } else {
        gOnSince = 0;
        if (gAutoRaining && now - gLastSeen > 1.2) gAutoRaining = NO;
    }

    if (now - gLastProbeLog > 2.0) {
        gLastProbeLog = now;
        SSRLog(@"auto mưa: E=%.4f T=%.2f L=%.3f base=%.4f enterE=%.4f holdE=%.4f chờ=%d chặn=%d => %@",
               gAvgE, gAvgT, L, gBaseE, enterE, holdE,
               (int)(now - gProbeStart <= 6.0), (int)(now <= gBlockUntil),
               gAutoRaining ? @"ĐANG MƯA" : @"không mưa");
    }
}

// ---------------------------------------------------------------------------
// Mã hoá các pass SSR vào command buffer của game, ngay trước khi commit
// ---------------------------------------------------------------------------
static void ssrEncode(id<MTLCommandBuffer> cb, id<CAMetalDrawable> drawable,
                      NSArray *cands, NSArray *revs) {
    // trạng thái mưa (vẫn ảnh hưởng độ nét phản chiếu dù đã tắt giọt nước)
    double now = CACurrentMediaTime();
    float dt = gLastTime > 0 ? (float)fmin(now - gLastTime, 0.2) : 0.016f;
    gLastTime = now;

    int mode = gRainMode;
    float rain, drain;
    if (mode == 1 || (mode != 2 && gPSOProbe && gAutoRaining)) {
        gDrainHold = 4.5f;
        drain = gRainAmt > 0.001f ? gDrain : 0.0f;
        rain = gRainAmt + dt;
        if (rain > 1.0f) rain = 1.0f;
        gRainAmt = rain;
        gDrain = fmaxf(drain - dt, 0.0f);
        drain = gDrain;
    } else {
        rain = gRainAmt;
        if (rain > 0.001f) {
            if (gDrainHold > 0.0f) {
                gDrainHold = fmaxf(gDrainHold - dt, 0.0f);
                gDrain = 0.0f;
                drain = 0.0f;
            } else {
                drain = gDrain + dt / gDrainTime;
                if (drain > 1.0f) drain = 1.0f;
                gDrain = drain;
                if (!(drain < 1.0f)) { gRainAmt = 0.0f; rain = 0.0f; }
            }
        } else {
            gDrainHold = 4.5f;
            drain = gDrain;
        }
    }

    float target = (drain < 0.6f && rain > 0.001f) ? fminf(SSR_RAIN_SHARP, gSharpMax) : gSharpMax;
    float step = dt / (target > gSharp ? 2.0f : 0.8f);
    if (step > 1.0f) step = 1.0f;
    gSharp += (target - gSharp) * step;
    if (mode != 0) gHavePrev = NO;

    if ((gFrame - 1) % 60 == 0) {
        NSProcessInfo *pi = [NSProcessInfo processInfo];
        NSProcessInfoThermalState ts = pi.thermalState;
        gThermalSkip = (ts == NSProcessInfoThermalStateCritical);
        gSteps = (ts == NSProcessInfoThermalStateSerious || pi.isLowPowerModeEnabled) ? 32 : 64;
    }
    if (gThermalSkip || cands.count == 0) return;

    id<MTLTexture> color = drawable.texture;
    if (!color) return;
    if (color.isFramebufferOnly) {
        static dispatch_once_t once;
        dispatch_once(&once, ^{ SSRLog(@"drawable.texture vẫn framebufferOnly, không thể ghi SSR"); });
        return;
    }
    if (!(color.usage & MTLTextureUsageShaderWrite)) {
        static dispatch_once_t once;
        dispatch_once(&once, ^{
            SSRLog(@"drawable.texture thiếu ShaderWrite (usage=%lu)", (unsigned long)color.usage);
        });
        return;
    }
    MTLPixelFormat fmt = color.pixelFormat;
    if (!(fmt == MTLPixelFormatRGBA8Unorm || fmt == MTLPixelFormatRGBA8Unorm_sRGB ||
          fmt == MTLPixelFormatBGRA8Unorm || fmt == MTLPixelFormatBGRA8Unorm_sRGB ||
          fmt == MTLPixelFormatRGB10A2Unorm || fmt == MTLPixelFormatRGBA16Float)) {
        static dispatch_once_t once;
        dispatch_once(&once, ^{ SSRLog(@"pixelFormat %lu của drawable không được hỗ trợ", (unsigned long)fmt); });
        return;
    }

    // chọn depth: ưu tiên 32-bit, rồi tới diện tích lớn nhất
    id<MTLTexture> depth = nil;
    BOOL reversed = YES;
    int bestScore = 0;
    NSUInteger bestArea = 0;
    for (NSUInteger i = 0; i < cands.count; i++) {
        id<MTLTexture> t = cands[i];
        if (!depthSizeMatches(t.width, t.height, color.width, color.height)) continue;
        int score = (t.pixelFormat == MTLPixelFormatDepth32Float ||
                     t.pixelFormat == MTLPixelFormatDepth32Float_Stencil8) ? 2 : 1;
        NSUInteger area = t.width * t.height;
        if (score > bestScore || (score == bestScore && area > bestArea)) {
            depth = t;
            reversed = [revs[i] boolValue];
            bestScore = score;
            bestArea = area;
        }
    }
    if (!depth) return;

    static int debugCount;
    if (debugCount <= 5 && (gFrame - 1) % 120 == 0) {
        debugCount++;
        NSMutableString *s = [NSMutableString string];
        for (NSUInteger i = 0; i < cands.count; i++) {
            id<MTLTexture> t = cands[i];
            [s appendFormat:@" [%lux%lu fmt=%lu rev=%d]", (unsigned long)t.width, (unsigned long)t.height,
                            (unsigned long)t.pixelFormat, [revs[i] boolValue]];
        }
        SSRLog(@"DEBUG depth: %lu ứng viên:%@ => chọn fmt=%lu (%@) %lux%lu reversed=%d",
               (unsigned long)cands.count, s, (unsigned long)depth.pixelFormat,
               depth.pixelFormat == MTLPixelFormatDepth16Unorm ? @"16-bit" : @"32-bit",
               (unsigned long)depth.width, (unsigned long)depth.height, reversed);
    }

    if (!sameSizeAndFormat(gScratch, color)) {
        gScratch = makeScratch(fmt, color.width, color.height,
                               MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget, YES);
        if (!gScratch) {
            SSRLog(@"LỖI: không tạo được scratch texture");
            return;
        }
    }

    BOOL useDrops = NO;
    id<MTLTexture> scratch2 = nil;
    if (SSR_ENABLE_DROPS && gPSODrops && gDropsUser && gRainAmt > 0.01f) {
        useDrops = YES;
        if (!sameSizeAndFormat(gScratch2, color)) {
            gScratch2 = makeScratch(fmt, color.width, color.height,
                                    MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, NO);
            if (!gScratch2) {
                SSRLog(@"LỖI: không tạo được scratch2 texture, tắt giọt mưa");
                useDrops = NO;
            }
        }
        scratch2 = gScratch2;
    }

    id<MTLTexture> depthIn = depth;
    MTLTextureUsage depthUsage = depth.usage;
    if (!(depthUsage & MTLTextureUsageShaderRead)) {
        if (!sameSizeAndFormat(gDepthCopy, depth)) {
            gDepthCopy = makeScratch(depth.pixelFormat, depth.width, depth.height,
                                     MTLTextureUsageShaderRead, NO);
            if (!gDepthCopy) {
                SSRLog(@"LỖI: không tạo được depth copy texture");
                return;
            }
            static dispatch_once_t once;
            dispatch_once(&once, ^{ SSRLog(@"depth không có ShaderRead, dùng blit copy sang texture riêng"); });
        }
        depthIn = gDepthCopy;
    }

    SSRParams P;
    P.nearZ = 0.1f;
    P.farZ = 1000.0f;
    P.tanHalfFovY = tanf(0.47996554f);          // FOV dọc 55°
    P.aspect = (float)color.width / (float)color.height;
    P.reversedZ = reversed;
    P.maxSteps = gSteps;
    P.maxDistance = 72.0f;
    P.fadeDistance = 42.0f;
    P.thickness = 0.095f;
    P.intensity = 2.5f;   // gốc 2.05f
    P.f0 = 0.06f;
    P.carMinN = -0.35f;
    P.frameIndex = gFrame;
    P.roadMaxRefl = 0.50f;   // gốc 0.34f
    P.time = (float)fmod(CACurrentMediaTime(), 7200.0);
    P.rain = gRainAmt;
    P.roadRough = 0.75f;
    P.puddleAmount = 0.65f;   // gốc 0.42f
    P.wetDark = 0.28f;   // gốc 0.16f
    P.wetContrast = 0.12f;   // gốc 0.06f
    P.carMaxN = 0.82f;
    P.dropStrength = 1.0f;
    P.puddleMaxRefl = 0.9f;
    P.blurBase = 1.75f;
    P.blurDist = 0.13f;
    P.streak = 1.8f;
    NSUInteger mips = gScratch.mipmapLevelCount;
    P.maxLod = (float)(mips - 1 < 7 ? mips - 1 : 7);
    P.dropDensity = gDropDensity;
    P.flashAmt = 0.0f;
    P.destreak = gDestreak;
    P.destreakR = 0.0055f;
    P.sparkle = 0.8f;
    P.dropEdge = gDropEdge;
    P.drain = gDrain;
    P.sharp = gSharp;

    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (!blit) return;
    [blit copyFromTexture:color sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(color.width, color.height, 1)
                toTexture:gScratch destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit generateMipmapsForTexture:gScratch];
    if (!(depthUsage & MTLTextureUsageShaderRead))
        [blit copyFromTexture:depth toTexture:gDepthCopy];
    [blit endEncoding];

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return;
    MTLSize groups = MTLSizeMake((color.width + 7) >> 3, (color.height + 7) >> 3, 1);
    MTLSize tg = MTLSizeMake(8, 8, 1);

    if (gPSOProbe && gRainMode == 0) {
        uint32_t idx = gFrame % 3;
        [enc setComputePipelineState:gPSOProbe];
        [enc setTexture:gScratch atIndex:0];
        [enc setBuffer:gProbeBuf[idx] offset:0 atIndex:1];
        [enc setBytes:&P length:sizeof(P) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(12, 7, 1) threadsPerThreadgroup:tg];
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) { processProbe(idx); }];
    }

    [enc setComputePipelineState:gPSO];
    [enc setTexture:gScratch atIndex:0];
    [enc setTexture:depthIn atIndex:1];
    [enc setTexture:(useDrops ? scratch2 : color) atIndex:2];
    [enc setBytes:&P length:sizeof(P) atIndex:0];
    [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];

    if (useDrops) {
        [enc setComputePipelineState:gPSODrops];
        [enc setTexture:scratch2 atIndex:0];
        [enc setTexture:color atIndex:1];
        [enc setBytes:&P length:sizeof(P) atIndex:0];
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
    }
    [enc endEncoding];

    static int dropOffCount;
    if (SSR_ENABLE_DROPS && dropOffCount <= 2 && !useDrops && (gFrame - 1) % 300 == 0) {
        dropOffCount++;
        SSRLog(@"giọt mưa đang TẮT: rain=%.2f (cần >0.01) drops=%d psoDrops=%d",
               gRainAmt, gDropsUser, gPSODrops != nil);
    }

    static dispatch_once_t activeOnce;
    dispatch_once(&activeOnce, ^{
        SSRLog(@"SSR hoạt động: color=%lux%lu fmt=%lu depth=%lux%lu reversed=%d steps=%u drops=%d",
               (unsigned long)color.width, (unsigned long)color.height, (unsigned long)fmt,
               (unsigned long)depth.width, (unsigned long)depth.height, reversed, gSteps, useDrops);
    });
}

// ---------------------------------------------------------------------------
// Hook
// ---------------------------------------------------------------------------
static void my_setFBO(id self, SEL _cmd, BOOL flag) {
    ((void (*)(id, SEL, BOOL))orig_setFBO)(self, _cmd, NO);
}

static id my_nextDrawable(CAMetalLayer *self, SEL _cmd) {
    if (self.framebufferOnly) {
        self.framebufferOnly = NO;
        static dispatch_once_t once;
        dispatch_once(&once, ^{ SSRLog(@"fallback: ép framebufferOnly=NO trong nextDrawable"); });
    }
    CGSize s = self.drawableSize;
    gDrawW = (uint32_t)s.width;
    gDrawH = (uint32_t)s.height;
    return ((id (*)(id, SEL))orig_nextDrawable)(self, _cmd);
}

// bắt depth texture của game khi tạo render encoder
static void recordDepth(MTLRenderPassDescriptor *desc) {
    MTLRenderPassDepthAttachmentDescriptor *da = desc.depthAttachment;
    id<MTLTexture> tex = da.texture;
    uint32_t dw = gDrawW, dh = gDrawH;
    if (!tex || !gPSO || !dw || !dh) return;
    MTLPixelFormat f = tex.pixelFormat;
    if (f != MTLPixelFormatDepth16Unorm && f != MTLPixelFormatDepth32Float &&
        f != MTLPixelFormatDepth32Float_Stencil8) return;
    if (!depthSizeMatches(tex.width, tex.height, dw, dh)) return;
    if (tex.textureType != MTLTextureType2D) {
        static dispatch_once_t once;
        dispatch_once(&once, ^{ SSRLog(@"depth là texture multisample, bỏ qua (cần resolve depth)"); });
        return;
    }
    if (tex.storageMode == MTLStorageModeMemoryless) {
        static dispatch_once_t once;
        dispatch_once(&once, ^{ SSRLog(@"depth là memoryless, không thể đọc lại để làm SSR"); });
        return;
    }
    if (da.storeAction == MTLStoreActionDontCare) {
        da.storeAction = MTLStoreActionStore;
        static dispatch_once_t once;
        dispatch_once(&once, ^{
            SSRLog(@"đã ép depth storeAction = Store (%lux%lu)", (unsigned long)tex.width, (unsigned long)tex.height);
        });
    }
    BOOL reversed = da.loadAction == MTLLoadActionClear ? (da.clearDepth < 0.5) : YES;

    os_unfair_lock_lock(&gLock);
    if (!gCand) {
        gCand = [NSMutableArray new];
        gCandRev = [NSMutableArray new];
    }
    if ([gCand indexOfObjectIdenticalTo:tex] == NSNotFound) {
        if (gCand.count >= 16) {
            [gCand removeObjectAtIndex:0];
            [gCandRev removeObjectAtIndex:0];
        }
        [gCand addObject:tex];
        [gCandRev addObject:@(reversed)];
    }
    os_unfair_lock_unlock(&gLock);
}

static id my_rce(id self, SEL _cmd, MTLRenderPassDescriptor *desc) {
    recordDepth(desc);
    return ((id (*)(id, SEL, id))orig_rce)(self, _cmd, desc);
}

static void my_commit(id<MTLCommandBuffer> self, SEL _cmd) {
    id<CAMetalDrawable> drawable = objc_getAssociatedObject(self, &kDrawKey);
    if (drawable) {
        objc_setAssociatedObject(self, &kDrawKey, nil, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        if (gPSO) {
            os_unfair_lock_lock(&gLock);
            NSArray *cands = [gCand copy];
            NSArray *revs = [gCandRev copy];
            [gCand removeAllObjects];
            [gCandRev removeAllObjects];
            os_unfair_lock_unlock(&gLock);

            if (gFrame++ % 120 == 0) ssrReloadConfig();
            ssrEncode(self, drawable, cands, revs);
        }
    }
    ((void (*)(id, SEL))orig_commit)(self, _cmd);
}

static void my_present(id self, SEL _cmd, id drawable) {
    objc_setAssociatedObject(self, &kDrawKey, drawable, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    ((void (*)(id, SEL, id))orig_present)(self, _cmd, drawable);
}

static void my_presentAt(id self, SEL _cmd, id drawable, CFTimeInterval t) {
    objc_setAssociatedObject(self, &kDrawKey, drawable, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    ((void (*)(id, SEL, id, CFTimeInterval))orig_presentAt)(self, _cmd, drawable, t);
}

static void my_presentAfter(id self, SEL _cmd, id drawable, CFTimeInterval d) {
    objc_setAssociatedObject(self, &kDrawKey, drawable, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    ((void (*)(id, SEL, id, CFTimeInterval))orig_presentAfter)(self, _cmd, drawable, d);
}

// ---------------------------------------------------------------------------
// Khởi tạo
// ---------------------------------------------------------------------------
static void installMetalHooks(void) {
    if (gMetalHooked) return;
    gDev = MTLCreateSystemDefaultDevice();
    if (!gDev) {
        SSRLog(@"LỖI: MTLCreateSystemDefaultDevice trả về nil");
        return;
    }
    SSRLog(@"GPU: %@", gDev.name);

    MTLCompileOptions *opts = [MTLCompileOptions new];
    if (@available(iOS 14.0, *)) opts.languageVersion = MTLLanguageVersion2_3;
    NSError *err = nil;
    id<MTLLibrary> lib = [gDev newLibraryWithSource:kShaderSource options:opts error:&err];
    if (!lib) {
        SSRLog(@"LỖI biên dịch MTLLibrary: %@ (code %ld)\n%@",
               err.localizedDescription, (long)err.code, err.userInfo);
        return;
    }
    if (err) SSRLog(@"Cảnh báo khi biên dịch shader: %@", err.localizedDescription);

    gPSO = makePSO(lib, @"ssr");
    if (!gPSO) return;
    if (SSR_ENABLE_DROPS) {
        gPSODrops = makePSO(lib, @"ssr_drops");
        if (!gPSODrops) SSRLog(@"Hiệu ứng giọt mưa bị tắt do lỗi pipeline, SSR vẫn chạy bình thường");
    }
    gPSOProbe = makePSO(lib, @"ssr_probe");
    if (gPSOProbe) {
        for (int i = 0; i < 3; i++)
            gProbeBuf[i] = [gDev newBufferWithLength:PROBE_N * 2 * sizeof(float)
                                             options:MTLResourceStorageModeShared];
        if (!gProbeBuf[0] || !gProbeBuf[1] || !gProbeBuf[2]) gPSOProbe = nil;
    }
    if (!gPSOProbe)
        SSRLog(@"dò mưa tự động không khả dụng: chế độ TỰ ĐỘNG sẽ giữ KÍNH KHÔ để tránh nhận nhầm");

    // tạo command buffer thử để lấy class thật của driver rồi hook
    id<MTLCommandQueue> queue = [gDev newCommandQueue];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    if (!cb) {
        SSRLog(@"LỖI: không tạo được command buffer thử");
        return;
    }
    Class c = object_getClass(cb);
    SSRLog(@"lớp command buffer: %s", class_getName(c));
    BOOL okRce     = hookMethod(c, @selector(renderCommandEncoderWithDescriptor:), (IMP)my_rce, &orig_rce);
    BOOL okCommit  = hookMethod(c, @selector(commit), (IMP)my_commit, &orig_commit);
    BOOL okPresent = hookMethod(c, @selector(presentDrawable:), (IMP)my_present, &orig_present);
    BOOL okAt      = hookMethod(c, @selector(presentDrawable:atTime:), (IMP)my_presentAt, &orig_presentAt);
    BOOL okAfter   = hookMethod(c, @selector(presentDrawable:afterMinimumDuration:),
                                (IMP)my_presentAfter, &orig_presentAfter);
    BOOL core = okRce && okCommit;
    SSRLog(@"hook: rce+commit=%d present=%d presentAt=%d presentAfter=%d", core, okPresent, okAt, okAfter);
    [cb commit];
    gMetalHooked = core && (okPresent || okAt || okAfter);
}

static void fixLayerTree(CALayer *layer) {
    if ([layer isKindOfClass:[CAMetalLayer class]]) {
        CAMetalLayer *m = (CAMetalLayer *)layer;
        if (m.framebufferOnly) {
            m.framebufferOnly = NO;
            SSRLog(@"đã sửa framebufferOnly cho CAMetalLayer có sẵn %p", layer);
        }
    }
    for (CALayer *sub in layer.sublayers) fixLayerTree(sub);
}

static void fixExistingLayers(void) {
    UIApplication *app = [UIApplication sharedApplication];
    if (!app) return;
    if (@available(iOS 13.0, *)) {
        for (UIScene *scene in app.connectedScenes) {
            if (![scene isKindOfClass:[UIWindowScene class]]) continue;
            for (UIWindow *w in ((UIWindowScene *)scene).windows) fixLayerTree(w.layer);
        }
    }
}

static void lateInit(void) {
    if ([NSThread isMainThread]) fixExistingLayers();
    else dispatch_async(dispatch_get_main_queue(), ^{ fixExistingLayers(); });
    installMetalHooks();
}

__attribute__((constructor))
static void ssr_init(void) {
    SSRLog(@"SSR.dylib đã load (pid %d)", getpid());
    Class layer = [CAMetalLayer class];
    BOOL okFBO  = hookMethod(layer, @selector(setFramebufferOnly:), (IMP)my_setFBO, &orig_setFBO);
    BOOL okNext = hookMethod(layer, @selector(nextDrawable), (IMP)my_nextDrawable, &orig_nextDrawable);
    SSRLog(@"CAMetalLayer hooks: setFramebufferOnly=%d nextDrawable=%d", okFBO, okNext);

    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{ lateInit(); });
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{ lateInit(); });
}
