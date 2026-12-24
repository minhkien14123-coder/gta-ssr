// ENB.m v3 (thêm CAS, HDR, AgX, halation, bleach, technicolor, trời, nắng toả; menu mới): hậu kỳ kiểu ENB PC (SSAO, tia nắng, lóa ống kính, tự chỉnh sáng, tone điện ảnh, xoá phông xa, bloom, làm nét...) cho game Metal/iOS (ARM64).
// Chạy riêng hoặc chung với SSR.m và RainFX.m. Thứ tự vẽ: SSR -> ENB -> RainFX.
// Build: -fobjc-arc, framework Foundation UIKit Metal QuartzCore
// Chỉnh lúc đang chơi: nút ENB trên màn hình (kéo để dời chỗ), hoặc Documents/enb.ini (mỗi dòng key=value). Log: Documents/enb.log

#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#include <stddef.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <objc/runtime.h>
#import <os/lock.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>

#define SSR_ASSUME_REVERSED_Z 1
#define SSR_MIN_SCENE_DRAWS   40
#define SSR_MAX_CAND          16
#define SSR_KEEP_FRAMES       6
#define PROBE_W 96
#define PROBE_H 54

// Phải khớp 100% với struct Params trong shader.
typedef struct {
    float time, enable, sharpen, bloom, levels, saturation, exposure, vignette, grain;
    float mapL, mapR, mapT;     // khung mini map (uv), kéo xuống tới đáy màn hình
    float filmic, temperature, vibrance, aberration, ao, aoRadius, dof, dofStart, rays, flare, adapt;
    float fxaa, clarity, streak, fog, fogStart, contrast, gammaC, shadows, highlights, tealOrange, letterbox;
    float autofocus, gi, deband, dehaze, lensDirt, nightBright, nightBloom, night, red, green, blue;
    float cas, hdr, halation, bleach, technicolor, skyBoost, sunGlow, agx;
    float nearZ, farZ, tanHalfFovY, vpW, vpH, sunX, sunY, sunK, autoExp;
    uint32_t reversedZ, hasDepth;
} ENBParams;

static ENBParams gCfg = {
    .enable = 1,
    // bộ màu dịu, hơi ấm: nét vừa, vùng tối không bị đặc
    .sharpen = 1.1f, .clarity = 0.1f, .fxaa = 0.3f, .grain = 0.0f, .aberration = 0.0f,
    .exposure = 1.02f, .adapt = 0.3f, .ao = 0.4f, .aoRadius = 0.7f, .bloom = 0.06f, .rays = 0.6f, .flare = 0.12f, .streak = 0.1f,
    .filmic = 0.15f, .contrast = 1.0f, .gammaC = 1.03f, .shadows = 0.12f, .highlights = -0.1f, .saturation = 1.02f,
    .vibrance = 0.08f, .temperature = 0.08f, .tealOrange = 0.1f, .levels = 0.5f, .vignette = 0.2f,
    .red = 0.0f, .green = 0.0f, .blue = 0.0f,
    .dof = 0.0f, .dofStart = 60.0f, .fog = 0.0f, .fogStart = 80.0f, .letterbox = 0.0f,
    .mapL = 0.087f, .mapR = 0.207f, .mapT = 0.81f,
    .nearZ = 0.1f, .farZ = 1000.0f, .autoExp = 1,
};
static float gFov = 55.0f;

#define ENB_MSL(...) @#__VA_ARGS__

static NSString *shaderSource(void) {
    return [@"#include <metal_stdlib>\nusing namespace metal;\n" stringByAppendingString:ENB_MSL(
    struct Params {
        float time; float enable; float sharpen; float bloom; float levels; float saturation; float exposure; float vignette; float grain;
        float mapL; float mapR; float mapT;
        float filmic; float temperature; float vibrance; float aberration; float ao; float aoRadius; float dof; float dofStart; float rays; float flare; float adapt;
        float fxaa; float clarity; float streak; float fog; float fogStart; float contrast; float gammaC; float shadows; float highlights; float tealOrange; float letterbox;
        float autofocus; float gi; float deband; float dehaze; float lensDirt; float nightBright; float nightBloom; float night; float red; float green; float blue;
        float cas; float hdr; float halation; float bleach; float technicolor; float skyBoost; float sunGlow; float agx;
        float nearZ; float farZ; float tanHalfFovY; float vpW; float vpH; float sunX; float sunY; float sunK; float autoExp;
        uint reversedZ; uint hasDepth;
    };
    constexpr sampler smp(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);

    float luma(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }
    float rawDepth(depth2d<float, access::read> d, float2 uv, constant Params &p) {
        float2 vp = float2(p.vpW, p.vpH);
        return d.read(uint2(clamp(uv * vp, float2(0.0f), vp - 1.0f)));
    }
    bool isSky(float z, constant Params &p) {
        return (p.reversedZ != 0u) ? (z <= 1e-6f) : (z >= 0.999999f);
    }
    float linDepth(float z, constant Params &p) {
        float zz = (p.reversedZ != 0u) ? (1.0f - z) : z;
        return (p.nearZ * p.farZ) / max(p.farZ - zz * (p.farZ - p.nearZ), 1e-5f);
    }
    float3 posAt(depth2d<float, access::read> d, float2 uv, float aspect, constant Params &p) {
        float L = linDepth(rawDepth(d, uv, p), p);
        float2 n = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
        return float3(n.x * p.tanHalfFovY * aspect * L, n.y * p.tanHalfFovY * L, -L);
    }

    // SSAO: điểm xung quanh nhô lên trên mặt đang xét thì che bớt ánh sáng
    float4 occlusion(depth2d<float, access::read> dep, texture2d<float, access::sample> src, float2 uv, float2 gp, float aspect, constant Params &p) {
        float z = rawDepth(dep, uv, p);
        if (isSky(z, p)) return float4(0.0f);
        float3 P = posAt(dep, uv, aspect, p);
        float L = -P.z;
        if (L > 60.0f) return float4(0.0f);
        float2 e = 1.5f / float2(p.vpW, p.vpH);
        float3 r = posAt(dep, uv + float2(e.x, 0.0f), aspect, p) - P;
        float3 l = P - posAt(dep, uv - float2(e.x, 0.0f), aspect, p);
        float3 d = posAt(dep, uv + float2(0.0f, e.y), aspect, p) - P;
        float3 u = P - posAt(dep, uv - float2(0.0f, e.y), aspect, p);
        float3 dx = (abs(r.z) < abs(l.z)) ? r : l;
        float3 dy = (abs(d.z) < abs(u.z)) ? d : u;
        float3 N = cross(dy, dx);
        float nl = length(N);
        if (nl < 1e-10f) return float4(0.0f);
        N /= nl;
        if (dot(N, P) > 0.0f) N = -N;
        float rad = min(p.aoRadius / (L * p.tanHalfFovY * 2.0f), 0.08f);
        float spin = fract(52.9829189f * fract(dot(gp, float2(0.06711056f, 0.00583715f)))) * 6.2831853f;
        float sum = 0.0f;
        float3 bounce = float3(0.0f);
        for (int i = 0; i < 8; ++i) {
            float t = (float(i) + 0.5f) / 8.0f;
            float ang = spin + float(i) * 2.39996f;
            float3 v = posAt(dep, uv + float2(cos(ang) / aspect, sin(ang)) * (rad * t), aspect, p) - P;
            float len = length(v);
            float2 at = uv + float2(cos(ang) / aspect, sin(ang)) * (rad * t);
            float w = max(dot(N, v) / (len + 1e-4f) - 0.12f, 0.0f) * (1.0f - smoothstep(p.aoRadius, p.aoRadius * 2.0f, len));
            sum += w;
            if (p.gi > 0.0f) bounce += src.sample(smp, at, level(3.0f)).rgb * w;
        }
        float fade = 1.0f - smoothstep(30.0f, 60.0f, L);
        return float4(bounce * (0.28f * fade), saturate(sum * 0.28f) * fade);
    }

// vùng mini map: 1 ở trong, nhạt dần ra ngoài để không thấy mép
float mapFade(float2 uv, constant Params &p) {
    float f = 0.025f;
    return smoothstep(p.mapL - f, p.mapL, uv.x) * (1.0f - smoothstep(p.mapR, p.mapR + f, uv.x)) * smoothstep(p.mapT - f * 1.6f, p.mapT, uv.y);
}

    kernel void enb(texture2d<float, access::sample> src [[texture(0)]],
                    texture2d<float, access::write> dst  [[texture(1)]],
                    depth2d<float, access::read>    dep  [[texture(2)]],
                    constant Params &p                   [[buffer(0)]],
                    uint2 gid                            [[thread_position_in_grid]])
    {
        if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
        float2 size = float2(src.get_width(), src.get_height());
        float aspect = size.x / size.y;
        float2 px = 1.0f / size;
        float2 uv = (float2(gid) + 0.5f) * px;
        float4 base = src.read(gid);
        float3 c = float3(base.r, base.g, base.b);
        float2 q = (uv - float2(0.5f)) * 2.0f;
        float bias = log2(size.y / 1290.0f);                 // bù mip theo độ phân giải
        float2 sp = px * max(1.0f, size.y / 1290.0f);        // bước làm nét

        // quang sai màu: chỉ lệch ở gần mép
        float2 off = q * dot(q, q) * p.aberration;
        float3 shifted = float3(src.sample(smp, uv - off, level(0.0f)).r, c.y, src.sample(smp, uv + off, level(0.0f)).b);

        float3 avg = (src.sample(smp, uv + float2(sp.x, 0.0f), level(0.0f)).rgb + src.sample(smp, uv - float2(sp.x, 0.0f), level(0.0f)).rgb
                    + src.sample(smp, uv + float2(0.0f, sp.y), level(0.0f)).rgb + src.sample(smp, uv - float2(0.0f, sp.y), level(0.0f)).rgb) * 0.25f;
        c = shifted + clamp((c - avg) * p.sharpen * mix(1.0f, 0.89f, p.night) * 0.35f, float3(-0.08f), float3(0.08f));

        // CAS (AMD): làm nét theo độ tương phản, ít viền trắng
        if (p.cas > 0.0f) {
            float3 m0 = float3(base.r, base.g, base.b);
            float3 t0 = src.sample(smp, uv - float2(0.0f, px.y), level(0.0f)).rgb;
            float3 t1 = src.sample(smp, uv + float2(0.0f, px.y), level(0.0f)).rgb;
            float3 t2 = src.sample(smp, uv - float2(px.x, 0.0f), level(0.0f)).rgb;
            float3 t3 = src.sample(smp, uv + float2(px.x, 0.0f), level(0.0f)).rgb;
            float3 lo = min(m0, min(min(t0, t1), min(t2, t3)));
            float3 hi = max(m0, max(max(t0, t1), max(t2, t3)));
            float3 wg = -sqrt(saturate(min(lo, 1.0f - hi) / max(hi, float3(1e-4f)))) * 0.18f;
            float3 rs = saturate((m0 + (t0 + t1 + t2 + t3) * wg) / (1.0f + 4.0f * wg));
            c += (rs - m0) * p.cas;
        }
        // khử răng cưa (FXAA gọn): chỉ làm mềm chỗ có mép gắt
        if (p.fxaa > 0.0f) {
            float3 nw = src.sample(smp, uv + float2(-px.x, -px.y) * 0.5f, level(0.0f)).rgb;
            float3 ne = src.sample(smp, uv + float2(px.x, -px.y) * 0.5f, level(0.0f)).rgb;
            float3 sw = src.sample(smp, uv + float2(-px.x, px.y) * 0.5f, level(0.0f)).rgb;
            float3 se = src.sample(smp, uv + float2(px.x, px.y) * 0.5f, level(0.0f)).rgb;
            float lnw = luma(nw); float lne = luma(ne); float lsw = luma(sw); float lse = luma(se);
            float range = max(max(lnw, lne), max(lsw, lse)) - min(min(lnw, lne), min(lsw, lse));
            if (range > 0.08f) {
                float2 dir = float2((lsw + lse) - (lnw + lne), (lnw + lsw) - (lne + lse));
                dir = clamp(dir / (max(abs(dir.x), abs(dir.y)) + 1e-3f), float2(-1.0f), float2(1.0f)) * px;
                float3 aa = (src.sample(smp, uv + dir * 0.5f, level(0.0f)).rgb + src.sample(smp, uv - dir * 0.5f, level(0.0f)).rgb) * 0.5f;
                c = mix(c, aa, p.fxaa);
            }
        }
        // khử dải màu ở vùng phẳng (bầu trời, sương)
        if (p.deband > 0.0f) {
            float a0 = fract(sin(dot(float2(gid), float2(12.9898f, 78.233f))) * 43758.5453f) * 6.2831853f;
            float2 o = float2(cos(a0), sin(a0)) * px * 14.0f;
            float2 o2 = float2(-o.y, o.x) * float2(aspect, 1.0f / aspect);
            float3 m = (src.sample(smp, uv + o, level(0.0f)).rgb + src.sample(smp, uv - o, level(0.0f)).rgb
                      + src.sample(smp, uv + o2, level(0.0f)).rgb + src.sample(smp, uv - o2, level(0.0f)).rgb) * 0.25f;
            float diff = abs(luma(m) - luma(float3(base.r, base.g, base.b)));
            c = mix(c, m, p.deband * (1.0f - smoothstep(0.008f, 0.025f, diff)));
        }
        // độ trong (tương phản cục bộ)
        if (p.clarity > 0.0f) {
            float around = luma(src.sample(smp, uv, level(max(4.0f + bias, 1.0f))).rgb);
            c += float3(clamp((luma(float3(base.r, base.g, base.b)) - around) * p.clarity * 0.5f, -0.08f, 0.08f));
        }

        float3 beforeDepth = c;
        if (p.hasDepth != 0u) {
            float z = rawDepth(dep, uv, p);
            // xoá phông xa
            if (p.dof > 0.0f && !isSky(z, p)) {
                float b = smoothstep(p.dofStart, p.dofStart * 3.0f, linDepth(z, p)) * p.dof;
                if (b > 0.0f) c = mix(c, src.sample(smp, uv, level(max(2.0f * b + bias, 0.0f))).rgb, saturate(b * 2.0f));
            }
            if (p.fog > 0.0f && !isSky(z, p)) {
                float far = max(linDepth(z, p) - p.fogStart, 0.0f);
                float3 skyColor = src.sample(smp, float2(uv.x, 0.08f), level(max(6.0f + bias, 1.0f))).rgb;
                c = mix(c, skyColor, p.fog * (1.0f - exp(-far / 180.0f)));
            }
            if (p.ao > 0.0f || p.gi > 0.0f) {
                float4 o = occlusion(dep, src, uv, float2(gid), p.vpW / p.vpH, p);
                c *= 1.0f - p.ao * o.w * (1.0f - 0.6f * smoothstep(0.55f, 0.95f, luma(c)));   // chỗ đang sáng gắt ít bị tối
                c += o.xyz * (c + 0.08f) * p.gi;                                              // màu hắt từ vật bên cạnh
            }
            // tự lấy nét: nét ở chỗ nhân vật / xe (giữa, hơi thấp), trước và sau đó mờ dần
            if (p.autofocus > 0.0f && !isSky(z, p)) {
                float focus = linDepth(rawDepth(dep, float2(0.5f, 0.6f), p), p);
                float b = smoothstep(0.35f, 2.5f, abs(linDepth(z, p) - focus) / (focus + 3.0f)) * p.autofocus;
                if (b > 0.0f) c = mix(c, src.sample(smp, uv, level(max(2.2f * b + bias, 0.0f))).rgb, saturate(b * 1.5f));
            }
        }

        c = mix(c, beforeDepth, mapFade(uv, p));

        // bloom nhiều tầng như ENB: lấy từ các mip nhỏ dần
        float3 glow = float3(0.0f);
        for (int i = 3; i <= 6; ++i) {
            float3 s = src.sample(smp, uv, level(max(float(i) + bias, 1.0f))).rgb;
            glow += s * saturate((luma(s) - 0.55f) * 2.2f);
        }
        c += glow * (p.bloom * 2.0f * (1.0f + p.night * p.nightBloom * 3.0f)) * (1.0f - saturate(c));
        if (p.lensDirt > 0.0f) {
            float2 g = float2(uv.x * aspect, uv.y) * 9.0f;
            float2 cell = floor(g);
            float h = fract(sin(dot(cell, float2(127.1f, 311.7f))) * 43758.5453f);
            float2 at = float2(0.25f + 0.5f * h, 0.25f + 0.5f * fract(h * 7.31f));
            float spot = (1.0f - smoothstep(0.08f, 0.12f + 0.2f * fract(h * 3.7f), length(fract(g) - at))) * step(0.45f, h);
            c += glow * (spot * p.lensDirt * 0.6f) * (1.0f - saturate(c));
        }

        // vệt sáng ngang kiểu ống kính điện ảnh
        if (p.streak > 0.0f) {
            float3 st = float3(0.0f);
            for (int i = -6; i <= 6; ++i) {
                float3 s = src.sample(smp, uv + float2(float(i) * 0.012f / aspect * 2.0f, 0.0f), level(max(3.0f + bias, 1.0f))).rgb;
                st += s * (saturate((luma(s) - 0.75f) * 4.0f) * (1.0f - abs(float(i)) / 7.0f));
            }
            c += st * float3(0.45f, 0.65f, 1.0f) * (0.12f * p.streak) * (1.0f - saturate(c));
        }

        // tia nắng và lóa ống kính, chỉ khi thấy mặt trời (trời âm u thì sunK = 0)
        if (p.hasDepth != 0u && p.sunK > 0.01f) {
            float2 sun = float2(p.sunX, p.sunY);
            float2 toSun = sun - uv;
            float dist = length(float2(toSun.x * aspect, toSun.y));
            if (p.rays > 0.0f && dist < 1.2f) {
                float jit = fract(52.9829189f * fract(dot(float2(gid), float2(0.06711056f, 0.00583715f))));
                float acc = 0.0f;
                float w = 1.0f;
                for (int i = 0; i < 20; ++i) {
                    float2 s = uv + toSun * ((float(i) + jit) / 20.0f);
                    if (isSky(rawDepth(dep, s, p), p)) acc += w * saturate((luma(src.sample(smp, s, level(2.0f)).rgb) - 0.7f) * 3.0f);
                    w *= 0.92f;
                }
                c += float3(1.0f, 0.90f, 0.72f) * (acc * 0.09f * p.rays * p.sunK * (1.0f - smoothstep(0.3f, 1.2f, dist))) * (1.0f - saturate(c));
            }
            if (p.flare > 0.0f && isSky(rawDepth(dep, sun, p), p)) {
                float3 f = float3(0.0f);
                for (int i = 0; i < 4; ++i) {
                    float k = 0.35f + 0.42f * float(i);
                    float2 d = uv - (sun + (float2(0.5f) - sun) * (k * 1.6f));
                    float rr = 0.025f + 0.018f * float(i);
                    float disc = 1.0f - smoothstep(rr * 0.6f, rr, length(float2(d.x * aspect, d.y)));
                    f += float3(0.5f + 0.12f * float(i), 0.7f, 1.0f - 0.14f * float(i)) * disc;
                }
                c += f * (0.12f * p.flare * p.sunK);
            }
        }

        // trời sâu màu hơn
        if (p.skyBoost > 0.0f && p.hasDepth != 0u && isSky(rawDepth(dep, uv, p), p)) {
            float k = p.skyBoost * (1.0f - mapFade(uv, p));
            c = mix(float3(luma(c)), c, 1.0f + 0.35f * k);
            c *= mix(float3(1.0f), float3(0.86f, 0.94f, 1.04f), k * (1.0f - smoothstep(0.75f, 1.0f, luma(c))));
        }
        // quầng đỏ cam quanh chỗ rất sáng như phim nhựa
        if (p.halation > 0.0f) {
            float3 hs = src.sample(smp, uv, level(max(3.0f + bias, 1.0f))).rgb;
            c += float3(1.0f, 0.35f, 0.15f) * (saturate(luma(hs) - 0.65f) * 0.9f * p.halation) * (1.0f - saturate(c));
        }
        // nắng toả ấm quanh mặt trời
        if (p.sunGlow > 0.0f && p.sunK > 0.01f) {
            float2 dv = uv - float2(p.sunX, p.sunY);
            float g = exp(-length(float2(dv.x * aspect, dv.y)) * 3.0f);
            c += float3(1.0f, 0.78f, 0.52f) * (g * 0.3f * p.sunGlow * p.sunK) * (1.0f - saturate(c));
        }

        c *= p.exposure * p.autoExp;

        // tone điện ảnh (đường cong ACES), pha theo filmic
        float3 lin = saturate(c) * saturate(c) * 0.6f;
        float3 aces = (lin * (2.51f * lin + 0.03f)) / (lin * (2.43f * lin + 0.59f) + 0.14f);
        float3 film = float3(sqrt(saturate(aces.x / 0.673f)), sqrt(saturate(aces.y / 0.673f)), sqrt(saturate(aces.z / 0.673f)));
        c = mix(c, film, p.filmic);

        // tone AgX rút gọn: vùng cháy sáng chuyển màu mượt
        if (p.agx > 0.0f) {
            float3 al = pow(max(c, float3(1e-4f)), float3(2.2f));
            float3 x = saturate((log2(al) + 12.47f) / 16.5f);
            float3 x2 = x * x;
            float3 x4 = x2 * x2;
            float3 ag = 15.5f * x4 * x2 - 40.14f * x4 * x + 31.96f * x4 - 6.868f * x2 * x + 0.4298f * x2 + 0.1191f * x - 0.00232f;
            c = mix(c, saturate(ag), p.agx);
        }
        // HDR: nâng chỗ tối, ghìm chỗ sáng theo vùng xung quanh
        if (p.hdr > 0.0f) {
            float k = luma(src.sample(smp, uv, level(max(4.0f + bias, 1.0f))).rgb);
            c *= 1.0f + p.hdr * (0.35f * (1.0f - k) * (1.0f - k) - 0.18f * k * k);
        }

        float3 inBlack = float3(0.0314f, 0.0353f, 0.0392f);
        float3 inWhite = float3(0.9568f, 0.9353f, 0.9137f);
        float3 lv = saturate((c - inBlack) / (inWhite - inBlack));
        c = mix(saturate(c), lv, p.levels);

        c = saturate((c - 0.5f) * p.contrast + 0.5f);
        c = pow(max(c, float3(0.0f)), float3(1.0f / p.gammaC));
        float lm = luma(c);
        c += float3(p.shadows * 0.25f * (1.0f - lm) * (1.0f - lm) + p.highlights * 0.25f * lm * lm) * (c * (1.0f - c) + 0.15f);
        // bóng ngả xanh ngọc, vùng sáng ngả cam (tông phim)
        c += (float3(-0.05f, 0.015f, 0.05f) * (1.0f - smoothstep(0.1f, 0.55f, lm)) + float3(0.05f, 0.012f, -0.045f) * smoothstep(0.45f, 0.95f, lm)) * p.tealOrange;
        c *= float3(1.0f + 0.10f * p.temperature, 1.0f, 1.0f - 0.10f * p.temperature);   // ấm / lạnh
        float mx = max(c.x, max(c.y, c.z));
        float sat = mx - min(c.x, min(c.y, c.z));
        c = mix(float3(luma(c)), c, p.saturation * (1.0f + p.vibrance * (1.0f - sat)));   // vibrance: màu nhạt được đẩy nhiều hơn

        if (p.bleach > 0.0f) {
            float bl = luma(c);
            float3 ov = (bl < 0.5f) ? (2.0f * c * bl) : (1.0f - 2.0f * (1.0f - c) * (1.0f - bl));
            c = mix(c, saturate(ov), p.bleach);
        }
        if (p.technicolor > 0.0f) c = mix(c, saturate(c + (c - (c.gbr + c.brg) * 0.5f) * 0.45f), p.technicolor);

        c *= 1.0f - p.vignette * smoothstep(0.2f, 2.0f, length(q));
        if (p.dehaze > 0.0f) {
            float veil = p.dehaze * 0.12f;
            c = saturate((c - veil) / (1.0f - veil));
        }
        c += c * (p.night * p.nightBright * 0.8f) * (1.0f - saturate(luma(c)));       // đêm: nâng vùng tối
        c *= float3(1.0f + 0.2f * p.red, 1.0f + 0.2f * p.green, 1.0f + 0.2f * p.blue);
        float n = fract(sin(dot(float2(gid) + fract(p.time) * 91.7f, float2(12.9898f, 78.233f))) * 43758.5453f);
        c += (n - 0.5f) * p.grain * mix(1.0f, 0.52f, p.night) * 2.0f;
        if (uv.y < p.letterbox || uv.y > 1.0f - p.letterbox) c = float3(0.0f);
        dst.write(float4(saturate(c), base.a), gid);
    }

    // lưới 96x54: độ sáng trung bình (tự chỉnh sáng) và phần trời rất sáng (tìm mặt trời)
    kernel void enb_probe(texture2d<float, access::sample> src [[texture(0)]],
                          depth2d<float, access::read>    dep  [[texture(2)]],
                          constant Params &p                   [[buffer(0)]],
                          device float *out                    [[buffer(1)]],
                          uint2 gid                            [[thread_position_in_grid]])
    {
        if (gid.x >= 96u || gid.y >= 54u) return;
        float2 uv = (float2(gid) + 0.5f) / float2(96.0f, 54.0f);
        float l = luma(src.sample(smp, uv, level(3.0f)).rgb);
        float sun = 0.0f;
        if (p.hasDepth != 0u && isSky(rawDepth(dep, uv, p), p)) sun = max(l - 0.90f, 0.0f);
        out[gid.y * 96u + gid.x] = l;
        out[96u * 54u + gid.y * 96u + gid.x] = sun;
    }
    )];
}

typedef struct {
    __unsafe_unretained id<MTLTexture> key;
    uint32_t draws;
    float vpW, vpH;
    BOOL rev;
} CandInfo;

static id<MTLDevice>               gDev;
static id<MTLComputePipelineState> gPSO, gProbe;
static id<MTLBuffer>               gProbeBuf[3];
static id<MTLTexture>              gScratch, gDepthCopy, gNoDepth, gSnap, gLast;
static id<MTLTexture>              gCandTex[SSR_MAX_CAND];
static CandInfo                    gCand[SSR_MAX_CAND], gSnapInfo, gLastInfo;
static int                         gCandCount;
static uint32_t                    gGen = 1, gDrawW, gDrawH, gFrame, gLastFrame;
static volatile uint32_t           gMatchFrame;           // frame gần nhất thấy cảnh trùng tỉ lệ màn hình
static os_unfair_lock              gLock = OS_UNFAIR_LOCK_INIT;
static BOOL                        gHooked, gEncoderHooked, gSawDraws;
static char                        kDrawKey;
static volatile float              gSunX = 0.5f, gSunY = 0.2f, gSunK, gExp = 1, gNight;

static __thread __unsafe_unretained id tEnc;
static __thread int      tSlot;
static __thread uint32_t tGen;

static NSString *docDir(void) {
    return NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES).firstObject;
}
static void ENBLog(NSString *fmt, ...) NS_FORMAT_FUNCTION(1, 2);
static void ENBLog(NSString *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    NSString *msg = [[NSString alloc] initWithFormat:fmt arguments:ap];
    va_end(ap);
    NSLog(@"[ENB] %@", msg);
    FILE *f = fopen([docDir() stringByAppendingPathComponent:@"enb.log"].fileSystemRepresentation, "a");
    if (f) { fprintf(f, "%s\n", msg.UTF8String); fclose(f); }
}

#pragma mark - Cấu hình

static float clampf(float v, float lo, float hi) { return fmaxf(lo, fminf(hi, v)); }

static BOOL gMapUserX;    // người dùng tự đặt mapleft/mapright thì giữ nguyên số đó
// mini map của game co theo chiều cao màn hình: quy đổi số đo (máy tỉ lệ 2796x1290) sang tỉ lệ đang chạy
static float mapScale(float aspect) { return gMapUserX ? 1.0f : (2796.0f / 1290.0f) / aspect; }

static ENBParams gDefault;      // để mỗi lần đọc lại file thì quay về mặc định trước

// 1 tự nhiên, 2 điện ảnh, 3 rực rỡ, 4 ngày mưa lạnh, 5 giống PC
static void applyPreset(int n) {
    if (n == 2) { gCfg.filmic = 0.55f; gCfg.tealOrange = 0.6f; gCfg.contrast = 1.08f; gCfg.vignette = 0.38f; gCfg.streak = 0.4f; gCfg.saturation = 0.95f; }
    else if (n == 3) { gCfg.vibrance = 0.35f; gCfg.saturation = 1.1f; gCfg.clarity = 0.35f; gCfg.contrast = 1.05f; }
    else if (n == 4) { gCfg.temperature = -0.3f; gCfg.saturation = 0.9f; gCfg.fog = 0.3f; gCfg.bloom = 0.1f; gCfg.shadows = 0.1f; }
    else if (n == 5) { gCfg.sharpen = 0.5f; gCfg.cas = 0.6f; gCfg.hdr = 0.4f; gCfg.halation = 0.25f; gCfg.skyBoost = 0.5f; gCfg.sunGlow = 0.5f; gCfg.agx = 0.25f; gCfg.ao = 0.55f; gCfg.bloom = 0.09f; }
    else if (n == 6) { gCfg.sharpen = 0.6f; gCfg.cas = 0.55f; gCfg.clarity = 0.2f; gCfg.fxaa = 0.35f; gCfg.exposure = 1.03f; gCfg.adapt = 0.35f; gCfg.contrast = 1.06f; gCfg.gammaC = 1.0f; gCfg.shadows = 0.08f; gCfg.highlights = -0.18f; gCfg.hdr = 0.3f; gCfg.agx = 0.15f; gCfg.filmic = 0.3f; gCfg.saturation = 1.04f; gCfg.vibrance = 0.18f; gCfg.temperature = 0.12f; gCfg.tealOrange = 0.12f; gCfg.levels = 0.4f; gCfg.ao = 0.6f; gCfg.aoRadius = 0.9f; gCfg.gi = 0.35f; gCfg.bloom = 0.09f; gCfg.rays = 0.8f; gCfg.flare = 0.1f; gCfg.streak = 0.05f; gCfg.sunGlow = 0.45f; gCfg.halation = 0.12f; gCfg.skyBoost = 0.55f; gCfg.bleach = 0.0f; gCfg.technicolor = 0.08f; gCfg.vignette = 0.12f; gCfg.grain = 0.0f; gCfg.deband = 0.5f; gCfg.nightBright = 0.15f; gCfg.nightBloom = 0.35f; }   // kiểu QuantV
}

static void applyText(NSString *t) {
    gCfg = gDefault;
    gFov = 55.0f;
    gMapUserX = NO;
    // preset đọc trước để các dòng khác luôn đè lên được
    for (NSString *line in [t componentsSeparatedByCharactersInSet:NSCharacterSet.newlineCharacterSet]) {
        NSArray<NSString *> *kv = [line componentsSeparatedByString:@"="];
        if (kv.count == 2 && [[kv[0] stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet].lowercaseString isEqualToString:@"preset"])
            applyPreset(kv[1].intValue);
    }
    for (NSString *line in [t componentsSeparatedByCharactersInSet:NSCharacterSet.newlineCharacterSet]) {
        NSArray<NSString *> *kv = [line componentsSeparatedByString:@"="];
        if (kv.count != 2) continue;
        NSString *k = [kv[0] stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet].lowercaseString;
        float v = kv[1].floatValue;
        if ([k isEqualToString:@"enable"]) gCfg.enable = v > 0.5f;
        else if ([k isEqualToString:@"sharpen"]) gCfg.sharpen = clampf(v, 0, 3);
        else if ([k isEqualToString:@"bloom"]) gCfg.bloom = clampf(v, 0, 1);
        else if ([k isEqualToString:@"levels"]) gCfg.levels = clampf(v, 0, 1);
        else if ([k isEqualToString:@"saturation"]) gCfg.saturation = clampf(v, 0, 2);
        else if ([k isEqualToString:@"exposure"]) gCfg.exposure = clampf(v, 0.3f, 2);
        else if ([k isEqualToString:@"vignette"]) gCfg.vignette = clampf(v, 0, 1);
        else if ([k isEqualToString:@"grain"]) gCfg.grain = clampf(v, 0, 0.05f);
        else if ([k isEqualToString:@"filmic"]) gCfg.filmic = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"temperature"]) gCfg.temperature = clampf(v, -1.0f, 1.0f);
        else if ([k isEqualToString:@"vibrance"]) gCfg.vibrance = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"aberration"]) gCfg.aberration = clampf(v, 0.0f, 0.01f);
        else if ([k isEqualToString:@"ao"]) gCfg.ao = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"aoradius"]) gCfg.aoRadius = clampf(v, 0.1f, 3.0f);
        else if ([k isEqualToString:@"dof"]) gCfg.dof = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"dofstart"]) gCfg.dofStart = clampf(v, 5.0f, 500.0f);
        else if ([k isEqualToString:@"rays"]) gCfg.rays = clampf(v, 0.0f, 2.0f);
        else if ([k isEqualToString:@"flare"]) gCfg.flare = clampf(v, 0.0f, 2.0f);
        else if ([k isEqualToString:@"adapt"]) gCfg.adapt = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"fov"]) gFov = clampf(v, 20, 110);
        else if ([k isEqualToString:@"fxaa"]) gCfg.fxaa = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"clarity"]) gCfg.clarity = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"streak"]) gCfg.streak = clampf(v, 0.0f, 2.0f);
        else if ([k isEqualToString:@"fog"]) gCfg.fog = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"fogstart"]) gCfg.fogStart = clampf(v, 5.0f, 500.0f);
        else if ([k isEqualToString:@"contrast"]) gCfg.contrast = clampf(v, 0.7f, 1.5f);
        else if ([k isEqualToString:@"gamma"]) gCfg.gammaC = clampf(v, 0.6f, 1.6f);
        else if ([k isEqualToString:@"shadows"]) gCfg.shadows = clampf(v, -1.0f, 1.0f);
        else if ([k isEqualToString:@"highlights"]) gCfg.highlights = clampf(v, -1.0f, 1.0f);
        else if ([k isEqualToString:@"tealorange"]) gCfg.tealOrange = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"letterbox"]) gCfg.letterbox = clampf(v, 0.0f, 0.15f);
        else if ([k isEqualToString:@"autofocus"]) gCfg.autofocus = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"gi"]) gCfg.gi = clampf(v, 0.0f, 2.0f);
        else if ([k isEqualToString:@"deband"]) gCfg.deband = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"dehaze"]) gCfg.dehaze = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"lensdirt"]) gCfg.lensDirt = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"nightbright"]) gCfg.nightBright = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"nightbloom"]) gCfg.nightBloom = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"red"]) gCfg.red = clampf(v, -1.0f, 1.0f);
        else if ([k isEqualToString:@"green"]) gCfg.green = clampf(v, -1.0f, 1.0f);
        else if ([k isEqualToString:@"blue"]) gCfg.blue = clampf(v, -1.0f, 1.0f);
        else if ([k isEqualToString:@"cas"]) gCfg.cas = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"hdr"]) gCfg.hdr = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"halation"]) gCfg.halation = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"bleach"]) gCfg.bleach = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"technicolor"]) gCfg.technicolor = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"skyboost"]) gCfg.skyBoost = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"sunglow"]) gCfg.sunGlow = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"agx"]) gCfg.agx = clampf(v, 0.0f, 1.0f);
        else if ([k isEqualToString:@"mapleft"]) { gCfg.mapL = v; gMapUserX = YES; }
        else if ([k isEqualToString:@"mapright"]) { gCfg.mapR = v; gMapUserX = YES; }
        else if ([k isEqualToString:@"maptop"]) { gCfg.mapT = v;  }
    }
}
static void reloadConfig(void) {
    applyText([NSString stringWithContentsOfFile:[docDir() stringByAppendingPathComponent:@"enb.ini"]
                                        encoding:NSUTF8StringEncoding error:nil]);
}

#pragma mark - Bắt depth, chọn depth

static BOOL swizzle(Class cls, SEL sel, IMP imp, IMP *orig) {
    if (*orig) return YES;
    Method m = class_getInstanceMethod(cls, sel);
    if (!m) return NO;
    IMP old = method_getImplementation(m);
    if (old == imp) return YES;
    *orig = old;
    class_replaceMethod(cls, sel, imp, method_getTypeEncoding(m));
    return YES;
}

static id<MTLTexture> makeTex(MTLPixelFormat f, NSUInteger w, NSUInteger h, MTLTextureUsage use, BOOL mips) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:mips];
    td.usage = use;
    td.storageMode = MTLStorageModePrivate;
    return [gDev newTextureWithDescriptor:td];
}

static BOOL sameShape(id<MTLTexture> t, id<MTLTexture> u) {
    return t && u && t.width == u.width && t.height == u.height && t.pixelFormat == u.pixelFormat;
}

static BOOL copyDepth(id<MTLCommandBuffer> cb, id<MTLTexture> from, id<MTLTexture> __strong *to) {
    if (!sameShape(from, *to)) *to = makeTex(from.pixelFormat, from.width, from.height, MTLTextureUsageShaderRead, NO);
    if (!*to) return NO;
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b copyFromTexture:from toTexture:*to];
    [b endEncoding];
    return b != nil;
}

#pragma mark - Đếm draw và viewport

static inline void countDraw(__unsafe_unretained id enc) {
    if (enc == tEnc && tGen == gGen) gCand[tSlot].draws++;
}

static void (*o_dp)(id, SEL, MTLPrimitiveType, NSUInteger, NSUInteger);
static void h_dp(id s, SEL c, MTLPrimitiveType t, NSUInteger a, NSUInteger n) { countDraw(s); o_dp(s, c, t, a, n); }
static void (*o_dpi)(id, SEL, MTLPrimitiveType, NSUInteger, NSUInteger, NSUInteger);
static void h_dpi(id s, SEL c, MTLPrimitiveType t, NSUInteger a, NSUInteger n, NSUInteger i) { countDraw(s); o_dpi(s, c, t, a, n, i); }
static void (*o_di)(id, SEL, MTLPrimitiveType, NSUInteger, MTLIndexType, id, NSUInteger);
static void h_di(id s, SEL c, MTLPrimitiveType t, NSUInteger n, MTLIndexType it, id b, NSUInteger o) { countDraw(s); o_di(s, c, t, n, it, b, o); }
static void (*o_dii)(id, SEL, MTLPrimitiveType, NSUInteger, MTLIndexType, id, NSUInteger, NSUInteger);
static void h_dii(id s, SEL c, MTLPrimitiveType t, NSUInteger n, MTLIndexType it, id b, NSUInteger o, NSUInteger i) { countDraw(s); o_dii(s, c, t, n, it, b, o, i); }
static void (*o_diib)(id, SEL, MTLPrimitiveType, NSUInteger, MTLIndexType, id, NSUInteger, NSUInteger, NSInteger, NSUInteger);
static void h_diib(id s, SEL c, MTLPrimitiveType t, NSUInteger n, MTLIndexType it, id b, NSUInteger o, NSUInteger i, NSInteger bv, NSUInteger bi) {
    countDraw(s); o_diib(s, c, t, n, it, b, o, i, bv, bi);
}
static void (*o_vp)(id, SEL, MTLViewport);
static void h_vp(id s, SEL c, MTLViewport v) {
    if (s == tEnc && tGen == gGen) {
        // scaling / dynamic resolution: cảnh chỉ vẽ vào một phần depth texture
        if (v.originX < 1 && v.originY < 1 && v.width > gCand[tSlot].vpW) {
            gCand[tSlot].vpW = v.width;
            gCand[tSlot].vpH = fabs(v.height);
        }
    }
    o_vp(s, c, v);
}

static void hookEncoder(id enc) {
    Class k = object_getClass(enc);
    swizzle(k, @selector(drawPrimitives:vertexStart:vertexCount:), (IMP)h_dp, (IMP *)&o_dp);
    swizzle(k, @selector(drawPrimitives:vertexStart:vertexCount:instanceCount:), (IMP)h_dpi, (IMP *)&o_dpi);
    swizzle(k, @selector(drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:), (IMP)h_di, (IMP *)&o_di);
    swizzle(k, @selector(drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:), (IMP)h_dii, (IMP *)&o_dii);
    swizzle(k, @selector(drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:), (IMP)h_diib, (IMP *)&o_diib);
    swizzle(k, @selector(setViewport:), (IMP)h_vp, (IMP *)&o_vp);
}

static id (*o_rce)(id, SEL, MTLRenderPassDescriptor *);
static id h_rce(id self, SEL _c, MTLRenderPassDescriptor *d) {
    MTLRenderPassDepthAttachmentDescriptor *da = d.depthAttachment;
    id<MTLTexture> t = da.texture;
    int slot = -1;
    if (t && gDrawW && gDrawH && t.textureType == MTLTextureType2D && t.storageMode != MTLStorageModeMemoryless &&
        (t.pixelFormat == MTLPixelFormatDepth32Float || t.pixelFormat == MTLPixelFormatDepth32Float_Stencil8 ||
         t.pixelFormat == MTLPixelFormatDepth16Unorm)) {
        double sc = (double)t.width / gDrawW;
        double ar = ((double)t.width / t.height) / ((double)gDrawW / gDrawH);
        double own = (double)t.width / t.height;
        BOOL match = fabs(ar - 1.0) < 0.18;
        BOOL other = t.width != t.height && own >= 0.75 && own <= 2.6 && gFrame - gMatchFrame > 30;   // không lấy bóng đổ
        if (sc >= 0.1 && sc <= 8.0 && (match || other)) {
            if (da.storeAction == MTLStoreActionDontCare) da.storeAction = MTLStoreActionStore;
            os_unfair_lock_lock(&gLock);
            for (int i = 0; i < gCandCount; i++) if (gCand[i].key == t) { slot = i; break; }
            if (slot < 0 && gCandCount < SSR_MAX_CAND) {
                slot = gCandCount++;
                gCandTex[slot] = t;
                gCand[slot] = (CandInfo){ .key = t, .rev = SSR_ASSUME_REVERSED_Z };
            }
            if (slot >= 0 && da.loadAction == MTLLoadActionClear) {
                // Điện thoại / menu 3D hay xoá lại depth của cảnh: chụp lại trước khi mất.
                if (gCand[slot].draws >= SSR_MIN_SCENE_DRAWS && gCand[slot].draws > gSnapInfo.draws &&
                    copyDepth(self, t, &gSnap)) gSnapInfo = gCand[slot];
                gCand[slot].draws = 0;
                gCand[slot].vpW = gCand[slot].vpH = 0;
                gCand[slot].rev = da.clearDepth < 0.5;
            }
            os_unfair_lock_unlock(&gLock);
        }
    }
    id enc = o_rce(self, _c, d);
    if (enc && !gEncoderHooked) { hookEncoder(enc); gEncoderHooked = YES; }
    tEnc = slot >= 0 ? enc : nil;
    tSlot = slot >= 0 ? slot : 0;
    tGen = gGen;
    return enc;
}

static int chooseDepth(void) {
    int best = -1, prev = -1;
    double bestScore = -1;
    for (int i = 0; i < gCandCount; i++) {
        id<MTLTexture> t = gCandTex[i];
        // số draw là chính; nếu bằng nhau thì ưu tiên 32-bit và kích thước lớn
        double score = gCand[i].draws * 1e9 + (t.pixelFormat != MTLPixelFormatDepth16Unorm ? 5e8 : 0) + t.width * t.height;
        if (score > bestScore) { bestScore = score; best = i; }
        if (t == gLast) prev = i;
    }
    // tránh nhảy qua lại giữa hai depth
    if (prev >= 0 && gCand[prev].draws >= SSR_MIN_SCENE_DRAWS && gCand[best].draws < gCand[prev].draws * 3 / 2) return prev;
    return best;
}

#pragma mark - Vẽ

static void probeConsume(uint32_t idx) {
    const float *d = (const float *)gProbeBuf[idx].contents;
    const int n = PROBE_W * PROBE_H;
    double lum = 0, w = 0, x = 0, y = 0, xx = 0, yy = 0;
    for (int i = 0; i < n; i++) {
        lum += d[i];
        double s = d[n + i];
        if (s <= 0) continue;
        double u = (i % PROBE_W + 0.5) / PROBE_W, v = (i / PROBE_W + 0.5) / PROBE_H;
        w += s; x += s * u; y += s * v; xx += s * u * u; yy += s * v * v;
    }
    lum /= n;
    float target = fmaxf(0.85f, fminf(1.18f, 0.42f / (float)(lum + 0.02)));
    gExp += (target - gExp) * 0.03f;               // mắt thích nghi từ từ
    float dark = fmaxf(0, fminf(1, (0.30f - (float)lum) / 0.18f));
    gNight += (dark - gNight) * 0.03f;             // trời tối dần thì tăng các thông số ban đêm
    float k = 0;
    if (w > 0.05) {
        x /= w; y /= w;
        double spread = sqrt(fmax(0.0, xx / w - x * x) + fmax(0.0, yy / w - y * y));
        k = fmaxf(0, fminf(1, (float)(1.0 - (spread - 0.05) * 8.0)));   // sáng gom một chỗ mới là mặt trời
        gSunX += ((float)x - gSunX) * 0.15f;
        gSunY += ((float)y - gSunY) * 0.15f;
    }
    gSunK += (k - gSunK) * 0.08f;
}

static void encodeENB(id<MTLCommandBuffer> cb, id<CAMetalDrawable> drawable) {
    gFrame++;

    id<MTLTexture> depth = nil;
    CandInfo info = {0};
    os_unfair_lock_lock(&gLock);
    int i = gCandCount ? chooseDepth() : -1;
    if (i >= 0 && gCand[i].draws >= SSR_MIN_SCENE_DRAWS) gSawDraws = YES;
    if (i >= 0 && gCand[i].draws >= SSR_MIN_SCENE_DRAWS && gDrawW && gDrawH &&
        fabs(((double)gCandTex[i].width / gCandTex[i].height) / ((double)gDrawW / gDrawH) - 1.0) < 0.18) gMatchFrame = gFrame;
    BOOL snap = NO;
    if (gSnapInfo.draws && (i < 0 || gSnapInfo.draws > gCand[i].draws)) { depth = gSnap; info = gSnapInfo; snap = YES; }
    else if (i >= 0 && (gCand[i].draws >= SSR_MIN_SCENE_DRAWS || !gLast)) { depth = gCandTex[i]; info = gCand[i]; }
    if (depth) { gLast = depth; gLastInfo = info; gLastFrame = gFrame; }
    else if (gLast && gFrame - gLastFrame <= SSR_KEEP_FRAMES) { depth = gLast; info = gLastInfo; }
    else if (i >= 0 && !gSawDraws) { depth = gCandTex[i]; info = gCand[i]; }   // game vẽ kiểu indirect, không đếm được draw
    for (int j = 0; j < gCandCount; j++) gCandTex[j] = nil;
    gCandCount = 0;
    gSnapInfo.draws = 0;
    gGen++;
    os_unfair_lock_unlock(&gLock);


    if (gCfg.enable < 0.5f) return;
    id<MTLTexture> color = drawable.texture;
    if (!color || color.isFramebufferOnly || !(color.usage & MTLTextureUsageShaderWrite)) return;
    NSProcessInfo *pi = NSProcessInfo.processInfo;
    if (pi.thermalState == NSProcessInfoThermalStateCritical) return;

    if (!sameShape(color, gScratch))
        gScratch = makeTex(color.pixelFormat, color.width, color.height,
                           MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget, YES);
    if (!gScratch) return;

    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromTexture:color sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
             sourceSize:MTLSizeMake(color.width, color.height, 1)
              toTexture:gScratch destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    [bl generateMipmapsForTexture:gScratch];
    [bl endEncoding];

    if (depth && !(depth.usage & MTLTextureUsageShaderRead))
        depth = copyDepth(cb, depth, &gDepthCopy) ? gDepthCopy : nil;

    ENBParams p = gCfg;
    float asp = (float)color.width / (float)color.height;
    p.mapL *= mapScale(asp);
    p.mapR *= mapScale(asp);
    p.time = (float)fmod(CACurrentMediaTime(), 3600.0);
    p.hasDepth = depth != nil;
    p.reversedZ = info.rev;
    p.vpW = !depth ? 1 : info.vpW > 0 ? MIN(info.vpW, (float)depth.width) : depth.width;
    p.vpH = !depth ? 1 : info.vpH > 0 ? MIN(info.vpH, (float)depth.height) : depth.height;
    p.tanHalfFovY = tanf(gFov * (float)M_PI / 360.0f);
    p.sunX = gSunX; p.sunY = gSunY; p.sunK = gSunK;
    p.night = gNight;
    p.autoExp = 1.0f + (gExp - 1.0f) * p.adapt;
    // máy nóng hoặc bật tiết kiệm pin: bỏ các phần nặng
    if (pi.lowPowerModeEnabled || pi.thermalState == NSProcessInfoThermalStateSerious) { p.ao = 0; p.rays = 0; p.gi = 0; p.cas = 0; p.hdr = 0; p.halation = 0; }

    uint32_t idx = gFrame % 3;
    id<MTLComputeCommandEncoder> pe = [cb computeCommandEncoder];
    [pe setComputePipelineState:gProbe];
    [pe setTexture:gScratch atIndex:0];
    [pe setTexture:(depth ?: gNoDepth) atIndex:2];
    [pe setBytes:&p length:sizeof(p) atIndex:0];
    [pe setBuffer:gProbeBuf[idx] offset:0 atIndex:1];
    [pe dispatchThreadgroups:MTLSizeMake(12, 7, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [pe endEncoding];
    [cb addCompletedHandler:^(id<MTLCommandBuffer> c) { probeConsume(idx); }];

    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:gPSO];
    [ce setTexture:gScratch atIndex:0];
    [ce setTexture:color atIndex:1];
    [ce setTexture:(depth ?: gNoDepth) atIndex:2];
    [ce setBytes:&p length:sizeof(p) atIndex:0];
    NSUInteger tw = gPSO.threadExecutionWidth;
    NSUInteger th = MAX(gPSO.maxTotalThreadsPerThreadgroup / tw, (NSUInteger)1);
    [ce dispatchThreadgroups:MTLSizeMake((color.width + tw - 1) / tw, (color.height + th - 1) / th, 1)
       threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
    [ce endEncoding];
}

#pragma mark - Hook

static void (*o_present)(id, SEL, id);
static void h_present(id s, SEL c, id d) {
    objc_setAssociatedObject(s, &kDrawKey, d, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    o_present(s, c, d);
}
static void (*o_presentAt)(id, SEL, id, CFTimeInterval);
static void h_presentAt(id s, SEL c, id d, CFTimeInterval t) {
    objc_setAssociatedObject(s, &kDrawKey, d, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    o_presentAt(s, c, d, t);
}
static void (*o_presentAfter)(id, SEL, id, CFTimeInterval);
static void h_presentAfter(id s, SEL c, id d, CFTimeInterval t) {
    objc_setAssociatedObject(s, &kDrawKey, d, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    o_presentAfter(s, c, d, t);
}
static void (*o_commit)(id, SEL);
static void h_commit(id s, SEL c) {
    id d = objc_getAssociatedObject(s, &kDrawKey);
    if (d) {
        objc_setAssociatedObject(s, &kDrawKey, nil, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        encodeENB(s, d);
    }
    o_commit(s, c);
}
static void (*o_setFBO)(id, SEL, BOOL);
static void h_setFBO(id s, SEL c, BOOL v) { o_setFBO(s, c, NO); }
static id (*o_next)(id, SEL);
static id h_next(CAMetalLayer *s, SEL c) {
    if (s.framebufferOnly) s.framebufferOnly = NO;
    CGSize sz = s.drawableSize;
    gDrawW = (uint32_t)sz.width;
    gDrawH = (uint32_t)sz.height;
    return o_next(s, c);
}

static NSDate *iniDate(void);
static void install(void) {
    if (gHooked) return;
    gDev = MTLCreateSystemDefaultDevice();
    NSError *err = nil;
    id<MTLLibrary> lib = [gDev newLibraryWithSource:shaderSource() options:nil error:&err];
    id<MTLFunction> fn = [lib newFunctionWithName:@"enb"];
    if (fn) gPSO = [gDev newComputePipelineStateWithFunction:fn error:&err];
    id<MTLFunction> pf = [lib newFunctionWithName:@"enb_probe"];
    if (pf) gProbe = [gDev newComputePipelineStateWithFunction:pf error:&err];
    if (!gPSO || !gProbe) { ENBLog(@"lỗi shader: %@", err); return; }
    for (int i = 0; i < 3; i++)
        gProbeBuf[i] = [gDev newBufferWithLength:PROBE_W * PROBE_H * 2 * sizeof(float) options:MTLResourceStorageModeShared];
    gNoDepth = makeTex(MTLPixelFormatDepth32Float, 1, 1, MTLTextureUsageShaderRead, NO);   // dùng khi chưa có depth (menu)
    gDefault = gCfg;
    if (iniDate()) reloadConfig();
    else applyPreset(6);    // chưa có enb.ini thì vào sẵn bộ kiểu QuantV
    id<MTLCommandBuffer> cb = [[gDev newCommandQueue] commandBuffer];
    Class k = object_getClass(cb);
    swizzle(k, @selector(renderCommandEncoderWithDescriptor:), (IMP)h_rce, (IMP *)&o_rce);
    swizzle(k, @selector(commit), (IMP)h_commit, (IMP *)&o_commit);
    swizzle(k, @selector(presentDrawable:), (IMP)h_present, (IMP *)&o_present);
    swizzle(k, @selector(presentDrawable:atTime:), (IMP)h_presentAt, (IMP *)&o_presentAt);
    swizzle(k, @selector(presentDrawable:afterMinimumDuration:), (IMP)h_presentAfter, (IMP *)&o_presentAfter);
    [cb commit];
    gHooked = YES;
    ENBLog(@"đã chạy trên %@", gDev.name);
}

#pragma mark - Menu trong game

// Lấy lớp UIKit lúc chạy: lệnh build không cần -framework UIKit
#define UIK(n) NSClassFromString(@#n)

typedef struct { const char *key, *title; size_t off; float lo, hi; int cat; } MenuItem;
#define ITEM(k, t, f, lo, hi, c) { k, t, offsetof(ENBParams, f), lo, hi, c }
static const MenuItem kItems[] = {
    ITEM("sharpen", "Độ nét", sharpen, 0, 3, 0),          ITEM("clarity", "Độ trong", clarity, 0, 1, 0),
    ITEM("fxaa", "Khử răng cưa", fxaa, 0, 1, 0),          ITEM("exposure", "Độ sáng", exposure, 0.3f, 2, 2),
    ITEM("adapt", "Tự chỉnh sáng", adapt, 0, 1, 2),       ITEM("contrast", "Tương phản", contrast, 0.7f, 1.5f, 2),
    ITEM("gamma", "Gamma", gammaC, 0.6f, 1.6f, 2),        ITEM("shadows", "Vùng tối", shadows, -1, 1, 2),
    ITEM("highlights", "Vùng sáng", highlights, -1, 1, 2), ITEM("saturation", "Bão hoà", saturation, 0, 2, 1),
    ITEM("vibrance", "Màu nhạt", vibrance, 0, 1, 1),      ITEM("temperature", "Ấm / lạnh", temperature, -1, 1, 1),
    ITEM("filmic", "Điện ảnh", filmic, 0, 1, 1),          ITEM("tealorange", "Tông phim", tealOrange, 0, 1, 1),
    ITEM("levels", "Mức đen trắng", levels, 0, 1, 1),     ITEM("ao", "Bóng SSAO", ao, 0, 1, 2),
    ITEM("aoradius", "Cỡ bóng", aoRadius, 0.1f, 3, 2),    ITEM("bloom", "Bloom", bloom, 0, 1, 3),
    ITEM("rays", "Tia nắng", rays, 0, 2, 3),              ITEM("flare", "Lóa ống kính", flare, 0, 2, 3),
    ITEM("streak", "Vệt sáng", streak, 0, 2, 3),          ITEM("fog", "Sương", fog, 0, 1, 3),
    ITEM("fogstart", "Sương từ xa", fogStart, 5, 500, 3), ITEM("dof", "Xoá phông", dof, 0, 1, 3),
    ITEM("dofstart", "Phông từ xa", dofStart, 5, 500, 3), ITEM("vignette", "Tối viền", vignette, 0, 1, 3),
    ITEM("grain", "Hạt nhiễu", grain, 0, 0.05f, 0),       ITEM("aberration", "Viền màu", aberration, 0, 0.01f, 0),
    ITEM("letterbox", "Viền đen", letterbox, 0, 0.15f, 3),
    ITEM("autofocus", "Tự lấy nét", autofocus, 0, 1, 3),  ITEM("gi", "Ánh sáng hắt", gi, 0, 2, 2),
    ITEM("deband", "Khử dải màu", deband, 0, 1, 0),       ITEM("dehaze", "Khử mù", dehaze, 0, 1, 3),
    ITEM("lensdirt", "Bụi ống kính", lensDirt, 0, 1, 3),  ITEM("nightbright", "Đêm: sáng", nightBright, 0, 1, 2),
    ITEM("nightbloom", "Đêm: bloom", nightBloom, 0, 1, 3), ITEM("red", "Đỏ", red, -1, 1, 1),
    ITEM("green", "Xanh lá", green, -1, 1, 1),            ITEM("blue", "Xanh dương", blue, -1, 1, 1),
    ITEM("cas", "Nét CAS", cas, 0, 1, 0),
    ITEM("hdr", "HDR", hdr, 0, 1, 2),
    ITEM("halation", "Quầng phim", halation, 0, 1, 3),
    ITEM("bleach", "Bleach bypass", bleach, 0, 1, 1),
    ITEM("technicolor", "Technicolor", technicolor, 0, 1, 1),
    ITEM("skyboost", "Trời sâu màu", skyBoost, 0, 1, 3),
    ITEM("sunglow", "Nắng toả", sunGlow, 0, 1, 3),
    ITEM("agx", "Tone AgX", agx, 0, 1, 1),
};
#define ITEM_N ((int)(sizeof(kItems) / sizeof(kItems[0])))

static float *itemValue(int i) { return (float *)((char *)&gCfg + kItems[i].off); }
static NSString *iniPath(void) { return [docDir() stringByAppendingPathComponent:@"enb.ini"]; }
static NSDate *iniDate(void) {
    return [NSFileManager.defaultManager attributesOfItemAtPath:iniPath() error:nil].fileModificationDate;
}

// Đổi enbseries.ini của PC sang thông số ở đây. Chỉ lấy được vài mục cơ bản; shader .fx không chạy được.
static NSString *convertPC(NSString *text, int *count) {
    NSMutableString *out = [NSMutableString string];
    NSString *sec = @"";
    *count = 0;
    for (NSString *raw in [text componentsSeparatedByCharactersInSet:NSCharacterSet.newlineCharacterSet]) {
        NSString *line = [raw stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
        if ([line hasPrefix:@"["] && [line hasSuffix:@"]"]) { sec = line.lowercaseString; continue; }
        NSArray<NSString *> *kv = [line componentsSeparatedByString:@"="];
        if (kv.count != 2) continue;
        NSString *k = [kv[0] stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet].lowercaseString;
        NSString *val = [kv[1] stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet].lowercaseString;
        float v = val.floatValue;
        BOOL off = [val isEqualToString:@"false"];
        NSString *add = nil;
        if ([sec isEqualToString:@"[colorcorrection]"]) {
            if ([k isEqualToString:@"brightness"]) add = [NSString stringWithFormat:@"exposure=%f", v];
            else if ([k isEqualToString:@"gammacurve"] && v > 0.1f) add = [NSString stringWithFormat:@"gamma=%f", 1.0f / v];
        } else if ([sec isEqualToString:@"[bloom]"]) {
            if ([k isEqualToString:@"amountday"] || [k isEqualToString:@"amount"]) add = [NSString stringWithFormat:@"bloom=%f", v * 0.067f];
        } else if ([sec isEqualToString:@"[effect]"] && off) {
            if ([k isEqualToString:@"enablebloom"]) add = @"bloom=0";
            else if ([k isEqualToString:@"enableambientocclusion"]) add = @"ao=0";
            else if ([k isEqualToString:@"enablelens"]) add = @"flare=0";
            else if ([k isEqualToString:@"enablesunrays"]) add = @"rays=0";
            else if ([k isEqualToString:@"enabledepthoffield"]) add = @"autofocus=0";
        }
        if (add) { [out appendFormat:@"%@\n", add]; (*count)++; }
    }
    return out;
}

// File .fx / .fx.ini của PC: không chạy được shader DirectX, chỉ lấy các con số có tên quen thuộc.
static void takeFX(NSString *name, float v, NSMutableString *out, NSMutableSet *used, int *count) {
    NSString *n = name.lowercaseString;
    NSString *key = nil;
    float x = v;
    if ([n containsString:@"night"] || [n containsString:@"interior"]) return;     // chỉ lấy giá trị ban ngày
    if ([n hasPrefix:@"rain"] || [n containsString:@"lens"]) return;               // thông số của hiệu ứng mưa / ống kính riêng
    if ([n containsString:@"saturation"] && v >= 0 && v <= 2) key = @"saturation";
    else if ([n containsString:@"contrast"] && v >= 0.7f && v <= 1.5f) key = @"contrast";
    else if (([n containsString:@"exposure"] || [n containsString:@"brightness"]) && v >= 0.5f && v <= 1.8f) key = @"exposure";
    else if ([n containsString:@"gamma"] && v >= 0.65f && v <= 1.6f) { key = @"gamma"; x = 1.0f / v; }
    else if ([n containsString:@"sharp"] && v >= 0 && v <= 3) key = @"sharpen";
    else if ([n containsString:@"vignette"] && v >= 0 && v <= 1) key = @"vignette";
    else if ([n containsString:@"vibrance"] && v >= 0 && v <= 1) key = @"vibrance";
    else if ([n containsString:@"grain"] && v >= 0 && v <= 0.05f) key = @"grain";
    else if ([n containsString:@"bloom"] && ([n containsString:@"amount"] || [n containsString:@"intensity"]) && v >= 0 && v <= 5) {
        key = @"bloom"; x = v <= 0.3f ? v : v * 0.067f;     // số nhỏ là đã cùng thang với bản này
    }
    if (!key || [used containsObject:key]) return;
    [used addObject:key];
    [out appendFormat:@"%@=%f\n", key, x];
    (*count)++;
}
static NSString *convertFX(NSString *text, int *count) {
    NSMutableString *out = [NSMutableString string];
    NSMutableSet *used = [NSMutableSet set];
    *count = 0;
    // bỏ chú thích
    NSRegularExpression *com = [NSRegularExpression regularExpressionWithPattern:@"/\\*.*?\\*/|//[^\\n]*"
                                   options:NSRegularExpressionDotMatchesLineSeparators error:nil];
    text = [com stringByReplacingMatchesInString:text options:0 range:NSMakeRange(0, text.length) withTemplate:@""];
    // dạng trong file .fx:  float TenBien <string UIName="..."; ...> = {1.0};
    NSRegularExpression *decl = [NSRegularExpression regularExpressionWithPattern:
        @"\\b(?:float|int)\\s+(\\w+)\\s*(?:<([^>]*)>)?\\s*=\\s*\\{?\\s*(-?[0-9]*\\.?[0-9]+)" options:0 error:nil];
    NSRegularExpression *ui = [NSRegularExpression regularExpressionWithPattern:@"UIName\\s*=\\s*\"([^\"]*)\"" options:0 error:nil];
    for (NSTextCheckingResult *m in [decl matchesInString:text options:0 range:NSMakeRange(0, text.length)]) {
        NSString *name = [text substringWithRange:[m rangeAtIndex:1]];
        if ([m rangeAtIndex:2].location != NSNotFound) {
            NSString *note = [text substringWithRange:[m rangeAtIndex:2]];
            NSTextCheckingResult *u = [ui firstMatchInString:note options:0 range:NSMakeRange(0, note.length)];
            if (u) name = [note substringWithRange:[u rangeAtIndex:1]];
        }
        takeFX(name, [text substringWithRange:[m rangeAtIndex:3]].floatValue, out, used, count);
    }
    // dạng trong file .fx.ini:  Ten=1.0
    if ([text.lowercaseString containsString:@".fx]"]) {
        for (NSString *line in [text componentsSeparatedByCharactersInSet:NSCharacterSet.newlineCharacterSet]) {
            NSArray<NSString *> *kv = [line componentsSeparatedByString:@"="];
            if (kv.count == 2) takeFX(kv[0], kv[1].floatValue, out, used, count);
        }
    }
    return out;
}

@interface ENBMenu : NSObject <UIDocumentPickerDelegate>
@property (nonatomic, strong) UILabel *status;
@property (nonatomic, strong) UIButton *button;
@property (nonatomic, strong) UIView *panel;
@property (nonatomic, strong) UISwitch *power;
@property (nonatomic, strong) UILabel *info, *hint;
@property (nonatomic, strong) NSMutableArray<UIScrollView *> *pages;
@property (nonatomic, strong) NSMutableArray<UIButton *> *tabs;
@property (nonatomic, strong) NSMutableArray<UISlider *> *sliders;
@property (nonatomic, strong) NSMutableArray<UILabel *> *values;
@property (nonatomic, strong) NSDate *seen;     // ngày sửa enb.ini đã đọc
@end

@implementation ENBMenu

- (UIColor *)mint:(CGFloat)a { return [UIK(UIColor) colorWithRed:0.36 green:0.92 blue:0.76 alpha:a]; }

- (UILabel *)label:(NSString *)text frame:(CGRect)f {
    UILabel *l = [[UIK(UILabel) alloc] initWithFrame:f];
    l.text = text;
    l.textColor = [UIK(UIColor) whiteColor];
    l.font = [UIK(UIFont) systemFontOfSize:13];
    return l;
}

- (UIButton *)buttonTitle:(NSString *)title frame:(CGRect)f action:(SEL)sel {
    UIButton *b = [UIK(UIButton) buttonWithType:UIButtonTypeCustom];
    b.frame = f;
    [b setTitle:title forState:UIControlStateNormal];
    [b setTitleColor:[UIK(UIColor) whiteColor] forState:UIControlStateNormal];
    b.titleLabel.font = [UIK(UIFont) boldSystemFontOfSize:12];
    b.backgroundColor = [UIK(UIColor) colorWithWhite:1 alpha:0.08];
    b.layer.cornerRadius = 10;
    [b addTarget:self action:sel forControlEvents:UIControlEventTouchUpInside];
    return b;
}

// ảnh một màu cho thanh trượt; bar > 0 thì chỉ tô một vạch ở giữa (núm kéo)
- (UIImage *)image:(UIColor *)color size:(CGSize)sz bar:(CGFloat)bar {
    UIGraphicsImageRenderer *r = [[UIK(UIGraphicsImageRenderer) alloc] initWithSize:sz];
    return [r imageWithActions:^(UIGraphicsImageRendererContext *x) {
        [color setFill];
        [x fillRect:bar > 0 ? CGRectMake((sz.width - bar) / 2, 7, bar, sz.height - 14) : CGRectMake(0, 0, sz.width, sz.height)];
    }];
}

- (void)buildInWindow:(UIWindow *)win {
    CGFloat W = MIN(win.bounds.size.width - 16, 360), H = MIN(win.bounds.size.height - 16, 500);
    CGFloat railW = 68, bodyW = W - railW;
    self.button = [self buttonTitle:@"ENB" frame:CGRectMake(win.bounds.size.width - 48, 2, 44, 26) action:@selector(toggle)];
    self.button.alpha = 0.15;
    float bx = [NSUserDefaults.standardUserDefaults floatForKey:@"enbButtonX"];
    float by = [NSUserDefaults.standardUserDefaults floatForKey:@"enbButtonY"];
    if (bx > 0 && by > 0 && bx < win.bounds.size.width && by < win.bounds.size.height) self.button.center = CGPointMake(bx, by);
    [self.button addGestureRecognizer:[[UIK(UIPanGestureRecognizer) alloc] initWithTarget:self action:@selector(drag:)]];

    // ngăn kéo bên phải, chừa phần còn lại của màn hình để xem hình
    CGFloat x = MAX(8, win.bounds.size.width - W - MAX(8, win.safeAreaInsets.right));
    self.panel = [[UIK(UIView) alloc] initWithFrame:CGRectMake(x, (win.bounds.size.height - H) / 2, W, H)];
    self.panel.backgroundColor = [UIK(UIColor) colorWithRed:0.05 green:0.08 blue:0.13 alpha:0.9];
    self.panel.layer.cornerRadius = 22;
    self.panel.layer.borderWidth = 1;
    self.panel.layer.borderColor = [self mint:0.35].CGColor;
    self.panel.clipsToBounds = YES;
    self.panel.hidden = YES;

    self.info = [self label:@"ENB" frame:CGRectMake(14, 8, bodyW - 100, 22)];
    self.info.font = [UIK(UIFont) boldSystemFontOfSize:15];
    [self.panel addSubview:self.info];
    self.power = [[UIK(UISwitch) alloc] initWithFrame:CGRectMake(bodyW - 58, 8, 51, 31)];
    self.power.onTintColor = [self mint:0.8];
    [self.power addTarget:self action:@selector(powerChanged) forControlEvents:UIControlEventValueChanged];
    [self.panel addSubview:self.power];
    self.hint = [self label:@"" frame:CGRectMake(14, 30, bodyW - 80, 18)];
    self.hint.font = [UIK(UIFont) systemFontOfSize:11];
    self.hint.textColor = [self mint:1];
    [self.panel addSubview:self.hint];

    NSArray<NSString *> *tabNames = @[@"Nét", @"Màu", @"Sáng", @"Hiệu ứng", @"Bộ sẵn"];
    self.pages = [NSMutableArray array];
    self.tabs = [NSMutableArray array];
    CGFloat th = (H - 60) / 5;
    for (int t = 0; t < 5; t++) {
        UIButton *b = [self buttonTitle:tabNames[t] frame:CGRectMake(bodyW + 4, 8 + t * th, railW - 10, th - 4) action:@selector(tab:)];
        b.tag = t;
        [self.panel addSubview:b];
        [self.tabs addObject:b];
        UIScrollView *pg = [[UIK(UIScrollView) alloc] initWithFrame:CGRectMake(8, 54, bodyW - 10, H - 62)];
        [self.panel addSubview:pg];
        [self.pages addObject:pg];
    }
    // giữ để xem hình gốc
    UIButton *cmp = [self buttonTitle:@"So sánh" frame:CGRectMake(bodyW + 4, H - 46, railW - 10, 38) action:@selector(compareEnd)];
    [cmp addTarget:self action:@selector(compareStart) forControlEvents:UIControlEventTouchDown];
    [cmp addTarget:self action:@selector(compareEnd) forControlEvents:UIControlEventTouchUpOutside | UIControlEventTouchCancel];
    [self.panel addSubview:cmp];

    CGFloat rw = bodyW - 10;
    CGFloat rows[5] = {0};
    self.sliders = [NSMutableArray array];
    self.values = [NSMutableArray array];
    UIImage *fill = [self image:[self mint:0.28] size:CGSizeMake(8, 34) bar:0];
    UIImage *rest = [self image:[UIK(UIColor) colorWithWhite:1 alpha:0.06] size:CGSizeMake(8, 34) bar:0];
    UIImage *knob = [self image:[self mint:1] size:CGSizeMake(24, 34) bar:4];
    for (int i = 0; i < ITEM_N; i++) {
        int t = kItems[i].cat;
        CGFloat y = rows[t];
        rows[t] += 40;
        // cả hàng là thanh trượt: kéo vạch sáng sang trái / phải
        UISlider *s = [[UIK(UISlider) alloc] initWithFrame:CGRectMake(0, y, rw, 34)];
        s.minimumValue = kItems[i].lo;
        s.maximumValue = kItems[i].hi;
        s.tag = i;
        [s setMinimumTrackImage:fill forState:UIControlStateNormal];
        [s setMaximumTrackImage:rest forState:UIControlStateNormal];
        [s setThumbImage:knob forState:UIControlStateNormal];
        [s addTarget:self action:@selector(slide:) forControlEvents:UIControlEventValueChanged];
        [s addTarget:self action:@selector(save) forControlEvents:UIControlEventTouchUpInside | UIControlEventTouchUpOutside | UIControlEventTouchCancel];
        [self.pages[t] addSubview:s];
        [self.pages[t] addSubview:[self label:@(kItems[i].title) frame:CGRectMake(10, y, rw - 80, 34)]];
        UILabel *v = [self label:@"" frame:CGRectMake(rw - 62, y, 52, 34)];
        v.textAlignment = NSTextAlignmentRight;
        [self.pages[t] addSubview:v];
        [self.sliders addObject:s];
        [self.values addObject:v];
    }

    NSArray<NSString *> *names = @[@"Đẹp tự nhiên", @"Điện ảnh", @"Rực rỡ", @"Mưa lạnh", @"Giống PC", @"Kiểu QuantV"];
    for (int i = 0; i < 6; i++) {
        UIButton *b = [self buttonTitle:names[i] frame:CGRectMake(0, i * 40, rw, 34) action:@selector(preset:)];
        b.tag = i + 1;
        [self.pages[4] addSubview:b];
    }
    [self.pages[4] addSubview:[self buttonTitle:@"Nhập file PC" frame:CGRectMake(0, 248, rw / 2 - 3, 34) action:@selector(pickFile)]];
    [self.pages[4] addSubview:[self buttonTitle:@"Mặc định" frame:CGRectMake(rw / 2 + 3, 248, rw / 2 - 3, 34) action:@selector(reset)]];
    self.status = [self label:@"" frame:CGRectMake(4, 286, rw - 8, 22)];
    [self.pages[4] addSubview:self.status];
    rows[4] = 312;
    for (int t = 0; t < 5; t++) self.pages[t].contentSize = CGSizeMake(rw, rows[t]);
    [self tab:self.tabs[0]];
    [self refresh];
}

- (void)tab:(UIButton *)b {
    for (int t = 0; t < 5; t++) {
        BOOL on = t == b.tag;
        self.pages[t].hidden = !on;
        self.tabs[t].backgroundColor = on ? [self mint:0.9] : [UIK(UIColor) colorWithWhite:1 alpha:0.06];
        [self.tabs[t] setTitleColor:on ? [UIK(UIColor) blackColor] : [UIK(UIColor) whiteColor] forState:UIControlStateNormal];
    }
}
- (void)compareStart { gCfg.enable = 0; }
- (void)compareEnd { gCfg.enable = self.power.on ? 1 : 0; }
- (void)status_tick {
    static uint32_t last; static CFTimeInterval at;
    CFTimeInterval now = CACurrentMediaTime();
    double fps = at > 0 ? (gFrame - last) / (now - at) : 0;
    last = gFrame; at = now;
    self.info.text = [NSString stringWithFormat:@"ENB  %.0f FPS", fps];
    NSProcessInfoThermalState h = NSProcessInfo.processInfo.thermalState;
    self.hint.text = h >= NSProcessInfoThermalStateSerious ? @"Máy nóng, đã giảm hiệu ứng nặng" : @"Kéo vạch sáng để chỉnh";
}

- (NSString *)format:(int)i {
    return [NSString stringWithFormat:kItems[i].hi < 0.1f ? @"%.4f" : kItems[i].hi > 50 ? @"%.0f" : @"%.2f", *itemValue(i)];
}
- (void)refresh {
    self.power.on = gCfg.enable > 0.5f;
    for (int i = 0; i < (int)self.sliders.count; i++) {
        self.sliders[i].value = *itemValue(i);
        self.values[i].text = [self format:i];
    }
}
- (void)slide:(UISlider *)s {
    int i = (int)s.tag;
    *itemValue(i) = s.value;
    self.values[i].text = [self format:i];
}
- (void)save {
    NSMutableString *t = [NSMutableString stringWithFormat:@"enable=%d\nfov=%.1f\n", gCfg.enable > 0.5f, gFov];
    for (int i = 0; i < ITEM_N; i++) [t appendFormat:@"%s=%.4f\n", kItems[i].key, *itemValue(i)];
    if (gMapUserX) [t appendFormat:@"mapleft=%.4f\nmapright=%.4f\n", gCfg.mapL, gCfg.mapR];
    [t appendFormat:@"maptop=%.4f\n", gCfg.mapT];
    NSError *err = nil;
    if (![t writeToFile:iniPath() atomically:YES encoding:NSUTF8StringEncoding error:&err]) ENBLog(@"không lưu được enb.ini: %@", err);
    self.seen = iniDate();
}
- (void)powerChanged { gCfg.enable = self.power.on ? 1 : 0; [self save]; }
- (void)preset:(UIButton *)b {
    float on = gCfg.enable;
    gCfg = gDefault;
    applyPreset((int)b.tag);
    gCfg.enable = on;
    [self refresh];
    [self save];
}
- (void)reset {
    gCfg = gDefault;
    gFov = 55.0f;
    gMapUserX = NO;
    [self refresh];
    [self save];
}
- (void)pickFile {
    UIViewController *top = self.button.window.rootViewController;
    while (top.presentedViewController) top = top.presentedViewController;
    if (!top) { self.status.text = @"Game không mở được bảng chọn file"; return; }
    UIDocumentPickerViewController *picker =
        [[UIK(UIDocumentPickerViewController) alloc] initWithDocumentTypes:@[@"public.item"] inMode:UIDocumentPickerModeImport];
    picker.delegate = self;
    [top presentViewController:picker animated:YES completion:nil];
}
- (void)documentPicker:(UIDocumentPickerViewController *)picker didPickDocumentsAtURLs:(NSArray<NSURL *> *)urls {
    NSURL *url = urls.firstObject;
    NSNumber *size = nil;
    [url getResourceValue:&size forKey:NSURLFileSizeKey error:nil];
    NSData *data = url && size.unsignedLongLongValue < 2 * 1024 * 1024 ? [NSData dataWithContentsOfURL:url] : nil;
    NSString *text = data ? [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding] : nil;
    if (!text && data) text = [[NSString alloc] initWithData:data encoding:NSISOLatin1StringEncoding];
    if (!text) { self.status.text = @"Không đọc được file"; return; }

    int n = 0;
    NSString *low = text.lowercaseString;
    NSString *ext = url.pathExtension.lowercaseString;
    if ([ext isEqualToString:@"fx"] || [ext isEqualToString:@"fxh"] || [low containsString:@".fx]"]) {
        text = convertFX(text, &n);
    } else if ([low containsString:@"[colorcorrection]"] || [low containsString:@"[effect]"] || [low containsString:@"[bloom]"]) {
        text = convertPC(text, &n);
    } else {
        for (NSString *line in [low componentsSeparatedByCharactersInSet:NSCharacterSet.newlineCharacterSet]) {
            NSString *k = [[line componentsSeparatedByString:@"="].firstObject stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
            if (![line containsString:@"="]) continue;
            if ([k isEqualToString:@"preset"] || [k isEqualToString:@"enable"]) n++;
            for (int i = 0; i < ITEM_N; i++) if ([k isEqualToString:@(kItems[i].key)]) n++;
        }
    }
    if (n == 0) { self.status.text = @"File không có thông số dùng được"; return; }
    applyText(text);
    [self refresh];
    [self save];
    self.status.text = [NSString stringWithFormat:@"Đã nhập %d thông số", n];
}
- (void)toggle {
    self.panel.hidden = !self.panel.hidden;
    self.button.alpha = self.panel.hidden ? 0.12 : 0.9;
    [self refresh];
}
- (void)drag:(UIPanGestureRecognizer *)g {
    CGPoint d = [g translationInView:self.button.superview];
    self.button.center = CGPointMake(self.button.center.x + d.x, self.button.center.y + d.y);
    [g setTranslation:CGPointMake(0, 0) inView:self.button.superview];
    if (g.state == UIGestureRecognizerStateEnded) {
        [NSUserDefaults.standardUserDefaults setFloat:self.button.center.x forKey:@"enbButtonX"];
        [NSUserDefaults.standardUserDefaults setFloat:self.button.center.y forKey:@"enbButtonY"];
    }
}

// mỗi giây: gắn menu vào cửa sổ game và đọc lại enb.ini nếu vừa được sửa bên ngoài
- (void)tick {
    NSDate *date = iniDate();
    if (date && ![date isEqualToDate:self.seen]) {
        self.seen = date;
        reloadConfig();
        if (!self.panel.hidden) [self refresh];
    }
    if (self.panel && !self.panel.hidden) [self status_tick];
    UIWindow *win = nil;
    for (UIScene *s in ((UIApplication *)[UIK(UIApplication) sharedApplication]).connectedScenes) {
        if (![s isKindOfClass:UIK(UIWindowScene)]) continue;
        for (UIWindow *w in ((UIWindowScene *)s).windows) if (w.isKeyWindow) win = w;
    }
    if (!win) win = ((UIApplication *)[UIK(UIApplication) sharedApplication]).windows.firstObject;
    if (!win) return;
    if (!self.button) [self buildInWindow:win];
    if (self.button.superview != win) { [win addSubview:self.panel]; [win addSubview:self.button]; }
    [win bringSubviewToFront:self.panel];
    [win bringSubviewToFront:self.button];
}
@end

static ENBMenu *gMenu;
static void startMenu(void) {
    if (gMenu || !gHooked) return;
    gMenu = [ENBMenu new];
    gMenu.seen = iniDate();
    [NSTimer scheduledTimerWithTimeInterval:1.0 repeats:YES block:^(NSTimer *t) { [gMenu tick]; }];
}

__attribute__((constructor)) static void enb_init(void) {
    Class l = [CAMetalLayer class];
    swizzle(l, @selector(setFramebufferOnly:), (IMP)h_setFBO, (IMP *)&o_setFBO);
    swizzle(l, @selector(nextDrawable), (IMP)h_next, (IMP *)&o_next);
    // cài sau RainFX (1.5 giây) và trước SSR (3 giây): chỉnh màu sau phản chiếu, trước giọt mưa
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 9 * NSEC_PER_SEC / 4), dispatch_get_main_queue(), ^{ install(); startMenu(); });
}
