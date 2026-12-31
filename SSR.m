// SSR.m v19: xe gần in nét, dính chân lốp; cảnh xa lấm tấm hạt đá, kéo vệt dọc.
// SSR.m v18: debug=4..7 xem màu, debug=8..11 xem kênh alpha của 4 ảnh G-buffer (để tìm mặt nạ vũng của game).
// SSR.m v17: tạnh mưa vũng vẫn in xe, cây, nhà lâu hơn (ssr.ini: drytime=giây, mặc định 600); nhận thêm vũng sáng của game (gamepuddle=0 để tắt).
// SSR.m v16: vũng neo theo toạ độ thế giới (không mất khi xe chạy vào); phản chiếu xe sát vũng; đang mưa in nhà, cây, xe NPC trên cả mặt đường ướt, kể cả ban đêm.
// SSR.m v15: hết nhận bóng cây thành vũng nước lúc trời khô (vũng chỉ có khi đường còn ướt; ssr.ini drypuddle=1 để như cũ).
// SSR.m v14: khóa chặt vùng gầm/cản sau xe, chặn SSR đè lên bóng tối mặt đường và tia va chạm gần.
// SSR.m v13: bỏ mảng đen dưới gầm bằng hộp xe thật từ ScriptHookV; khung mini map sát bản đồ.
// SSR.m v12: không in phản chiếu vào vùng gầm xe.
// SSR.m v11: vũng nước mưa in được nhà cửa, cây cối ở xa (ssr.ini: city=0..2, mặc định 1).
// SSR.m v10: tăng độ rõ phản chiếu xe khi mưa, giữ lọc chống đốm màu lúc khô; sửa mảng đen dưới gầm xe (bóng gầm không còn bị tính là vũng, bỏ phần đoán gầm).
// SSR.m v8: đang mưa thì cả mặt đường ướt in màu sơn xe ở gần (đọc thời tiết thật qua ScriptHookV),
// tạnh rồi đường khô dần khoảng 90 giây, sau đó chỉ còn vũng. ssr.ini: car=0..2 chỉnh độ rõ sơn xe.
// SSR.m v7: ưu tiên phản chiếu màu sơn xe trong vũng, giữ hiệu ứng khi mưa tạnh.
// v7: nới bộ lọc sơn trung tính (đen/trắng/bạc), tăng vùng nhận xe gần và giảm ngưỡng mặt nạ vũng vừa phải.
// Không phản chiếu mặt đường khô/nhám. rain=auto: dò vùng vũng trực tiếp từ ảnh, không tắt khi mưa ngừng.
// Build: -fobjc-arc, framework Foundation UIKit Metal QuartzCore
// Chỉnh lúc đang chơi: Documents/ssr.ini (mỗi dòng key=value), xem hàm reloadConfig.
// debug=1 xem depth, debug=2 xem pháp tuyến, debug=3 xem mặt nạ (xanh lá = đường, đỏ = sơn, xanh dương = vũng).

#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <objc/runtime.h>
#import <os/lock.h>
#include <dlfcn.h>
#include <string.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>

#define SSR_ASSUME_REVERSED_Z 1
#define SSR_MIN_SCENE_DRAWS   40     // pass có ít nhất chừng này draw mới coi là cảnh 3D chính
#define SSR_MAX_CAND          16
#define SSR_KEEP_FRAMES       6      // giữ depth cũ vài frame khi game không vẽ lại cảnh

// Phải khớp 100% với struct Params trong shader (toàn scalar 4 byte).
typedef struct {
    float nearZ, farZ, tanHalfFovY, aspect;
    uint32_t reversedZ, steps, debug;
    float vpW, vpH;                  // vùng depth thật sự được vẽ (pixel)
    float intensity, roadMax, puddleMax, puddleAmount, darken, rough, blur, streak, paintMax, thickness, rain;
    float mapL, mapR, mapT;          // khung mini map (uv), kéo xuống tới đáy màn hình
    float carRefl;                   // độ rõ của sơn xe in xuống vũng nước (0 = tắt phần thêm)
    float cityRefl;                  // độ rõ nhà cửa/cây cối trong vũng (0 = tắt)
    float worldPuddle;               // 1 = vũng cố định theo toạ độ game (cần ScriptHookV), 0 = dò từ ảnh như cũ
    float dryPuddle;                 // 1 = vẫn dò vũng khi đường khô (dễ nhầm bóng cây)
    float pwet;                      // nước còn đọng trong vũng, khô chậm hơn mặt đường
    float gamePuddle;                // 1 = nhận thêm mảng nước sáng mà game đang vẽ
} SSRParams;

static SSRParams gCfg = {
    .nearZ = 0.1f, .farZ = 1000.0f,
    .intensity = 1.60f,
    .roadMax = 0.28f,                // trần phản chiếu của đường nhám
    .puddleMax = 0.30f,              // trần phản chiếu trong vũng
    .puddleAmount = 0.34f,
    .darken = 0.06f,
    .rough = 0.58f,                   // 0 = bóng, 1 = rất nhám
    .blur = 0.75f,
    .streak = 1.55f,
    .paintMax = 0.30f,
    .thickness = 0.25f,
    .mapL = 0.0f, .mapR = 0.0f, .mapT = 1.0f,
    .carRefl = 1.05f,
    .cityRefl = 1.0f,
    .worldPuddle = 1.0f,
    .gamePuddle = 1.0f,
};
static float gDryTime = 600.0f, gPud;   // thời gian vũng khô hẳn (giây), mức nước còn trong vũng
static float    gFov = 55.0f;
static uint32_t gSteps = 24;

#define SSR_MSL(...) @#__VA_ARGS__

static NSString *shaderSource(void) {
    return [@"#include <metal_stdlib>\nusing namespace metal;\n" stringByAppendingString:SSR_MSL(
    struct Params {
        float nearZ; float farZ; float tanHalfFovY; float aspect;
        uint reversedZ; uint steps; uint debug;
        float vpW; float vpH;
        float intensity; float roadMax; float puddleMax; float puddleAmount; float darken; float rough; float blur; float streak; float paintMax; float thickness; float rain;
        float mapL; float mapR; float mapT; float carRefl; float cityRefl; float worldPuddle; float dryPuddle; float pwet; float gamePuddle;
    };
    constexpr sampler smp(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
    struct Box { float4 r0; float4 r1; float4 r2; float4 bmin; float4 bmax; };
    struct Cars { float4 cam; float4 sea; float4 wx; float4 wy; Box box[8]; };
    // x = mặt đường nằm đúng dưới gầm xe, y = điểm thuộc thân xe (nắp capo, nóc: không được coi là đường)
    float2 carMask(float3 W, constant Cars &car) {
        int n = min(int(car.cam.w), 8);
        float4 P1 = float4(W, 1.0f);
        float2 m = float2(0.0f);
        for (int i = 0; i < n; ++i) {
            float3 q3 = float3(dot(car.box[i].r0, P1), dot(car.box[i].r1, P1), dot(car.box[i].r2, P1));
            float2 mid = (car.box[i].bmin.xy + car.box[i].bmax.xy) * 0.5f;
            float2 ext = (car.box[i].bmax.xy - car.box[i].bmin.xy) * 0.5f;
            float2 away = max(abs(q3.xy - mid) - ext * 0.72f, float2(0.0f));
            float inside = 1.0f - smoothstep(0.00f, 0.20f, length(away));
            float h = q3.z - car.box[i].bmin.z;
            float body = smoothstep(0.25f, 0.45f, h) * (1.0f - smoothstep(car.box[i].bmax.z - car.box[i].bmin.z + 0.20f, car.box[i].bmax.z - car.box[i].bmin.z + 0.40f, h));
            m = max(m, float2(inside * (1.0f - body), inside * body));
        }
        return m;
    }

    float cellHash(int2 c) {
        uint h = uint(c.x) * 374761393u + uint(c.y) * 668265263u;
        h = (h ^ (h >> 13)) * 1274126177u;
        return float((h ^ (h >> 16)) & 0xFFFFu) / 65535.0f;
    }
    float valueNoise(float2 x) {
        int2 c = int2(floor(x));
        float2 f = fract(x);
        f = f * f * (3.0f - 2.0f * f);
        return mix(mix(cellHash(c), cellHash(c + int2(1, 0)), f.x), mix(cellHash(c + int2(0, 1)), cellHash(c + int2(1, 1)), f.x), f.y);
    }

    float luma(float3 c) { return dot(c, float3(0.299f, 0.587f, 0.114f)); }

    float linDepth(float z, constant Params &p) {
        float zz = (p.reversedZ != 0u) ? (1.0f - z) : z;
        return (p.nearZ * p.farZ) / max(p.farZ - zz * (p.farZ - p.nearZ), 1e-5f);
    }
    bool isSky(float z, constant Params &p) {
        return (p.reversedZ != 0u) ? (z <= 1e-6f) : (z >= 0.999999f);
    }
    float rawRead(depth2d<float, access::read> d, float2 uv, constant Params &p) {
        float2 vp = float2(p.vpW, p.vpH);
        return d.read(uint2(clamp(uv * vp, float2(0.0f), vp - 1.0f)));
    }
    // Game ghi đè depth trong ô chữ nhật quanh mini map, làm hiệu ứng dùng depth lộ thành khung.
    // Trong ô đó lấy depth nội suy từ hai bên ngoài ô cùng hàng (mặt đường phẳng thì nội suy đúng).
    // Số đo theo chiều cao chuẩn 1290: ô của game là x 182..790, y từ 1012 trở xuống.
    float rawDepth(depth2d<float, access::read> d, float2 uv, constant Params &p) {
        float wide = 1290.0f * p.vpW / p.vpH;
        float2 at = float2(uv.x * wide, uv.y * 1290.0f);
        if (at.y > 1006.0f && at.x > 172.0f && at.x < 800.0f) {
            // mặt đường là mặt phẳng nên depth thô biến đổi đều theo chiều dọc: kéo tiếp từ 2 điểm ngay trên ô
            float za = rawRead(d, float2(uv.x, 940.0f / 1290.0f), p);
            float zb = rawRead(d, float2(uv.x, 1000.0f / 1290.0f), p);
            float step = (p.reversedZ != 0u) ? max(zb - za, 0.0f) : min(zb - za, 0.0f);
            if (fabs(step) > 0.25f * fabs((p.reversedZ != 0u) ? zb : 1.0f - zb)) step = 0.0f;   // mép vật thể: giữ nguyên độ sâu
            float vert = clamp(zb + step * (at.y - 1000.0f) / 60.0f, 0.0f, 1.0f);
            float zl = rawRead(d, float2(166.0f / wide, uv.y), p);
            float zr = rawRead(d, float2(808.0f / wide, uv.y), p);
            float horz = mix(zl, zr, saturate((at.x - 166.0f) / 642.0f));
            float raw = rawRead(d, uv, p);
            // lấy trung vị: depth thật còn tốt thì giữ (không lộ mép ô), bị HUD ghi đè thì dùng số ước lượng
            return max(min(raw, vert), min(max(raw, vert), horz));
        }
        return rawRead(d, uv, p);
    }
    float3 viewPos(float2 uv, float L, constant Params &p) {
        float2 n = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
        return float3(n.x * p.tanHalfFovY * p.aspect * L, n.y * p.tanHalfFovY * L, -L);
    }
    float3 posAt(depth2d<float, access::read> d, float2 uv, constant Params &p) {
        return viewPos(uv, linDepth(rawDepth(d, uv, p), p), p);
    }
    float2 project(float3 q, constant Params &p) {
        float L = -q.z;
        float2 n = float2(q.x / (L * p.tanHalfFovY * p.aspect), q.y / (L * p.tanHalfFovY));
        return float2(n.x * 0.5f + 0.5f, 0.5f - n.y * 0.5f);
    }

// vùng mini map: 1 ở trong, nhạt dần ra ngoài để không thấy mép
float mapFade(float2 uv, constant Params &p) {
    return 0.0f;   // không chừa vùng nào: khỏi lộ khung chữ nhật, kể cả khi file .ini cũ còn mapleft/mapright
}

    kernel void ssr(texture2d<float, access::sample> src  [[texture(0)]],
                    depth2d<float, access::read>    dep  [[texture(1)]],
                    texture2d<float, access::write> dst  [[texture(2)]],
                    constant Params &p                   [[buffer(0)]],
                    constant Cars &car                   [[buffer(1)]],
                    uint2 gid                            [[thread_position_in_grid]])
    {
        if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
        float2 size = float2(src.get_width(), src.get_height());
        float2 uv = (float2(gid) + 0.5f) / size;
        float z0 = rawDepth(dep, uv, p);
        if (isSky(z0, p)) return;
        float L0 = linDepth(z0, p);
        if (p.debug == 1u) { dst.write(float4(float3(fract(L0 * 0.1f)), 1.0f), gid); return; }
        // Early color rejection: avoid four depth/normal samples on genuinely dark, dry pixels.
        float4 baseSample = src.read(gid);
        half3 base = half3(baseSample.rgb);
        half lum = half(dot(base, half3(0.299h, 0.587h, 0.114h)));
        float wetness = max(max(saturate(p.rain), saturate(p.pwet)), saturate(p.dryPuddle));
        half baseMax = max(base.r, max(base.g, base.b));
        half baseMin = min(base.r, min(base.g, base.b));
        half sat = (baseMax - baseMin) / max(baseMax, half(1e-3f));
        if (p.debug == 0u && float(lum) < mix(0.12f, 0.005f, smoothstep(0.01f, 0.25f, wetness))) return;

        float3 P = viewPos(uv, L0, p);

        float2 vp = float2(p.vpW, p.vpH);
        float2 e = max(1.0f, floor(vp.y / 270.0f)) / vp;
        float3 r = posAt(dep, uv + float2(e.x, 0.0f), p) - P;
        float3 l = P - posAt(dep, uv - float2(e.x, 0.0f), p);
        float3 d = posAt(dep, uv + float2(0.0f, e.y), p) - P;
        float3 u = P - posAt(dep, uv - float2(0.0f, e.y), p);
        float3 dx = (abs(r.z) < abs(l.z)) ? r : l;
        float3 dy = (abs(d.z) < abs(u.z)) ? d : u;
        float3 N = cross(dy, dx);
        float nl = length(N);
        if (nl < 1e-10f) return;
        N /= nl;
        float3 V = normalize(P);
        if (dot(N, V) > 0.0f) N = -N;
        if (p.debug == 2u) { dst.write(float4(N * 0.5f + 0.5f, 1.0f), gid); return; }

        // base/lum/sat were loaded before posAt() for the early-out above.
        float lumF = float(lum);
        float satF = float(sat);
        float flatK = smoothstep(0.72f, 0.90f, N.y);
        if (satF > 0.30f && lumF < 0.40f && flatK > 0.5f) {
            float side = max(linDepth(rawDepth(dep, float2(0.12f, uv.y), p), p), linDepth(rawDepth(dep, float2(0.88f, uv.y), p), p));
            float ground = 1.0f - smoothstep(0.03f, 0.10f, (side - L0) / side);          // nóc xe gần hơn đường hai bên: bỏ
            satF *= mix(1.0f, smoothstep(0.15f, 0.40f, lumF), ground);
        }
        float road = flatK * (1.0f - smoothstep(0.30f, 0.55f, satF)) * (1.0f - smoothstep(0.55f, 0.80f, lumF))
                   * (1.0f - smoothstep(35.0f, 80.0f, L0));
        float paint = (1.0f - flatK) * smoothstep(-0.2f, 0.1f, N.y) * (1.0f - smoothstep(16.0f, 32.0f, L0))
                    * smoothstep(0.02f, 0.10f, satF + lumF) * step(0.001f, p.paintMax);
        float wetRoad = flatK * (1.0f - smoothstep(0.85f, 0.97f, lumF)) * (1.0f - smoothstep(45.0f, 90.0f, L0));
        road = mix(road, max(road, wetRoad), smoothstep(0.02f, 0.30f, p.rain));
        float cover = 0.0f;
        if (car.cam.w > 0.5f) {
            float zz = (p.reversedZ != 0u) ? (1.0f - z0) : z0;
            float Lc = (car.cam.y * car.cam.z) / max(car.cam.z - zz * (car.cam.z - car.cam.y), 1e-5f);
            float2 nd = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
            float2 cm = carMask(float3(nd.x * car.cam.x * p.aspect * Lc, nd.y * car.cam.x * Lc, -Lc), car);
            cover = cm.x;
            road *= 1.0f - cm.y;
        }
        float keep = 1.0f - mapFade(uv, p);
        road *= keep;
        float2 hudAt = float2(uv.x * (size.x / size.y), uv.y) * 1290.0f;
        if (hudAt.x > 250.0f && hudAt.x < 575.0f && hudAt.y > 1060.0f) road = 0.0f;   // không phản chiếu đè lên bản đồ
        paint *= keep;
        // quanh ô depth bị HUD ghi đè: phản chiếu mờ dần về 0, không để lộ mép ô
        float2 boxOut = max(max(float2(172.0f, 1006.0f) - hudAt, hudAt - float2(800.0f, 1290.0f)), float2(0.0f));
        float boxFade = smoothstep(0.0f, 90.0f, length(boxOut));
        road *= mix(0.65f, 1.0f, boxFade);      // quanh bản đồ chỉ giảm nhẹ: không để lại ô trống phản chiếu
        paint *= mix(0.65f, 1.0f, boxFade);
        // mặt biển (cao độ 0) không phải đường: sóng làm nhận diện vũng đổi liên tục => nhấp nháy khi mưa
        if (dot(car.sea.xyz, car.sea.xyz) > 0.5f) {
            float wz = car.sea.w + dot(car.sea.xyz, P);
            float land = smoothstep(0.9f, 1.6f, abs(wz));
            road *= land;
            paint *= land;
        }
        if (road + paint < 0.01f) return;
        if (road < 0.01f && p.debug != 3u) return;   // không phải mặt đường thì khỏi lấy mẫu ảnh
        float top = float(src.get_num_mip_levels() - 1u);

        // hạt đường: chỗ trũng đọng màng nước (phản chiếu), đầu đá nhô lên thì lì
        float2 tx = max(1.0f, size.y / 720.0f) / size;
        float avg = luma(src.sample(smp, uv, level(min(3.0f, top))).rgb);
        float grain = (lumF - avg) / (avg + 0.05f);
        float film = 1.0f - smoothstep(-0.06f, 0.10f, grain);
        float2 grad = float2(
            luma(src.sample(smp, uv + float2(tx.x, 0.0f), level(0.0f)).rgb) - luma(src.sample(smp, uv - float2(tx.x, 0.0f), level(0.0f)).rgb),
            luma(src.sample(smp, uv + float2(0.0f, tx.y), level(0.0f)).rgb) - luma(src.sample(smp, uv - float2(0.0f, tx.y), level(0.0f)).rgb));
        grad = clamp(grad / (avg + 0.08f), float2(-1.0f), float2(1.0f));

        float wide = luma(src.sample(smp, uv, level(min(4.0f, top))).rgb);
        float wider = luma(src.sample(smp, uv, level(min(7.0f, top))).rgb);
        float dark = (wider - wide) / (wider + 0.03f);
        // Nhận diện vũng chặt hơn: mặt đường dốc/loang màu dễ tạo chênh lệch mip
        // giống vũng giả. Chỉ giữ vùng có tín hiệu tối tương đối liên tục xung quanh.
        float puddleSeed = smoothstep(0.09f, 0.42f, dark + (p.puddleAmount - 0.35f) * 0.55f);
        float2 po = float2(max(3.0f, size.y * 0.007f)) / size;
        float neighborCount = 0.0f;
        const float2 puddleDirs[4] = { float2(-1.0f, 0.0f), float2(1.0f, 0.0f),
                                       float2(0.0f, -1.0f), float2(0.0f, 1.0f) };
        for (int pi = 0; pi < 4 && puddleSeed > 0.0f && p.worldPuddle < 0.5f; ++pi) {
            float2 puv = clamp(uv + puddleDirs[pi] * po, float2(0.002f), float2(0.998f));
            float pn = luma(src.sample(smp, puv, level(min(4.0f, top))).rgb);
            float pw = luma(src.sample(smp, puv, level(min(7.0f, top))).rgb);
            float pd = (pw - pn) / (pw + 0.03f);
            neighborCount += step(0.10f, pd);
        }
        float puddleCoherence = smoothstep(0.5f, 2.0f, neighborCount);
        float puddle = puddleSeed * puddleCoherence;
        // Bóng cây / bóng nhà cũng là mảng tối y như vũng, nhìn ảnh không phân biệt được. Đường khô thì không có vũng.
        bool hasWorld = dot(car.sea.xyz, car.sea.xyz) > 0.5f;
        if (p.worldPuddle > 0.5f) puddle = 0.0f;          // không đoán vũng theo mảng tối nữa: bóng cây, bóng nhà không thành vũng
        if (hasWorld && p.worldPuddle > 0.5f) {
            float2 w = float2(car.wx.w + dot(car.wx.xyz, P), car.wy.w + dot(car.wy.xyz, P));
            float n = valueNoise(w / 4.5f) * 0.70f + valueNoise(w / 1.6f) * 0.30f;
            puddle = smoothstep(0.62f - p.puddleAmount * 0.40f, 0.74f - p.puddleAmount * 0.40f, n);
        }
        float soak = smoothstep(0.02f, 0.30f, max(p.rain, p.pwet));
        // Vũng của game nằm ở chỗ khác vũng tự sinh: nhận thêm mảng sáng, mịn hơn mặt đường quanh nó (bóng cây thì tối nên không dính).
        if (p.gamePuddle > 0.5f && soak > 0.0f && flatK > 0.5f) {
            float around = luma(src.sample(smp, uv, level(min(8.0f, top))).rgb);
            float shine = smoothstep(0.04f, 0.24f, (wide - around) / (around + 0.03f));
            float smoothK = 1.0f - smoothstep(0.08f, 0.25f, fabs(lumF - wide) / (wide + 0.05f));
            float notPaint = (1.0f - smoothstep(0.65f, 0.80f, lumF)) * (1.0f - smoothstep(0.30f, 0.50f, satF));
            puddle = max(puddle, shine * smoothK * notPaint);

            // Dưới gầm xe, bóng tối có thể che mất tín hiệu sáng của vũng game.
            // Lấy mẫu lân cận để duy trì mặt nạ vũng liên tục khi xe đi qua.
            if (cover > 0.0f) {
                float2 puddleStep = float2(max(3.0f, size.y * 0.007f)) / size;
                const float2 gamePuddleDirs[4] = {
                    float2(-1.0f, 0.0f), float2(1.0f, 0.0f),
                    float2(0.0f, -1.0f), float2(0.0f, 1.0f)
                };
                float nearbyGamePuddle = 0.0f;
                for (int gi = 0; gi < 4; ++gi) {
                    float2 guv = clamp(uv + gamePuddleDirs[gi] * puddleStep,
                                      float2(0.002f), float2(0.998f));
                    float3 gc = src.sample(smp, guv, level(min(8.0f, top))).rgb;
                    float gl = luma(gc);
                    float gs = (max(gc.r, max(gc.g, gc.b)) - min(gc.r, min(gc.g, gc.b))) / (max(gc.r, max(gc.g, gc.b)) + 0.02f);
                    float gshine = smoothstep(0.04f, 0.24f, (wide - gl) / (gl + 0.03f));
                    float gsmooth = 1.0f - smoothstep(0.08f, 0.25f, fabs(gl - wide) / (wide + 0.05f));
                    float gnotPaint = (1.0f - smoothstep(0.65f, 0.80f, gl)) *
                                      (1.0f - smoothstep(0.30f, 0.50f, gs));
                    nearbyGamePuddle = max(nearbyGamePuddle, gshine * gsmooth * gnotPaint);
                }
                // Mẫu xa hơn vượt qua mép thân xe: khôi phục tín hiệu vũng ở ngoài gầm,
                // rồi nối mặt nạ qua vùng depth bị xe che khuất.
                float2 farStep = float2(max(24.0f, size.y * 0.055f)) / size;
                for (int gi = 0; gi < 4; ++gi) {
                    float2 guv = clamp(uv + gamePuddleDirs[gi] * farStep,
                                      float2(0.002f), float2(0.998f));
                    float3 gc = src.sample(smp, guv, level(min(8.0f, top))).rgb;
                    float gl = luma(gc);
                    float gw = luma(src.sample(smp, guv, level(min(4.0f, top))).rgb);
                    float gs = (max(gc.r, max(gc.g, gc.b)) - min(gc.r, min(gc.g, gc.b))) / (max(gc.r, max(gc.g, gc.b)) + 0.02f);
                    float gshine = smoothstep(0.04f, 0.24f, (gw - gl) / (gl + 0.03f));
                    float gsmooth = 1.0f - smoothstep(0.08f, 0.25f, fabs(gl - gw) / (gw + 0.05f));
                    float gnotPaint = (1.0f - smoothstep(0.65f, 0.80f, gl)) *
                                      (1.0f - smoothstep(0.30f, 0.50f, gs));
                    nearbyGamePuddle = max(nearbyGamePuddle, gshine * gsmooth * gnotPaint);
                }
                puddle = max(puddle, nearbyGamePuddle * smoothstep(0.0f, 0.75f, cover));
            }
        }
        puddle *= max(soak, saturate(p.dryPuddle));
        if (p.debug == 3u) { dst.write(float4(paint, road * (1.0f - puddle), road * puddle, 1.0f), gid); return; }
        bool onRoad = road > paint;
        float wet = saturate(p.rain) * min(p.carRefl, 1.5f);                 // Khi đang mưa: cho phép phản chiếu trên mặt đường ướt, không cần có vũng.
        // Khi tạnh mưa: wet = 0; puddleMask vẫn hoạt động nếu vũng nước còn nhìn thấy.
        float puddleMask = smoothstep(0.40f, 0.72f, puddle);
        // Màng nước khi mưa làm phản chiếu vật gần gọn và rõ hơn; vũng thật vẫn giữ độ bóng riêng.
        float rough = p.rough * (1.0f - 0.18f * puddleMask);
        rough *= 1.0f - 0.28f * saturate(p.rain) * min(p.carRefl, 1.0f);

        if (road < 0.01f || (puddleMask < 0.001f && wet < 0.001f)) return;   // Chỉ bỏ qua khi không mưa và cũng không còn vũng.

        float3 upDir = hasWorld ? normalize(car.sea.xyz) : float3(0.0f, 1.0f, 0.0f);
        float3 waterN = normalize(mix(N, upDir, 0.94f));
        float3 R = reflect(V, waterN);
        float3 O = P + waterN * (0.015f + 0.004f * L0);
        float maxLen = onRoad ? 60.0f : 20.0f;
        if (R.z > 0.0f) maxLen = min(maxLen, (-O.z - p.nearZ * 2.0f) / max(R.z, 1e-4f));
        if (maxLen <= 0.05f) return;
        float3 E = O + R * maxLen;
        float2 a = project(O, p);
        float2 b = project(E, p);
        float2 ab = b - a;
        float sMax = 1.0f;
        if (ab.x > 1e-6f) sMax = min(sMax, (1.0f - a.x) / ab.x);
        if (ab.x < -1e-6f) sMax = min(sMax, -a.x / ab.x);
        if (ab.y > 1e-6f) sMax = min(sMax, (1.0f - a.y) / ab.y);
        if (ab.y < -1e-6f) sMax = min(sMax, -a.y / ab.y);
        sMax = max(sMax, 0.0f);
        float k0 = 1.0f / -O.z;
        float k1 = 1.0f / -E.z;

        float jit = fract(52.9829189f * fract(dot(float2(gid), float2(0.06711056f, 0.00583715f))));
        float jit2 = fract(sin(dot(float2(gid), float2(12.9898f, 78.233f))) * 43758.5453f);
        float prevS = 0.0f;
        float prevL = -O.z;
        float2 hitUV = float2(0.0f);
        float conf = 0.0f;
        float hitL = 0.0f;
        for (uint i = 0u; i < p.steps; ++i) {
            float f = (float(i) + 0.5f + jit * 0.5f) / float(p.steps);
            float s = sMax * f * (0.35f + 0.65f * f);
            float L = 1.0f / mix(k0, k1, s);
            float2 q = a + ab * s;
            float z = rawDepth(dep, q, p);
            float diff = L - linDepth(z, p);
            float thick = max(max(p.thickness, 0.55f * saturate(wet + puddleMask)) * (1.0f + 0.08f * L), abs(L - prevL) * 1.2f);
            if (!isSky(z, p) && diff > 0.0f && diff < thick) {
                float lo = prevS;
                float hi = s;
                for (int j = 0; j < 5; ++j) {
                    float m = 0.5f * (lo + hi);
                    if (1.0f / mix(k0, k1, m) > linDepth(rawDepth(dep, a + ab * m, p), p)) hi = m; else lo = m;
                }
                hitUV = a + ab * hi;
                hitL = 1.0f / mix(k0, k1, hi);
                float fd = abs(hitL - linDepth(rawDepth(dep, hitUV, p), p));
                conf = 1.0f - smoothstep(thick * 0.6f, thick * 1.5f, fd);
                if (conf > 0.01f) break;
            }
            prevS = s;
            prevL = L;
        }

        float travel = 20.0f;
        if (conf > 0.0f) {
            float2 edge = smoothstep(float2(0.0f), float2(0.08f), hitUV) * smoothstep(float2(0.0f), float2(0.08f), 1.0f - hitUV);
            conf *= edge.x * edge.y;
            travel = length(viewPos(hitUV, hitL, p) - P);

            // Loại va chạm quá gần: không phản chiếu lốp và ống xả.
            // SSR không có Material-ID: không được loại sơn đen/trắng/bạc chỉ vì ít bão hoà.
            // Dùng bộ lọc mềm: màu có sắc độ được ưu tiên, màu trung tính vẫn được giữ lại.
            half3 target = half3(src.sample(smp, hitUV, level(0.0f)).rgb);
            float tMax = float(max(target.r, max(target.g, max(target.b, half(0.0f)))));
            float tMin = float(min(target.r, min(target.g, target.b)));
            float targetSat = (tMax - tMin) / max(tMax, 1e-3f);
            float targetLum = luma(float3(target));
            float chromaWeight = mix(0.75f, 0.20f, smoothstep(0.12f, 0.45f, targetSat));
            // Khi mưa, giữ lại sắc độ sơn xe để màu xe hiện rõ hơn trong phản chiếu.
            // Khi khô, vẫn dùng bộ lọc cũ để tránh đốm màu giả trên đường.
            chromaWeight = mix(chromaWeight, 1.0f, max(smoothstep(0.02f, 0.30f, p.rain), puddleMask));   // trong vũng giữ cả màu lá cây
            float highlightGate = 1.0f - 0.45f * smoothstep(0.985f, 1.0f, targetLum);
            float paintTarget = chromaWeight * highlightGate;
            conf *= paintTarget;
        }
        // Nhà cửa, cây cối ở xa: tia dò thường trượt (lá mỏng, ở quá tầm 60 m). Lấy ảnh theo đúng hướng
        // phản chiếu "ở vô cực", chỉ nhận trời hoặc vật nằm xa hơn vũng để không in nhầm xe, nhân vật.
        float farW = 0.0f;
        float2 farUV = float2(0.0f);
        if (onRoad && R.z < 0.35f && p.cityRefl > 0.001f) {
            float farDist = (R.z > 0.01f) ? min(25.0f, (-O.z - p.nearZ * 2.0f) / R.z) : 25.0f;
            if (farDist > 1.0f) {
                float2 f = project(O + R * farDist, p);
                float inside = smoothstep(-0.45f, 0.02f, f.y) * smoothstep(-0.12f, 0.02f, f.x) * smoothstep(-0.12f, 0.02f, 1.0f - f.x);
                farUV = clamp(f, float2(0.01f), float2(0.99f));
                float fz = rawDepth(dep, farUV, p);
                // Chỉ nhận hình học thật (nhà/cây/xe/NPC); bỏ hoàn toàn pixel bầu trời.
                float behind = isSky(fz, p) ? 0.0f : smoothstep(0.5f, 4.0f, linDepth(fz, p) - L0);
                farW = inside * behind * (1.0f - smoothstep(0.05f, 0.60f, conf)) * (1.0f - 0.10f * cover);
            }
        }
        if (conf <= 0.01f && farW <= 0.01f && puddleMask <= 0.01f) return;

        // Không lấy màu bầu trời làm ảnh phản chiếu nền.
        half3 refl = half3(0.0h);
        if (conf > 0.0f) {
            float scale = p.blur * size.y / 720.0f;
            float rad = onRoad ? (1.0f + travel * 2.5f) * rough : 0.7f + travel * 0.25f;
            rad *= mix(0.32f, 1.40f, smoothstep(2.5f, 10.0f, travel));       // vật gần (xe) in gọn nét
            rad = clamp(rad * scale, 1.0f, size.y * 0.045f);
            float st = onRoad ? p.streak : 1.0f;
            // hạt đường xé vụn hình phản chiếu, chủ yếu theo chiều dọc
            float2 wobble = onRoad ? float2(grad.x * 0.20f, grad.y) * rough * size.y * 0.032f * smoothstep(1.5f, 8.0f, travel) : float2(0.0f);
            float lod = clamp(log2(max(rad * 0.7f, 1.0f)) + 0.5f, 0.0f, top);
            half3 sum = half3(0.0h);
            float ws = 0.0f;
            for (int i = -2; i <= 2; ++i) {
                float w = 3.0f - abs(float(i));
                float n = fract(jit2 + float(i) * 0.618034f);
                float2 o = float2((n - 0.5f) * rad * 0.9f, (float(i) + jit2 - 0.5f) * 0.25f * rad * st);
                sum += half3(src.sample(smp, hitUV + (o + wobble) / size, level(lod)).rgb) * half(w);
                ws += w;
            }
            refl = sum / half(max(ws, 1e-3f));
        }
        // xa thì nhạt màu; gần (xe) giữ nguyên màu sơn
        refl = half3(mix(float3(luma(float3(refl))), float3(refl), mix(1.0f, 0.7f, smoothstep(2.0f, 12.0f, travel))));
        float3 reflF = float3(refl);

        float cosT = saturate(dot(N, -V));
        float fres = pow(1.0f - cosT, 5.0f);
        float k = min((0.02f + 0.78f * fres) * p.intensity + 0.01f, mix(0.18f, p.puddleMax + 0.12f, puddle));
        k = max(k, 0.15f * max(puddleMask, saturate(p.rain) * 0.70f));           // sàn phản chiếu cho vũng/mặt đường ướt tối
        k *= smoothstep(0.02f, 0.22f, travel);                                  // cho phép in xe nằm sát vũng
        k *= mix(mix(1.0f, mix(0.20f, 1.30f, film), mix(0.68f, 0.30f, saturate(p.rain))), 1.0f, 0.50f * puddle);   // đá lì, khe ướt bóng
        k *= mix(0.35f * film, 1.0f / (1.0f + 0.04f * travel), conf);          // không trúng gì thì chỉ ánh trời rất nhẹ
        float mxR = max(reflF.r, max(reflF.g, reflF.b));
        float satR = (mxR - min(reflF.r, min(reflF.g, reflF.b))) / max(mxR, 1e-3f);
        // Chặn riêng phản chiếu sáng gần như trắng ở cả nhánh SSR chính,
        // không chỉ nhánh farW; vẫn giữ các phản chiếu có màu của đèn/cây/xe.
        float reflLum = luma(reflF);
        float neutralBright = smoothstep(0.32f, 0.68f, reflLum) * (1.0f - smoothstep(0.07f, 0.22f, satR));
        float neutralGate = 1.0f - 0.78f * neutralBright;
        float nearObj = conf * (1.0f - smoothstep(5.0f, 24.0f, travel));
        // No extra near-object boost: avoid isolated car-color patches on slopes.
        // Keep the base reflection only; suppress strongly saturated hits outside rain.
        // Đang mưa: có thể phản chiếu vật gần trên đường ướt dù chưa nhận diện vũng.
        // Tạnh mưa: wetCar = 0, nhưng puddleMask vẫn giữ phản chiếu ở các vũng còn tồn tại.
        float wetCar = saturate(max(wet, puddleMask * 0.85f) * nearObj * min(p.carRefl, 1.5f));
        float shadowGate = mix(smoothstep(0.02f, 0.12f, lumF), 1.0f, max(smoothstep(0.01f, 0.20f, wetness), max(puddleMask, cover)));
        float water = max(puddleMask, saturate(p.rain) * 0.16f * film);                 // đang mưa: cả đường ướt đều in bóng, vũng rõ nhất
        k *= 1.0f + 0.75f * nearObj * max(puddleMask, saturate(p.rain));   // xe và vật gần: đậm hơn khi có nước
        k *= road * max(water, wetCar) * smoothstep(0.0f, 0.35f, conf) * (1.0f - 0.10f * cover) * shadowGate;
        // Saturated hits on dry road are unreliable without material IDs.
        float colorGate = max(smoothstep(0.02f, 0.30f, p.rain), max(puddleMask, nearObj) * 0.90f);
        float hueKeep = 1.0f - smoothstep(0.12f, 0.45f, satR);
        k *= mix(0.10f + 0.90f * hueKeep, 1.0f, colorGate);
        k *= neutralGate;  // giảm vệt trắng bạc do phản chiếu trung tính quá sáng

        // Không tự phủ lớp tối lên mặt đường: chỉ giữ màu nền gốc làm điểm xuất phát.
        half3 col = base;
        col = half3(mix(float3(col), reflF, min(k, 0.30f)));
        // Không trộn bầu trời/mây vào mặt đường khi tia SSR không tìm thấy vật thể.
        float bright = smoothstep(0.88f, 1.0f, max(reflF.r, max(reflF.g, reflF.b)));
        col += half3(reflF * bright * film * k * conf * 0.12f);                               // đèn thành vệt lấm tấm
        if (farW > 0.01f) {
            float rad = size.y * 0.0018f * (0.6f + rough) * max(p.blur, 0.3f);
            float lod = clamp(log2(max(rad * 0.7f, 1.0f)), 0.0f, top);
            float2 ripple = float2(grad.x * 0.20f, grad.y * 1.45f) * rough * size.y * 0.018f;
            half3 sum = half3(0.0h);
            float ws = 0.0f;
            for (int i = -1; i <= 1; ++i) {
                float w = 2.0f - abs(float(i));
                float2 o = float2((fract(jit2 + float(i) * 0.618034f) - 0.5f) * rad, (float(i) + jit2 - 0.5f) * rad * 0.8f);
                sum += half3(src.sample(smp, farUV + (o + ripple) / size, level(lod)).rgb) * half(w);
                ws += w;
            }
            float inWater = max(puddleMask, saturate(p.rain) * 0.14f * film);     // đang mưa: đường ướt cũng ánh nhẹ
            half3 farRefl = sum / half(max(ws, 1e-3f));
            float farLum = luma(float3(farRefl));
            float farMax = max(farRefl.r, max(farRefl.g, farRefl.b));
            float farMin = min(farRefl.r, min(farRefl.g, farRefl.b));
            float farSat = (farMax - farMin) / max(farMax, 1e-3f);
            // Giảm riêng phản chiếu xa trắng bạc, nguyên nhân tạo vệt trắng đục lớn trên đường.
            float farWhite = smoothstep(0.78f, 0.96f, farLum) * (1.0f - smoothstep(0.08f, 0.24f, farSat));
            float farGate = 1.0f - 0.55f * farWhite;
            float kf = min((0.02f + 0.98f * fres) * p.intensity + 0.20f, p.puddleMax + 0.24f);
            kf *= farW * road * inWater * min(p.cityRefl, 2.0f) * shadowGate * farGate;
            col = half3(mix(float3(col), float3(farRefl), saturate(min(kf, 0.20f + 0.14f * puddleMask))));   // trong vũng cho nhà, cây rõ hơn
        }
        // Chặn SSR tạo mảng đen: độ sáng đầu ra không được thấp hơn 92% nền gốc.
        float baseLum = max(luma(float3(base)), 0.015f);
        float outLum = luma(float3(col));
        if (outLum < baseLum * 0.92f) col *= half((baseLum * 0.92f) / max(outLum, 0.001f));
        // Không phủ SSR trực tiếp lên thân xe; chỉ lấy màu sơn làm ảnh phản chiếu trong vũng.
        dst.write(float4(float3(col), baseSample.a), gid);
    }

    kernel void ssr_gbuf(texture2d<float, access::sample> g [[texture(0)]],
                         texture2d<float, access::write>  dst [[texture(1)]],
                         constant uint &alpha                 [[buffer(0)]],
                         uint2 gid                            [[thread_position_in_grid]])
    {
        if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
        float2 uv = (float2(gid) + 0.5f) / float2(dst.get_width(), dst.get_height());
        float4 c = g.sample(smp, uv, level(0.0f));
        dst.write(float4(alpha != 0u ? float3(c.a) : c.rgb, 1.0f), gid);
    }

    // dò vệt mưa (lấy từ bản cũ): đếm các đường sáng mảnh trên lưới 96x54
    kernel void ssr_probe(texture2d<float, access::sample> src [[texture(0)]],
                          device float *out                    [[buffer(0)]],
                          uint2 gid                            [[thread_position_in_grid]])
    {
        if (gid.x >= 96u || gid.y >= 54u) return;
        float2 uv = (float2(gid) + 0.5f) / float2(96.0f, 54.0f);
        float e = 0.0f;
        bool hud = uv.y < 0.10f || (uv.x < 0.20f && uv.y < 0.27f) || (uv.x < 0.24f && uv.y > 0.78f) || (uv.x > 0.70f && uv.y > 0.86f);
        if (!hud) {
            float2 size = float2(src.get_width(), src.get_height());
            float2 o = float2(max(2.0f, 0.0055f * size.y)) / size;
            float2 od = o * 0.7071f;
            float2 dirs[8] = { float2(-o.x, 0.0f), float2(o.x, 0.0f), float2(0.0f, -o.y), float2(0.0f, o.y),
                               float2(-od.x, -od.y), float2(od.x, od.y), float2(od.x, -od.y), float2(-od.x, od.y) };
            float v[8];
            for (int i = 0; i < 8; ++i) v[i] = luma(src.sample(smp, uv + dirs[i], level(0.0f)).rgb);
            float bg = min(min(max(v[0], v[1]), max(v[2], v[3])), min(max(v[4], v[5]), max(v[6], v[7])));
            e = clamp(luma(src.sample(smp, uv, level(0.0f)).rgb) - bg, 0.0f, 0.35f);
        }
        out[gid.y * 96u + gid.x] = e;
        out[96u * 54u + gid.y * 96u + gid.x] = luma(src.sample(smp, uv, level(0.0f)).rgb);
    }
    )];
}

static NSString *docDir(void) {
    return NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES).firstObject;
}

// Log ít dòng, ghi ra Documents/ssr.log
static void SSRLog(NSString *fmt, ...) NS_FORMAT_FUNCTION(1, 2);
static void SSRLog(NSString *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    NSString *msg = [[NSString alloc] initWithFormat:fmt arguments:ap];
    va_end(ap);
    NSLog(@"[SSR] %@", msg);
    FILE *f = fopen([docDir() stringByAppendingPathComponent:@"ssr.log"].fileSystemRepresentation, "a");
    if (f) { fprintf(f, "%s\n", msg.UTF8String); fclose(f); }
}

#pragma mark - Trạng thái

typedef struct {
    __unsafe_unretained id<MTLTexture> key;
    uint32_t draws;
    float vpW, vpH;
    BOOL rev;
} CandInfo;

static id<MTLDevice>               gDev;
static id<MTLComputePipelineState> gPSO, gProbe, gGbufPSO;
static id<MTLTexture>              gGbuf[4], gGbufCopy;   // chỉ dùng khi debug>=4
static id<MTLBuffer>               gProbeBuf[3];
static int                         gRainMode = 0;             // 0 auto/vũng tự nhận diện, 1 bật, 2 tắt
static volatile BOOL               gRaining;
static float                       gRain, gThrE = 0.0085f, gThrT = 0.20f;
static id<MTLTexture>              gScratch, gDepthCopy, gSnap, gLast;
static id<MTLTexture>              gCandTex[SSR_MAX_CAND];
static CandInfo                    gCand[SSR_MAX_CAND], gSnapInfo, gLastInfo;
static int                         gCandCount;
static uint32_t                    gGen = 1, gDrawW, gDrawH, gFrame, gLastFrame;
static volatile uint32_t           gMatchFrame;           // frame gần nhất thấy cảnh trùng tỉ lệ màn hình
static os_unfair_lock              gLock = OS_UNFAIR_LOCK_INIT;
static BOOL                        gHooked, gEncoderHooked, gSawDraws;
static char                        kDrawKey;

static __thread __unsafe_unretained id tEnc;
static __thread int      tSlot;
static __thread uint32_t tGen;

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
    // Pass dựng cảnh ghi nhiều ảnh cùng lúc (G-buffer): nhớ lại để xem khi debug>=4
    if (gCfg.debug >= 4 && slot >= 0 && d.colorAttachments[2].texture) {
        os_unfair_lock_lock(&gLock);
        for (int i = 0; i < 4; i++) {
            MTLRenderPassColorAttachmentDescriptor *ca = d.colorAttachments[i];
            id<MTLTexture> g = ca.texture;
            if (!g || g.textureType != MTLTextureType2D || g.storageMode == MTLStorageModeMemoryless) continue;
            if (ca.storeAction == MTLStoreActionDontCare) ca.storeAction = MTLStoreActionStore;
            gGbuf[i] = g;
        }
        os_unfair_lock_unlock(&gLock);
    }
    id enc = o_rce(self, _c, d);
    if (enc && !gEncoderHooked) { hookEncoder(enc); gEncoderHooked = YES; }
    tEnc = slot >= 0 ? enc : nil;
    tSlot = slot >= 0 ? slot : 0;
    tGen = gGen;
    return enc;
}

#pragma mark - Thời tiết thật của game (qua ScriptHookV)

// GET_RAIN_LEVEL: 0 = tạnh, càng lớn mưa càng to. Chỉ gọi được từ bên trong script.
#define HASH_GET_RAIN_LEVEL 0x96695E368AD855F3ULL
static void      (*sRegister)(void *, void (*)(void));
static void      (*sWait)(uint32_t);
static void      (*sInit)(uint64_t);
static uint64_t *(*sCall)(void);
static volatile float gGameRain = -1.0f;          // -1 = chưa đọc được từ game

typedef struct { float r0[4], r1[4], r2[4], bmin[4], bmax[4]; } SSRBox;
typedef struct { float cam[4]; float sea[4]; float wx[4]; float wy[4]; SSRBox box[8]; } SSRCars;
typedef struct { float x; uint32_t p0; float y; uint32_t p1; float z; uint32_t p2; } SSRV3;
static void (*sPush)(uint64_t);
static int  (*sAllCars)(int *, int);
static SSRCars gCars;
static double gCarsAt;
static os_unfair_lock gCarsLock = OS_UNFAIR_LOCK_INIT;

static float sF(uint64_t v) { float f; memcpy(&f, &v, 4); return f; }
static uint64_t *sNat(uint64_t hash, int n, const uint64_t *a) {
    sInit(hash);
    for (int i = 0; i < n; i++) sPush(a[i]);
    return sCall();
}
#define SN(h, ...) sNat(h, (int)(sizeof((uint64_t[]){__VA_ARGS__}) / 8), (uint64_t[]){__VA_ARGS__})

// lấy 8 xe gần camera nhất, đổi sang hộp trong hệ camera
static void readCars(void) {
    if (!sPush || !sAllCars) return;
    const float D = (float)M_PI / 180.0f;
    SSRCars out = {0};
    uint64_t *v = sNat(0xA200EB1EE790F448ULL, 0, NULL);
    float c[3] = { sF(v[0]), sF(v[1]), sF(v[2]) };
    v = SN(0x5B4E4C817FCC2DFBULL, 2);
    float px = sF(v[0]) * D, ry = sF(v[1]) * D, yz = sF(v[2]) * D;
    float F[3] = { -sinf(yz) * cosf(px), cosf(yz) * cosf(px), sinf(px) };
    float R0[3] = { cosf(yz), sinf(yz), 0 };
    float U0[3] = { R0[1] * F[2] - R0[2] * F[1], R0[2] * F[0] - R0[0] * F[2], R0[0] * F[1] - R0[1] * F[0] };
    float R[3], U[3];
    for (int i = 0; i < 3; i++) R[i] = R0[i] * cosf(ry) - U0[i] * sinf(ry);
    U[0] = R[1] * F[2] - R[2] * F[1]; U[1] = R[2] * F[0] - R[0] * F[2]; U[2] = R[0] * F[1] - R[1] * F[0];
    static int all[512];
    int total = sAllCars(all, 512), near[8], count = 0;
    float dist[8];
    for (int k = 0; k < total && k < 512; k++) {
        v = SN(0x3FEF770D40960D5AULL, (uint32_t)all[k], 1);
        float dx = sF(v[0]) - c[0], dy = sF(v[1]) - c[1], dz = sF(v[2]) - c[2];
        float d = dx * dx + dy * dy + dz * dz;
        if (d > 3600.0f || (count == 8 && d >= dist[7])) continue;
        int j = count < 8 ? count++ : 7;
        while (j > 0 && dist[j - 1] > d) { dist[j] = dist[j - 1]; near[j] = near[j - 1]; j--; }
        dist[j] = d; near[j] = all[k];
    }
    for (int n = 0; n < count; n++) {
        uint64_t veh = (uint32_t)near[n];
        SSRV3 f = {0}, r = {0}, u = {0}, pos = {0}, mn = {0}, mx = {0};
        SN(0xECB2FC7235A7D137ULL, veh, (uint64_t)&f, (uint64_t)&r, (uint64_t)&u, (uint64_t)&pos);
        uint64_t model = *SN(0x9F47B058362C84B5ULL, veh);
        SN(0x03E8D3D5F549087AULL, model, (uint64_t)&mn, (uint64_t)&mx);
        // lùi xe đúng quãng đi trong một khung cho khớp với camera
        static struct { uint64_t veh; SSRV3 pos; double at; } prev[256];
        unsigned s = (unsigned)((veh >> 8) % 256);
        double now = CACurrentMediaTime();
        float mv[3] = {0};
        if (prev[s].veh == veh && now - prev[s].at < 0.6) {
            float a = pos.x - prev[s].pos.x, b = pos.y - prev[s].pos.y, e = pos.z - prev[s].pos.z;
            if (a * a + b * b + e * e < 400.0f) { mv[0] = a; mv[1] = b; mv[2] = e; }
        }
        prev[s].veh = veh; prev[s].pos = pos; prev[s].at = now;
        SSRV3 ax[3] = { r, f, u };
        SSRBox *b = &out.box[n];
        float *rows[3] = { b->r0, b->r1, b->r2 };
        for (int i = 0; i < 3; i++) {
            rows[i][0] = ax[i].x * R[0] + ax[i].y * R[1] + ax[i].z * R[2];
            rows[i][1] = ax[i].x * U[0] + ax[i].y * U[1] + ax[i].z * U[2];
            rows[i][2] = -(ax[i].x * F[0] + ax[i].y * F[1] + ax[i].z * F[2]);
            rows[i][3] = ax[i].x * (c[0] - pos.x + mv[0]) + ax[i].y * (c[1] - pos.y + mv[1]) + ax[i].z * (c[2] - pos.z + mv[2]);
        }
        b->bmin[0] = mn.x; b->bmin[1] = mn.y; b->bmin[2] = mn.z;
        b->bmax[0] = mx.x; b->bmax[1] = mx.y; b->bmax[2] = mx.z;
    }
    out.cam[0] = tanf(sF(*sNat(0x80EC114669DAEFF4ULL, 0, NULL)) * D * 0.5f);
    out.cam[1] = sF(*sNat(0xD0082607100D7193ULL, 0, NULL));
    out.cam[2] = sF(*sNat(0xDFC8CBC606FDB0FCULL, 0, NULL));
    out.cam[3] = out.cam[0] > 0.01f ? count : 0;
    // độ cao thế giới của một điểm = sea.w + dot(sea.xyz, điểm trong hệ camera)
    out.sea[0] = R[2]; out.sea[1] = U[2]; out.sea[2] = -F[2]; out.sea[3] = c[2];
    out.wx[0] = R[0]; out.wx[1] = U[0]; out.wx[2] = -F[0]; out.wx[3] = c[0];
    out.wy[0] = R[1]; out.wy[1] = U[1]; out.wy[2] = -F[1]; out.wy[3] = c[1];
    os_unfair_lock_lock(&gCarsLock);
    gCars = out; gCarsAt = CACurrentMediaTime();
    os_unfair_lock_unlock(&gCarsLock);
}

static void weatherScript(void) {
    unsigned carTick = 0;
    for (;;) {
        sInit(HASH_GET_RAIN_LEVEL);
        const uint64_t *r = sCall();
        float v = 0.0f;
        if (r) memcpy(&v, r, sizeof(v));
        gGameRain = MAX(0.0f, MIN(1.0f, v));
        // Vehicle enumeration/native transforms are the expensive CPU path.
        // Keep the existing mv compensation and refresh boxes every ~32 ms.
        if (++carTick >= 2u) {
            carTick = 0;
            readCars();
        }
        sWait(16);
    }
}

// Gọi lại được nhiều lần: ScriptHookV có thể nạp sau file này.
static void hookWeather(void) {
    static BOOL done;
    if (done) return;
    void *h = dlopen("@rpath/ScriptHookV.dylib", RTLD_NOLOAD | RTLD_NOW);
    if (!h) h = RTLD_DEFAULT;
    sRegister = (void (*)(void *, void (*)(void)))dlsym(h, "scriptRegister");
    sWait = (void (*)(uint32_t))dlsym(h, "scriptWait");
    sInit = (void (*)(uint64_t))dlsym(h, "nativeInit");
    sCall = (uint64_t *(*)(void))dlsym(h, "nativeCall");
    sPush = (void (*)(uint64_t))dlsym(h, "nativePush64");
    sAllCars = (int (*)(int *, int))dlsym(h, "worldGetAllVehicles");
    if (!sRegister || !sWait || !sInit || !sCall) return;
    done = YES;
    sRegister((void *)&gGameRain, weatherScript);
    SSRLog(@"đã nối ScriptHookV để đọc thời tiết");
}

#pragma mark - Dò mưa (chỉ dùng khi không đọc được thời tiết game)

#define PROBE_N (96 * 54)

static void probeConsume(uint32_t idx) {
    const float *e = (const float *)gProbeBuf[idx].contents;
    static float prev[PROBE_N], eE, eT, eL, dryE = 0.006f;
    static BOOL have;
    static double start, block, since, lastTrue;
    double sum = 0, diff = 0, lum = 0;
    for (int i = 0; i < PROBE_N; i++) {
        sum += e[i];
        lum += e[PROBE_N + i];
        if (have) diff += fabsf(e[i] - prev[i]);
        prev[i] = e[i];
    }
    float E = sum / PROBE_N, L = lum / PROBE_N;
    float T = have ? (float)(diff / PROBE_N) / (E + 0.004f) : 0.0f;
    have = YES;
    eE += (E - eE) * 0.08f;
    eT += (T - eT) * 0.08f;
    double now = CACurrentMediaTime();
    if (start == 0) { start = now; eL = L; }
    if (fabsf(L - eL) > 0.08f) block = now + 3.0;             // chuyển cảnh: không bật mưa
    eL += (L - eL) * 0.05f;
    if (!gRaining && eT < 0.075f && fabsf(L - eL) < 0.025f)
        dryE = MIN(0.012f, MAX(0.0035f, dryE + (eE - dryE) * 0.008f));
    BOOL score = gRaining ? (eE > MAX(0.0070f, dryE + 0.0012f) && eT > 0.045f)
                          : (eE > MAX(gThrE * 0.88f, dryE + 0.0018f) && eT > MAX(0.040f, gThrT * 0.24f) &&
                             now - start > 6.0 && now > block);
    if (score) { if (since == 0) since = now; lastTrue = now; } else since = 0;
    if (!gRaining && score && now - since > 1.4) { gRaining = YES; SSRLog(@"dò mưa: ĐANG MƯA E=%.4f T=%.2f", eE, eT); }
    else if (gRaining && !score && now - lastTrue > 3.0) { gRaining = NO; SSRLog(@"dò mưa: tạnh E=%.4f T=%.2f", eE, eT); }
}

#pragma mark - Cấu hình

static BOOL gMapUserX;    // người dùng tự đặt mapleft/mapright thì giữ nguyên số đó
// mini map của game co theo chiều cao màn hình: quy đổi số đo (máy tỉ lệ 2796x1290) sang tỉ lệ đang chạy
static float mapScale(float aspect) { return gMapUserX ? 1.0f : (2796.0f / 1290.0f) / aspect; }

static void reloadConfig(void) {
    static NSDate *seen;   // file không đổi thì khỏi đọc lại (đỡ khựng)
    NSDate *now_ = [NSFileManager.defaultManager attributesOfItemAtPath:[docDir() stringByAppendingPathComponent:@"ssr.ini"] error:nil].fileModificationDate;
    if (!now_ || [now_ isEqualToDate:seen]) return;
    seen = now_;
    NSString *t = [NSString stringWithContentsOfFile:[docDir() stringByAppendingPathComponent:@"ssr.ini"]
                                            encoding:NSUTF8StringEncoding error:nil];
    for (NSString *line in [t componentsSeparatedByCharactersInSet:NSCharacterSet.newlineCharacterSet]) {
        NSArray<NSString *> *kv = [line componentsSeparatedByString:@"="];
        if (kv.count != 2) continue;
        NSString *k = [kv[0] stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
        float v = kv[1].floatValue;
        if ([k isEqualToString:@"rain"]) {
            gRainMode = [kv[1].lowercaseString containsString:@"auto"] ? 0 : (v > 0.01f ? 1 : 2);
            continue;
        }
        if ([k isEqualToString:@"intensity"]) gCfg.intensity = v;
        else if ([k isEqualToString:@"road"]) gCfg.roadMax = v;
        else if ([k isEqualToString:@"blur"]) gCfg.blur = v;
        else if ([k isEqualToString:@"streak"]) gCfg.streak = v;
        else if ([k isEqualToString:@"paint"]) gCfg.paintMax = v;
        else if ([k isEqualToString:@"rough"]) gCfg.rough = v;
        else if ([k isEqualToString:@"puddle"]) gCfg.puddleAmount = v;
        else if ([k isEqualToString:@"puddlemax"]) gCfg.puddleMax = v;
        else if ([k isEqualToString:@"darken"]) gCfg.darken = v;
        else if ([k isEqualToString:@"auto_e"]) gThrE = v;
        else if ([k isEqualToString:@"auto_t"]) gThrT = v;
        else if ([k isEqualToString:@"thickness"]) gCfg.thickness = v;
        else if ([k isEqualToString:@"mapleft"]) { gCfg.mapL = v; gMapUserX = YES; }
        else if ([k isEqualToString:@"mapright"]) { gCfg.mapR = v; gMapUserX = YES; }
        else if ([k isEqualToString:@"maptop"]) { gCfg.mapT = v;  }
        else if ([k isEqualToString:@"car"]) gCfg.carRefl = MAX(0.0f, MIN(2.0f, v));
        else if ([k isEqualToString:@"worldpuddle"]) gCfg.worldPuddle = v > 0.5f ? 1.0f : 0.0f;
        else if ([k isEqualToString:@"drypuddle"]) gCfg.dryPuddle = MAX(0.0f, MIN(1.0f, v));
        else if ([k isEqualToString:@"drytime"]) gDryTime = MAX(30.0f, MIN(3600.0f, v));
        else if ([k isEqualToString:@"gamepuddle"]) gCfg.gamePuddle = v > 0.5f ? 1.0f : 0.0f;
        else if ([k isEqualToString:@"city"]) gCfg.cityRefl = MAX(0.0f, MIN(2.0f, v));
        else if ([k isEqualToString:@"fov"]) gFov = MAX(20.0f, MIN(110.0f, v));
        else if ([k isEqualToString:@"steps"]) gSteps = (uint32_t)MAX(8.0f, MIN(96.0f, v));
        else if ([k isEqualToString:@"debug"]) gCfg.debug = (uint32_t)MAX(0.0f, v);
    }
}

#pragma mark - Encode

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

// để menu ENB biết bản SSR này tắt/bật được
__attribute__((used, visibility("default"))) int SSR_MenuSwitch = 1;

static void encodeSSR(id<MTLCommandBuffer> cb, id<CAMetalDrawable> drawable) {
    gFrame++;
    if (gFrame % 120 == 1) { reloadConfig(); hookWeather(); }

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

    // ghi lại mỗi khi nguồn depth đổi (tối đa 40 dòng) để soi lỗi mất SSR
    static uint64_t lastKey;
    static int logged;
    uint64_t key = depth ? ((uint64_t)depth.width << 32) ^ (depth.height << 2) ^ (snap << 1) ^ 1 : 0;
    if (key != lastKey && logged < 40) {
        lastKey = key;
        logged++;
        SSRLog(@"depth=%lux%lu draws=%u vp=%.0fx%.0f snapshot=%d reversed=%d",
               (unsigned long)depth.width, (unsigned long)depth.height, info.draws, info.vpW, info.vpH, snap, info.rev);
    }

    if ([NSUserDefaults.standardUserDefaults boolForKey:@"fxSSROff"]) return;   // tắt từ menu ENB

    id<MTLTexture> color = drawable.texture;
    if (!depth || !color || color.isFramebufferOnly || !(color.usage & MTLTextureUsageShaderWrite)) return;
    if (gCfg.debug >= 4 && gGbufPSO) {
        uint32_t n = (gCfg.debug - 4) % 4, alpha = gCfg.debug >= 8;
        os_unfair_lock_lock(&gLock);
        id<MTLTexture> g = gGbuf[n];
        os_unfair_lock_unlock(&gLock);
        static uint32_t shown;
        if (shown != gCfg.debug) {
            shown = gCfg.debug;
            SSRLog(@"gbuffer %u: %lux%lu format=%lu", n, (unsigned long)g.width, (unsigned long)g.height, (unsigned long)g.pixelFormat);
        }
        if (!g) return;
        if (!(g.usage & MTLTextureUsageShaderRead)) {
            if (!copyDepth(cb, g, &gGbufCopy)) return;
            g = gGbufCopy;
        }
        id<MTLComputeCommandEncoder> ge = [cb computeCommandEncoder];
        [ge setComputePipelineState:gGbufPSO];
        [ge setTexture:g atIndex:0];
        [ge setTexture:color atIndex:1];
        [ge setBytes:&alpha length:sizeof(alpha) atIndex:0];
        [ge dispatchThreadgroups:MTLSizeMake((color.width + 7) / 8, (color.height + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ge endEncoding];
        return;
    }
    NSProcessInfo *pi = NSProcessInfo.processInfo;
    if (pi.thermalState == NSProcessInfoThermalStateCritical) return;

    // Vũng luôn phản chiếu (trừ rain=0). Thêm "độ ướt": lên nhanh khi mưa, khô dần khoảng 90 giây sau khi tạnh.
    float level = gGameRain;                        // ưu tiên thời tiết game, không có mới đoán qua hình
    float target = gRainMode == 1 ? 1.0f : level >= 0.0f ? (level > 0.02f ? MIN(1.0f, 0.5f + level) : 0.0f)
                                                         : (gRaining ? 1.0f : 0.0f);
    static double lastT;
    double nowT = CACurrentMediaTime();
    float dt = lastT > 0 ? (float)MIN(0.1, nowT - lastT) : 0.016f;
    lastT = nowT;
    gRain = gRainMode == 2 ? 0.0f : target > gRain ? MIN(target, gRain + dt / 3.0f) : MAX(target, gRain - dt / 90.0f);
    gPud = gRainMode == 2 ? 0.0f : MAX(gRain, gPud - dt / gDryTime);   // vũng khô chậm hơn mặt đường
    BOOL probe = gRainMode == 0 && level < 0.0f && gProbe != nil;
    BOOL run = gRainMode != 2 || gCfg.debug != 0;
    if (!probe && !run) return;

    if (!sameShape(color, gScratch))
        gScratch = makeTex(color.pixelFormat, color.width, color.height,
                           MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget, YES);
    if (!gScratch) return;

    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromTexture:color sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
             sourceSize:MTLSizeMake(color.width, color.height, 1)
              toTexture:gScratch destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    if (run) [bl generateMipmapsForTexture:gScratch];
    [bl endEncoding];

    if (probe) {
        uint32_t idx = gFrame % 3;
        id<MTLComputeCommandEncoder> pe = [cb computeCommandEncoder];
        [pe setComputePipelineState:gProbe];
        [pe setTexture:gScratch atIndex:0];
        [pe setBuffer:gProbeBuf[idx] offset:0 atIndex:0];
        [pe dispatchThreadgroups:MTLSizeMake(12, 7, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [pe endEncoding];
        [cb addCompletedHandler:^(id<MTLCommandBuffer> c) { probeConsume(idx); }];
    }
    if (!run) return;

    if (!(depth.usage & MTLTextureUsageShaderRead)) {
        if (!copyDepth(cb, depth, &gDepthCopy)) return;
        depth = gDepthCopy;
    }

    SSRParams p = gCfg;
    p.rain = gRain;
    p.pwet = gPud;
    p.tanHalfFovY = tanf(gFov * (float)M_PI / 360.0f);
    p.aspect = (float)color.width / (float)color.height;
    float mapW = (p.mapR - p.mapL) * mapScale(p.aspect);   // chỉ co giãn bề rộng, giữ nguyên mép trái
    p.mapR = p.mapL + mapW;
    p.reversedZ = info.rev;
    p.steps = (pi.lowPowerModeEnabled || pi.thermalState == NSProcessInfoThermalStateSerious) ? MAX(gSteps / 2, 8u) : gSteps;
    p.vpW = info.vpW > 0 ? MIN(info.vpW, (float)depth.width) : depth.width;
    p.vpH = info.vpH > 0 ? MIN(info.vpH, (float)depth.height) : depth.height;
    p.aspect = p.vpW / p.vpH;

    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:gPSO];
    [ce setTexture:gScratch atIndex:0];
    [ce setTexture:depth atIndex:1];
    [ce setTexture:color atIndex:2];
    [ce setBytes:&p length:sizeof(p) atIndex:0];
    os_unfair_lock_lock(&gCarsLock);
    SSRCars cars = gCars;
    if (CACurrentMediaTime() - gCarsAt > 0.6) {
        cars.cam[3] = 0;
        memset(cars.sea, 0, sizeof(cars.sea));      // dữ liệu camera cũ: quay về dò vũng từ ảnh
    }
    os_unfair_lock_unlock(&gCarsLock);
    [ce setBytes:&cars length:sizeof(cars) atIndex:1];
    NSUInteger tw = gPSO.threadExecutionWidth;
    MTLSize tg = MTLSizeMake(tw, MAX(gPSO.maxTotalThreadsPerThreadgroup / tw, 1), 1);
    // dispatchThreadgroups chạy được trên mọi GPU; kernel tự bỏ qua thread thừa ở mép
    [ce dispatchThreadgroups:MTLSizeMake((color.width + tg.width - 1) / tg.width, (color.height + tg.height - 1) / tg.height, 1)
       threadsPerThreadgroup:tg];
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
        encodeSSR(s, d);
    }
    o_commit(s, c);
}

static void (*o_setFBO)(id, SEL, BOOL);
static void h_setFBO(id s, SEL c, BOOL v) { o_setFBO(s, c, NO); }
static id (*o_next)(id, SEL);
static id h_next(CAMetalLayer *s, SEL c) {
    if (s.framebufferOnly) s.framebufferOnly = NO;
    CGSize sz = s.drawableSize;       // cập nhật mỗi frame: xoay máy, đổi độ phân giải đều theo kịp
    gDrawW = (uint32_t)sz.width;
    gDrawH = (uint32_t)sz.height;
    return o_next(s, c);
}

static void install(void) {
    if (gHooked) return;
    gDev = MTLCreateSystemDefaultDevice();
    NSError *err = nil;
    id<MTLLibrary> lib = [gDev newLibraryWithSource:shaderSource() options:nil error:&err];
    id<MTLFunction> fn = [lib newFunctionWithName:@"ssr"];
    if (fn) gPSO = [gDev newComputePipelineStateWithFunction:fn error:&err];
    if (!gPSO) { SSRLog(@"lỗi shader: %@", err); return; }
    id<MTLFunction> gf = [lib newFunctionWithName:@"ssr_gbuf"];
    if (gf) gGbufPSO = [gDev newComputePipelineStateWithFunction:gf error:&err];
    id<MTLFunction> pf = [lib newFunctionWithName:@"ssr_probe"];
    if (pf) gProbe = [gDev newComputePipelineStateWithFunction:pf error:&err];
    for (int i = 0; i < 3; i++)
        gProbeBuf[i] = [gDev newBufferWithLength:PROBE_N * 2 * sizeof(float) options:MTLResourceStorageModeShared];
    reloadConfig();
    id<MTLCommandBuffer> cb = [[gDev newCommandQueue] commandBuffer];
    Class k = object_getClass(cb);
    swizzle(k, @selector(renderCommandEncoderWithDescriptor:), (IMP)h_rce, (IMP *)&o_rce);
    swizzle(k, @selector(commit), (IMP)h_commit, (IMP *)&o_commit);
    swizzle(k, @selector(presentDrawable:), (IMP)h_present, (IMP *)&o_present);
    swizzle(k, @selector(presentDrawable:atTime:), (IMP)h_presentAt, (IMP *)&o_presentAt);
    swizzle(k, @selector(presentDrawable:afterMinimumDuration:), (IMP)h_presentAfter, (IMP *)&o_presentAfter);
    [cb commit];
    gHooked = YES;
    SSRLog(@"v19 đã chạy trên %@ rain=%d (0=tự động 1=bật 2=tắt)", gDev.name, gRainMode);
}

__attribute__((constructor)) static void ssr_init(void) {
    Class l = [CAMetalLayer class];
    swizzle(l, @selector(setFramebufferOnly:), (IMP)h_setFBO, (IMP *)&o_setFBO);
    swizzle(l, @selector(nextDrawable), (IMP)h_next, (IMP *)&o_next);
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 1 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{ install(); });
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{ install(); });
}
