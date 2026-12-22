// SSR.m — Screen Space Reflections + Wet Asphalt + Lens Raindrops cho game Metal trên iOS (ARM64)
// Build bằng ARC: -fobjc-arc
//
// Pipeline mỗi frame (chèn ở -[MTLCommandBuffer commit]):
//   1) blit copy drawable -> gScratch, rồi sinh mip chain (dùng làm phản chiếu mờ theo độ nhám)
//   2) kernel "ssr"       : nhựa đường ướt + puddle mask + micro-bump + SSR  (gScratch -> gScratch2)
//                           phản chiếu mờ theo độ nhám + kéo dọc như đường ướt thật, có TRẦN phản xạ => không bao giờ thành gương
//   3) kernel "ssr_drops" : giọt mưa trượt/bám trên ống kính, khúc xạ UV     (gScratch2 -> drawable)
//                           + lớp giọt kiểu QuantV (quantLayer): giọt tròn viền sáng, khúc xạ ngược, chế độ Racing
//
// Ghi chú: không có ma trận camera/environment map của game. SSR chỉ phản chiếu vật thể còn nằm
// trong color+depth hiện tại; tăng độ bền ở góc xiên nhưng không thể tạo phản chiếu ngoài màn hình.
// Phần hạt nhựa chính lấy từ gradient độ sáng của texture đường nên bám theo mặt đường thật.

#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <QuartzCore/CAMetalLayer.h>
#import <objc/runtime.h>
#import <os/lock.h>
#include <stdarg.h>
#include <math.h>
#include <unistd.h>

// ======================= CẤU HÌNH (chỉnh ở đây) =======================
#define SSR_NEAR_Z            0.1f     // near plane của game (ước lượng)
#define SSR_FAR_Z             1000.0f  // far plane của game (ước lượng)
#define SSR_FOV_Y_DEG         55.0f    // FOV dọc (độ)
#define SSR_ASSUME_REVERSED_Z 1        // 1 nếu game dùng reversed-Z và không clear depth
#define SSR_MAX_STEPS         48u      // số bước ray march
#define SSR_MAX_DISTANCE      55.0f    // quãng đường ray tối đa (view-space)
#define SSR_FADE_DISTANCE     32.0f    // bắt đầu mờ dần theo khoảng cách
#define SSR_THICKNESS         0.075f    // độ dày giả định của vật thể
#define SSR_INTENSITY         1.35f     // độ mạnh phản chiếu (sơn xe dùng nguyên giá trị này; đường được giảm riêng trong shader)
#define SSR_F0                0.035f    // độ phản xạ cơ bản (Fresnel)
#define SSR_CAR_MIN_N        -0.35f    // N.y nhỏ nhất của bề mặt cong thân xe
#define SSR_CAR_MAX_N         0.82f    // N.y lớn nhất của bề mặt cong thân xe (trên mức này là mặt đường phẳng)

// ---- chống gương: độ nhám + trần phản xạ ----
#define SSR_SPARKLE           0.35f     // hạt lấp lánh trắng trên nhựa ướt (0 = tắt, 1.2 = nhiều). Giống ảnh mẫu: đường sần, nhiều đốm sáng
#define SSR_ROAD_MAX_REFL     0.14f   // TRẦN độ phản xạ của mặt đường ẩm (0..1). Càng thấp càng ít giống gương
#define SSR_PUDDLE_MAX_REFL   0.52f   // TRẦN độ phản xạ trong vũng nước (cũ là 0.80 => gần như gương)
#define SSR_BLUR_BASE         2.35f     // độ mờ phản chiếu cơ bản (nhân với 0.002 * chiều cao màn hình = pixel)
#define SSR_BLUR_DIST         0.19f    // mờ thêm theo khoảng cách ray (vật càng xa mặt đường càng mờ)
#define SSR_STREAK            1.12f     // kéo dài phản chiếu theo chiều dọc màn hình (đèn thành vệt như đường ướt thật); 1 = tắt

#define SSR_ROAD_ROUGH        0.88f    // độ nhám hạt nhựa đường (0..1+)
#define SSR_PUDDLE_AMOUNT     0.22f   // tỉ lệ vũng nước trên mặt đường (0..1)
#define SSR_WET_DARKEN        0.10f    // độ tối của nhựa đường ẩm
#define SSR_WET_CONTRAST      0.035f    // tăng tương phản nhựa đường ẩm

// ---- kiểu giọt mưa QuantV (giọt tròn, viền sáng, khúc xạ ngược như LensRain.png của QuantV) ----
#define SSR_QUANTV_STYLE      0        // TẮT HOÀN TOÀN giọt mưa bám trên thân xe
#define SSR_QUANTV_AMOUNT     1.0f     // mật độ hạt nước trên xe (0..1). ssr.ini: quantv_amount=0.8
#define SSR_QUANTV_RACING     0.0f     // 0 = Classic (giọt đứng/trượt chậm), 1 = Racing (giọt bị gió thổi bay lên + kéo vệt). ssr.ini: racing=0.6
#define SSR_QUANTV_SIZE       1.0f     // nhân kích thước hạt nước trên xe (0.6 = nhỏ li ti, 1.5 = to). ssr.ini: quantv_size=1.2

#define SSR_AA                0.35f     // khử răng cưa viền vật thể/xe (0 = tắt, 1 = mạnh). Chỉ làm mịn tại biên độ sâu nên không nhòe HUD. ssr.ini: aa=0.6

#define SSR_DEBUG_BYPASS      0        // 1 = tắt hẳn SSR (chỉ để kiểm tra sọc có do SSR không)
#define SSR_DROPS_ENABLED     1        // giọt mưa bám MÀN HÌNH: 1 = bật pass ssr_drops, tự động theo thời tiết do script Screen_Effect báo
#define SSR_RAIN_MODE         0        // 0 = tự động theo thời tiết (không còn nút bật/tắt)
#define SSR_AUTO_E            0.0085f   // ngưỡng "có vệt mưa" (độ nhiều đường mảnh sáng trên màn hình). Thấp = nhạy hơn
#define SSR_AUTO_T            0.20f    // ngưỡng nhấp nháy theo thời gian (vệt mưa chuyển động, cây cối đứng yên). Thấp = nhạy hơn
#define SSR_PROBE_W           96u      // lưới dò mưa (phải khớp với kernel ssr_probe)
#define SSR_PROBE_H           54u
#define SSR_DROP_STRENGTH     1.0f     // độ mạnh khúc xạ giọt nước
#define SSR_DROP_EDGE         0.45f    // vùng giữa màn hình để trong và nét (tỉ lệ nửa chiều rộng): 0 = giọt phủ cả màn, 0.30 = giọt phủ ~2/3 màn (chừa 1/3 giữa), 0.5 = chỉ bám 2 bên, 0.7 = sát mép. ssr.ini: edge=0.4
#define SSR_DROP_DENSITY      1.8f     // nhân mật độ giọt (0.5 = thưa, 2 = dày). Đổi lúc chơi: ssr.ini -> density=1.3
#define SSR_DESTREAK          0.0f     // (đã tắt: bước này làm mờ cả khung hình) // xoá vệt mưa dài của game (video không có vệt này). 0 = giữ nguyên, 1 = xoá mạnh. ssr.ini: destreak=0.5
#define SSR_DESTREAK_RADIUS   0.0055f  // bán kính dò vệt (nhân chiều cao màn hình). Vệt to thì tăng lên 0.008
#define SSR_DRAIN_TIME        4.5f     // thời gian giọt chảy hết sau khi bắt đầu trượt
#define SSR_DRAIN_HOLD        4.5f     // giữ giọt đứng yên 4.5 giây sau khi tạnh mưa
#define SSR_SHARP             1.0f     // độ nét phản chiếu sau mưa (0 = như cũ/mờ, 1 = nét tối đa). ssr.ini: sharp=0.7
#define SSR_LIGHTNING         0        // bật chớp ngẫu nhiên khi bộ dò xác nhận mưa; ssr.ini flash=0 để tắt
// AUTO là nhận dạng dấu hiệu mưa qua hình ảnh game (không đọc được API thời tiết nội bộ của game).
// Có thể ép thủ công trong Documents/ssr.ini: rain=1, flash=1, density=2.0, drain=4.5
// ======================================================================

#pragma mark - Log

static dispatch_queue_t logQueue(void) {
    static dispatch_queue_t q;
    static dispatch_once_t o;
    dispatch_once(&o, ^{ q = dispatch_queue_create("ssr.log", DISPATCH_QUEUE_SERIAL); });
    return q;
}

static NSString *logPath(void) {
    static NSString *p;
    static dispatch_once_t o;
    dispatch_once(&o, ^{
        NSArray *d = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES);
        NSString *dir = d.firstObject ? d.firstObject : NSTemporaryDirectory();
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
        static NSDateFormatter *f;
        static BOOL trimmed;
        if (!f) {
            f = [NSDateFormatter new];
            f.dateFormat = @"yyyy-MM-dd HH:mm:ss.SSS";
        }
        NSFileManager *fm = NSFileManager.defaultManager;
        NSString *path = logPath();
        if (!trimmed) {
            trimmed = YES;
            NSDictionary *a = [fm attributesOfItemAtPath:path error:nil];
            if ([a fileSize] > (1u << 20)) [fm removeItemAtPath:path error:nil];
        }
        NSString *line = [NSString stringWithFormat:@"%@ %@\n", [f stringFromDate:NSDate.date], msg];
        NSData *data = [line dataUsingEncoding:NSUTF8StringEncoding];
        if (![fm fileExistsAtPath:path]) {
            [data writeToFile:path atomically:NO];
            return;
        }
        NSFileHandle *h = [NSFileHandle fileHandleForWritingAtPath:path];
        if (!h) return;
        [h seekToEndOfFile];
        [h writeData:data];
        [h closeFile];
    });
}

#define SSR_LOG_ONCE(...) do { static dispatch_once_t _t; dispatch_once(&_t, ^{ SSRLog(__VA_ARGS__); }); } while (0)

#pragma mark - Shader (Metal Shading Language, nhúng trực tiếp)

// Layout phải khớp 100% với struct SSRParams trong shader bên dưới.
typedef struct {
    float    nearZ;
    float    farZ;
    float    tanHalfFovY;
    float    aspect;
    uint32_t reversedZ;
    uint32_t maxSteps;
    float    maxDistance;
    float    fadeDistance;
    float    thickness;
    float    intensity;
    float    f0;
    float    carMinN;
    uint32_t frameIndex;
    float    roadMaxRefl;
    float    time;
    float    rain;
    float    roadRough;
    float    puddleAmount;
    float    wetDark;
    float    wetContrast;
    float    carMaxN;
    float    dropStrength;
    float    puddleMaxRefl;
    float    blurBase;
    float    blurDist;
    float    streak;
    float    maxLod;
    float    dropDensity;
    float    flashAmt;
    float    destreak;
    float    destreakR;
    float    sparkle;
    float    dropEdge;
    float    drain;
    float    sharp;
    float    quantMix;
    float    quantRacing;
    float    quantSize;
    float    aa;
    float    aaHist;
} SSRParams;

// Stringify nguyên khối MSL (không dùng #directive bên trong thân macro).
#define SSR_MSL(...) @#__VA_ARGS__

static NSString *ssrShaderSource(void) {
    return @"#include <metal_stdlib>\nusing namespace metal;\n"
    SSR_MSL(
    struct SSRParams {
        float nearZ;
        float farZ;
        float tanHalfFovY;
        float aspect;
        uint  reversedZ;
        uint  maxSteps;
        float maxDistance;
        float fadeDistance;
        float thickness;
        float intensity;
        float f0;
        float carMinN;
        uint  frameIndex;
        float roadMaxRefl;
        float time;
        float rain;
        float roadRough;
        float puddleAmount;
        float wetDark;
        float wetContrast;
        float carMaxN;
        float dropStrength;
        float puddleMaxRefl;
        float blurBase;
        float blurDist;
        float streak;
        float maxLod;
        float dropDensity;
        float flashAmt;
        float destreak;
        float destreakR;
        float sparkle;
        float dropEdge;
        float drain;
        float sharp;
        float quantMix;
        float quantRacing;
        float quantSize;
        float aa;
        float aaHist;
    };

    struct DropOut {
        float2 off;
        float  mask;
        float  trail;
        float  spec;
        float  rim;
    };

    constant float2 kTaps[8] = {
        float2(1.0f, 0.0f), float2(-1.0f, 0.0f), float2(0.0f, 1.0f), float2(0.0f, -1.0f),
        float2(0.7071f, 0.7071f), float2(-0.7071f, 0.7071f), float2(0.7071f, -0.7071f), float2(-0.7071f, -0.7071f)
    };

    // ------------------------------ noise ------------------------------
    float luma(float3 c) { return dot(c, float3(0.299f, 0.587f, 0.114f)); }

    float hash11(float x) {
        x = fract(x * 0.1031f);
        x *= x + 33.33f;
        x *= x + x;
        return fract(x);
    }

    float hash21(float2 p) {
        p = fract(p * float2(123.34f, 456.21f));
        p += dot(p, p + float2(45.32f));
        return fract(p.x * p.y);
    }

    float3 hash32(float2 p) {
        float3 q = fract(float3(p.xyx) * float3(0.1031f, 0.1030f, 0.0973f));
        q += dot(q, q.yxz + float3(33.33f));
        return fract((q.xxy + q.yzz) * q.zyx);
    }

    float vnoise(float2 p) {
        float2 i = floor(p);
        float2 f = fract(p);
        f = f * f * (3.0f - 2.0f * f);
        float a = hash21(i);
        float b = hash21(i + float2(1.0f, 0.0f));
        float c = hash21(i + float2(0.0f, 1.0f));
        float d = hash21(i + float2(1.0f, 1.0f));
        return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
    }

    float fbm(float2 p, int oct) {
        float s = 0.0f;
        float a = 0.5f;
        for (int i = 0; i < oct; ++i) {
            s += a * vnoise(p);
            p = p * 2.03f + float2(17.1f, 9.2f);
            a *= 0.5f;
        }
        return s;
    }

    // ------------------------------ depth / view-space ------------------------------
    float linDepth(float z, constant SSRParams &p) {
        float den = (p.reversedZ != 0u) ? (p.nearZ + z * (p.farZ - p.nearZ))
                                        : (p.farZ - z * (p.farZ - p.nearZ));
        return (p.nearZ * p.farZ) / max(den, 1e-5f);
    }

    bool isSky(float z, constant SSRParams &p) {
        return (p.reversedZ != 0u) ? (z <= 1e-6f) : (z >= 0.999999f);
    }

    float fetchDepth(depth2d<float, access::read> d, float2 uv) {
        float2 sz = float2(float(d.get_width()), float(d.get_height()));
        float2 c = clamp(uv * sz, float2(0.0f), sz - float2(1.0f));
        return d.read(uint2(c));
    }

    float3 viewPos(float2 uv, float L, constant SSRParams &p) {
        float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
        float tx = p.tanHalfFovY * p.aspect;
        return float3(ndc.x * tx * L, ndc.y * p.tanHalfFovY * L, -L);
    }

    float3 posAt(depth2d<float, access::read> d, float2 uv, constant SSRParams &p) {
        float2 u = clamp(uv, float2(0.0f), float2(1.0f));
        return viewPos(u, linDepth(fetchDepth(d, u), p), p);
    }

    float rayDiff(float3 O, float3 R, float t, depth2d<float, access::read> d,
                  constant SSRParams &p, thread float2 &uvOut, thread bool &valid) {
        float3 Q = O + R * t;
        float L = -Q.z;
        valid = false;
        uvOut = float2(0.0f);
        if (L < p.nearZ) return -1.0f;
        float tx = p.tanHalfFovY * p.aspect;
        float2 ndc = float2(Q.x / (L * tx), Q.y / (L * p.tanHalfFovY));
        uvOut = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
        if (uvOut.x < 0.0f || uvOut.y < 0.0f || uvOut.x >= 1.0f || uvOut.y >= 1.0f) return -1.0f;
        valid = true;
        return L - linDepth(fetchDepth(d, uvOut), p);
    }

    // Thu phản chiếu từ chuỗi mip: bán kính theo độ nhám, kéo dài theo chiều dọc (đặc trưng đường ướt).
    float3 gatherRefl(texture2d<float, access::sample> src, float2 hitUV, float radPx,
                      float stretch, float jit, constant SSRParams &p)
    {
        constexpr sampler smp(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
        float2 inv = 1.0f / float2(float(src.get_width()), float(src.get_height()));
        float lod = clamp(log2(max(radPx * sqrt(stretch) * 0.6f, 1.0f)), 0.0f, p.maxLod);
        float3 acc = float3(0.0f);
        float wsum = 0.0f;
        for (int i = 0; i < 8; ++i) {
            float fi = (float(i) + 0.5f) / 8.0f;
            float r = sqrt(fi);
            float a = float(i) * 2.39996323f + jit * 6.2831853f;
            float2 o = float2(cos(a) * r, sin(a) * r * stretch) * radPx;
            float w = 1.0f - 0.5f * fi;
            acc += src.sample(smp, hitUV + o * inv, level(lod)).rgb * w;
            wsum += w;
        }
        return acc / wsum;
    }

    // ------------------------------ PASS 1: wet asphalt + SSR ------------------------------
    // ------------------------------ hạt nước đọng trên sơn xe ------------------------------
    // Dựng lại kiểu "Vehicle Raindrops" của QuantV: hạt tròn nhỏ bám trên thân xe, khúc xạ ngược, điểm sáng + viền tối.
    // Hạt đứng yên (không trượt), số hạt tăng dần theo lượng mưa và giảm dần khi tạnh (density đã nhân rain, 1-drain).
    DropOut carBeads(float2 st, float cols, float seed, float density, float sz) {
        DropOut o;
        o.off = float2(0.0f); o.mask = 0.0f; o.trail = 0.0f; o.spec = 0.0f; o.rim = 0.0f;
        float2 sc = st * cols;
        float2 id = floor(sc);
        float2 l = fract(sc);
        float3 r = hash32(id + float2(seed * 19.7f, seed * 4.3f));
        if (r.x > density) return o;
        float rad = sz * (0.20f + 0.80f * r.y * r.y * r.y);          // nhiều hạt nhỏ, ít hạt to
        float2 pos = float2(0.5f) + (r.yz - 0.5f) * (1.0f - 2.0f * rad);
        float2 nn = (l - pos) / rad;
        nn.y /= (1.0f + 0.10f * r.z);                                // hạt hơi bầu dọc
        nn.x /= (1.0f + 0.12f * clamp(nn.y, -1.0f, 1.0f));           // đáy hạt phình ra do trọng lực
        float nl = length(nn);
        float m = 1.0f - smoothstep(0.86f, 1.0f, nl);
        if (m <= 0.0f) return o;
        if (nl > 1.0f) nn /= nl;
        nl = min(nl, 1.0f);
        float hz = sqrt(max(0.0f, 1.0f - nl * nl));
        float3 N = normalize(float3(nn, hz));
        float3 L = normalize(float3(-0.5f, -0.6f, 0.62f));
        o.mask = m;
        o.off  = -nn * (rad / cols) * 4.0f * m;                      // khúc xạ ngược (đảo ảnh)
        float hl  = pow(saturate(dot(N, L)), 40.0f);
        float lit = 0.5f + 0.5f * dot(normalize(nn + 1e-4f), L.xy * -1.0f);
        o.spec = saturate(hl + smoothstep(0.75f, 0.95f, nl) * 0.10f * lit * lit) * m;
        o.rim  = saturate(smoothstep(0.45f, 0.95f, nl) * (0.35f + 0.65f * (1.0f - lit)) * 1.3f) * m;
        return o;
    }

    kernel void ssr(texture2d<float, access::sample> src   [[texture(0)]],
                    depth2d<float, access::read>    depth [[texture(1)]],
                    texture2d<float, access::write> dst   [[texture(2)]],
                    texture2d<float, access::read>  hist  [[texture(3)]],
                    constant SSRParams &p                 [[buffer(0)]],
                    uint2 gid                             [[thread_position_in_grid]])
    {
        uint W = src.get_width();
        uint H = src.get_height();
        if (gid.x >= W || gid.y >= H) return;
        float2 size = float2(float(W), float(H));
        float2 uv = (float2(gid) + 0.5f) / size;

        float4 base = src.read(gid);

        // ---- khử răng cưa viền vật thể (FXAA nhẹ, chỉ tại biên độ sâu => viền xe/vật thể, không làm mờ HUD) ----
        if (p.aa > 0.01f) {
            float2 dszA = float2(float(depth.get_width()), float(depth.get_height()));
            float2 uvA = (floor(clamp(uv * dszA, float2(0.0f), dszA - float2(1.0f))) + 0.5f) / dszA;
            float2 dtA = 1.0f / dszA;
            float lzC = linDepth(fetchDepth(depth, uvA), p);
            float lzL = linDepth(fetchDepth(depth, uvA + float2(-dtA.x, 0.0f)), p);
            float lzR = linDepth(fetchDepth(depth, uvA + float2( dtA.x, 0.0f)), p);
            float lzU = linDepth(fetchDepth(depth, uvA + float2(0.0f, -dtA.y)), p);
            float lzD = linDepth(fetchDepth(depth, uvA + float2(0.0f,  dtA.y)), p);
            float dzA = max(max(fabs(lzC - lzL), fabs(lzC - lzR)), max(fabs(lzC - lzU), fabs(lzC - lzD)));
            float edgeA = smoothstep(0.04f, 0.10f, dzA / max(lzC, 1.0f));        // chênh độ sâu tương đối => biên vật thể
            if (edgeA > 0.01f) {
                int2 gi = int2(gid);
                int2 mx2 = int2(int(W) - 1, int(H) - 1);
                float3 cN = src.read(uint2(clamp(gi + int2(0, -1), int2(0), mx2))).rgb;
                float3 cS = src.read(uint2(clamp(gi + int2(0,  1), int2(0), mx2))).rgb;
                float3 cE = src.read(uint2(clamp(gi + int2( 1, 0), int2(0), mx2))).rgb;
                float3 cW = src.read(uint2(clamp(gi + int2(-1, 0), int2(0), mx2))).rgb;
                float lN = luma(cN), lS = luma(cS), lE = luma(cE), lW = luma(cW), lM = luma(base.rgb);
                float lMax = max(max(max(lN, lS), max(lE, lW)), lM);
                float lMin = min(min(min(lN, lS), min(lE, lW)), lM);
                if (lMax - lMin > 0.035f) {                                       // chỉ khi viền có tương phản thật
                    float2 gdir = float2(lE - lW, lS - lN);                        // hướng gradient (vuông góc với viền)
                    float2 edir = float2(-gdir.y, gdir.x);                         // hướng dọc theo viền
                    edir /= max(length(edir), 1e-4f);
                    float2 pxA = 1.0f / size;
                    constexpr sampler smpA(coord::normalized, address::clamp_to_edge, filter::linear);
                    float3 s1 = src.sample(smpA, uv + edir * pxA * 0.5f, level(0.0f)).rgb;
                    float3 s2 = src.sample(smpA, uv - edir * pxA * 0.5f, level(0.0f)).rgb;
                    float3 s3 = src.sample(smpA, uv + edir * pxA * 1.5f, level(0.0f)).rgb;
                    float3 s4 = src.sample(smpA, uv - edir * pxA * 1.5f, level(0.0f)).rgb;
                    float3 sm = (base.rgb * 2.0f + s1 + s2 + (s3 + s4) * 0.5f) / 5.0f;
                    float lSm = luma(sm);
                    if (lSm >= lMin - 0.02f && lSm <= lMax + 0.02f) {              // không để vầng sáng/tối lạ
                        base.rgb = mix(base.rgb, sm, saturate(p.aa * edgeA));
                    }
                }
                // ---- ổn định theo thời gian: hòa ảnh khung trước (đã kẹp theo màu 3x3 lân cận khung này => không bóng ma) ----
                if (p.aaHist > 0.5f) {
                    float3 nmn = float3(1e4f);
                    float3 nmx = float3(-1e4f);
                    for (int ty = -1; ty <= 1; ++ty) {
                        for (int tx = -1; tx <= 1; ++tx) {
                            float3 tc = src.read(uint2(clamp(gi + int2(tx, ty), int2(0), mx2))).rgb;
                            nmn = min(nmn, tc);
                            nmx = max(nmx, tc);
                        }
                    }
                    float3 hc = clamp(hist.read(gid).rgb, nmn, nmx);
                    base.rgb = mix(base.rgb, hc, saturate(0.80f * p.aa * edgeA));
                }
            }
        }
        dst.write(base, gid);

        float2 dsz = float2(float(depth.get_width()), float(depth.get_height()));
        float2 uvD = (floor(clamp(uv * dsz, float2(0.0f), dsz - float2(1.0f))) + 0.5f) / dsz;
        float z0 = fetchDepth(depth, uvD);
        if (isSky(z0, p)) return;
        float L0 = linDepth(z0, p);
        float3 P0 = viewPos(uvD, L0, p);
        // bán kính lấy mẫu (texel depth) tự co giãn theo mức Frame Scaling
        float rN = clamp(floor(dsz.y / 360.0f + 0.5f), 2.0f, 6.0f);
        float2 dt = rN / dsz;
        float3 Pr = posAt(depth, uvD + float2(dt.x, 0.0f), p);
        float3 Pl = posAt(depth, uvD - float2(dt.x, 0.0f), p);
        float3 Pd = posAt(depth, uvD + float2(0.0f, dt.y), p);
        float3 Pu = posAt(depth, uvD - float2(0.0f, dt.y), p);
        float lim = -0.9f * p.farZ;
        if (Pr.z < lim || Pl.z < lim || Pd.z < lim || Pu.z < lim) return;

        float dzxR = fabs(Pr.z - P0.z);
        float dzxL = fabs(P0.z - Pl.z);
        float dzyD = fabs(Pd.z - P0.z);
        float dzyU = fabs(P0.z - Pu.z);

        float edgeJ = 0.14f * L0 + 0.08f;
        if (min(dzxR, dzxL) > edgeJ || min(dzyD, dzyU) > edgeJ) return;

        // cả hai phía liền mạch: lấy sai phân trung tâm (làm phẳng bậc thang);
        // một phía là biên vật thể: chỉ lấy phía còn lại
        float3 dx = (max(dzxR, dzxL) < edgeJ) ? (Pr - Pl) : ((dzxR < dzxL) ? (Pr - P0) : (P0 - Pl));
        float3 dy = (max(dzyD, dzyU) < edgeJ) ? (Pd - Pu) : ((dzyD < dzyU) ? (Pd - P0) : (P0 - Pu));
        float3 nraw = cross(dy, dx);
        float nlen = length(nraw);
        if (nlen < 1e-8f) return;
        float3 N = nraw / nlen;
        float3 V = normalize(P0);
        if (dot(N, -V) < 0.0f) N = -N;

        // ---- phân loại bề mặt: sơn xe cong (carMinN..carMaxN) / mặt đường phẳng (> carMaxN) ----
        float ny = N.y;
        float roadHigh = smoothstep(p.carMaxN - 0.05f, p.carMaxN + 0.05f, ny);
        float paintMid = (1.0f - smoothstep(p.carMaxN - 0.08f, p.carMaxN + 0.05f, ny)) *
                         smoothstep(-0.55f, -0.18f, ny) * 0.90f +
                         smoothstep(p.carMinN, p.carMinN + 0.08f, ny) * (1.0f - roadHigh);
        float lumB = luma(base.rgb);
        float mx = max(base.r, max(base.g, base.b));
        float mn = min(base.r, min(base.g, base.b));
        float satur = (mx - mn) / max(mx, 1e-3f);
        float roadness = (1.0f - smoothstep(0.20f, 0.40f, satur)) * (1.0f - smoothstep(0.45f, 0.75f, lumB));
        float roadW = roadHigh * roadness;
        float paintW = saturate(paintMid + roadHigh * (1.0f - roadness) * 0.35f);
        float sh = mix(p.sharp * 0.15f, p.sharp, saturate(paintW));   // đường không thành gương khi tạnh mưa

        // ---- cân màu sơn bạc/xám: hạn chế thân xe bị chìm và ám xanh trong cảnh giông ----
        // Chỉ tác động vùng bề mặt cong ít bão hòa, không nâng kính/đèn hay màu sơn rực.
        float neutralPaint = 1.0f - smoothstep(0.10f, 0.25f, satur);
        float midTonePaint = smoothstep(0.08f, 0.22f, lumB) * (1.0f - smoothstep(0.58f, 0.78f, lumB));
        float silverMask = saturate(paintW) * neutralPaint * midTonePaint;
        float neutralLuma = luma(base.rgb);
        float3 neutralSilver = mix(base.rgb, float3(neutralLuma), 0.18f);
        neutralSilver = min(neutralSilver * 1.10f + float3(0.008f), float3(1.0f));
        base.rgb = mix(base.rgb, neutralSilver, silverMask);
        if (silverMask > 0.001f) dst.write(base, gid);

        // ---- hạt mưa đọng trên thân xe (chỉ vùng sơn cong; số hạt theo mưa hiện tại) ----
        float carRainK = saturate(p.rain) * (1.0f - saturate(p.drain)) * saturate(p.quantMix);
        float carPaint = smoothstep(0.45f, 0.85f, paintW);
        if (carRainK > 0.02f && carPaint > 0.02f) {
            float aspC = size.x / size.y;
            float2 stC = float2(uv.x * aspC, uv.y);
            float qsC = max(0.3f, p.quantSize);
            float wA = 1.0f - smoothstep(6.0f, 12.0f, L0);            // xe gần: hạt to
            float wC = smoothstep(14.0f, 28.0f, L0);                  // xe xa: hạt li ti
            float wB = saturate(1.0f - wA - wC);
            DropOut cA = DropOut{float2(0.0f), 0.0f, 0.0f, 0.0f, 0.0f};
            DropOut cB = cA;
            DropOut cC = cA;
            if (wA > 0.01f) cA = carBeads(stC, 22.0f,  11.0f, 0.55f * carRainK, 0.34f * qsC);
            if (wB > 0.01f) cB = carBeads(stC, 48.0f,  12.0f, 0.65f * carRainK, 0.32f * qsC);
            if (wC > 0.01f) cC = carBeads(stC, 100.0f, 13.0f, 0.70f * carRainK, 0.30f * qsC);
            float cm   = max(cA.mask * wA, max(cB.mask * wB, cC.mask * wC));
            float2 co  = cA.off * wA + cB.off * wB + cC.off * wC;
            float cs   = max(cA.spec * wA, max(cB.spec * wB, cC.spec * wC));
            float cr   = max(cA.rim * wA, max(cB.rim * wB, cC.rim * wC));
            if (cm > 0.001f) {
                constexpr sampler smpCar(coord::normalized, address::clamp_to_edge, filter::linear);
                float2 offC = float2(co.x / aspC, co.y) * carPaint;
                float3 refrC = src.sample(smpCar, uv + offC, level(0.0f)).rgb;
                float3 colC = mix(base.rgb, refrC, saturate(cm * 0.80f * carPaint));
                colC *= 1.0f - cr * 0.28f * carPaint;
                colC *= 1.0f + 0.05f * cm * carPaint;
                colC += float3(cs * carPaint * 0.70f);                // điểm sáng phản chiếu trên hạt nước
                base.rgb = colC;
                dst.write(base, gid);
            }
        }
        if (roadW + paintW < 0.01f) return;

        // ---- puddle mask: độ tối luminance + FBM ----
        float2 wp = float2(P0.x, P0.z);
        float darkness = 1.0f - smoothstep(0.06f, 0.35f, lumB);
        float lowN = fbm(wp * 0.40f + float2(3.1f, 7.7f), 4);
        float mval = 0.55f * darkness + 0.75f * lowN;
        float thr = mix(1.05f, 0.45f, saturate(p.puddleAmount));
        float puddle = smoothstep(thr - 0.10f, thr + 0.10f, mval);   // vũng có ranh giới rõ hơn như ảnh mẫu, mép vẫn mềm

        // ---- nhựa đường ẩm: tối hơn + tương phản hơn ----
        float wetK = roadW * mix(1.0f, 1.25f, puddle);
        float3 c = base.rgb * (1.0f - p.wetDark * wetK);
        c = max((c - float3(0.20f)) * (1.0f + p.wetContrast * wetK) + float3(0.20f), float3(0.0f));
        float3 wetBase = c;
        if (roadW > 0.01f) dst.write(float4(wetBase, base.a), gid);

        // ---- micro-bump: chỉ trên mặt đường phẳng, vũng nước gần như gương ----
        float rough = roadW * (1.0f - puddle);
        float distFadeN = 1.0f - smoothstep(18.0f, 70.0f, L0);
        float3 Nr = N;
        if (roadW > 0.01f) {
            uint k = uint(clamp(floor(size.y / dsz.y + 0.5f), 1.0f, 3.0f));
            uint xl = (gid.x > k) ? gid.x - k : 0u;
            uint xr = min(gid.x + k, W - 1u);
            uint yu = (gid.y > k) ? gid.y - k : 0u;
            uint yd = min(gid.y + k, H - 1u);
            float gx = luma(src.read(uint2(xr, gid.y)).rgb) - luma(src.read(uint2(xl, gid.y)).rgb);
            float gy = luma(src.read(uint2(gid.x, yd)).rgb) - luma(src.read(uint2(gid.x, yu)).rgb);
            float2 gradTex = float2(gx, gy);

            float2 fp = wp * 14.0f;
            float eps = 0.05f;
            float h0 = fbm(fp, 4);
            float2 gradN = float2(fbm(fp + float2(eps, 0.0f), 4) - h0,
                                  fbm(fp + float2(0.0f, eps), 4) - h0) / eps;
            float cell = L0 * 2.0f * p.tanHalfFovY / min(size.y, dsz.y) * 14.0f / max(fabs(dot(N, V)), 0.15f);
            float noiseFade = 1.0f - smoothstep(0.35f, 0.90f, cell);
            float2 g = gradTex * 3.0f + gradN * 0.35f * noiseFade;
            float amp = min(p.roadRough * 0.72f * rough * distFadeN, 0.060f)
                      + min(0.035f * puddle * roadW, 0.007f);
            amp *= mix(1.0f, 0.30f, sh);   // sau mưa: mặt đường láng hơn => phản chiếu rõ

            // hạt lấp lánh: nơi texture đường có tương phản cục bộ cao sẽ bắt sáng bầu trời (đường sần ướt)
            float contrastL = length(gradTex) / (lumB + 0.06f);
            float spark = smoothstep(0.30f, 0.90f, contrastL) * rough * distFadeN * p.sparkle
                        * (1.0f - smoothstep(0.25f, 0.60f, lumB));
            if (spark > 0.001f) {
                constexpr sampler smpK(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
                float kLod = min(4.0f, p.maxLod);
                float3 skc = (src.sample(smpK, float2(0.25f, 0.06f), level(kLod)).rgb
                            + src.sample(smpK, float2(0.50f, 0.06f), level(kLod)).rgb
                            + src.sample(smpK, float2(0.75f, 0.06f), level(kLod)).rgb) / 3.0f;
                skc = max(mix(skc, float3(luma(skc)), 0.5f), float3(0.30f));
                wetBase += skc * spark * 0.8f;
                dst.write(float4(wetBase, base.a), gid);
            }

            float3 upv = (fabs(N.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
            float3 T = normalize(cross(upv, N));
            float3 B = cross(N, T);
            Nr = normalize(N + (T * g.x + B * g.y) * amp);
        }

        float3 R = reflect(V, Nr);
        if (R.z > -0.02f) return;
        float dirFade = smoothstep(0.02f, 0.25f, -R.z);
        float surfFade = 1.0f - smoothstep(p.maxDistance, p.maxDistance * 2.5f, L0);
        float cosT = saturate(dot(Nr, -V));
        float F = p.f0 + (1.0f - p.f0) * pow(1.0f - cosT, 5.0f);
        F += paintW * 0.055f;                                  // clearcoat sơn xe rõ hơn một chút
        float steepK = mix(0.5f, 1.0f, smoothstep(0.20f, 0.30f, ny));
        float surfW = roadW * mix(1.0f, 1.3f, puddle) + paintW * 0.9f * steepK;
        if (F * p.intensity * surfW * dirFade * surfFade < 0.002f) return;

        float jitter = fract(52.9829189f * fract(dot(float2(gid), float2(0.06711056f, 0.00583715f))));
        float3 O = P0 + N * (0.01f * L0 + 0.02f);
        float stepLen = max(0.035f, L0 * 0.009f);
        float t = stepLen * jitter;
        float prevT = 0.0f;
        bool hit = false;
        float2 hitUV = float2(0.0f);
        float hitT = 0.0f;

        for (uint i = 0u; i < p.maxSteps; ++i) {
            prevT = t;
            t += stepLen;
            stepLen *= 1.045f;
            if (t > p.maxDistance) break;
            float2 uvQ;
            bool ok;
            float diff = rayDiff(O, R, t, depth, p, uvQ, ok);
            if (!ok) break;
            float thick = p.thickness + stepLen * 0.75f;
            if (diff > 0.0f && diff < thick) {
                float lo = prevT;
                float hi = t;
                for (int j = 0; j < 5; ++j) {
                    float mid = 0.5f * (lo + hi);
                    float2 uvM;
                    bool okM;
                    float dm = rayDiff(O, R, mid, depth, p, uvM, okM);
                    if (okM && dm > 0.0f) hi = mid; else lo = mid;
                }
                float2 uvH;
                bool okH;
                float finalDiff = rayDiff(O, R, hi, depth, p, uvH, okH);
                // Reject false hits on depth edges: these commonly create long horizontal/diagonal bands.
                float hitTolerance = max(p.thickness * 1.5f, 0.06f) + 0.006f * hi;
                if (okH && finalDiff > 0.0f && finalDiff < hitTolerance) {
                    hit = true;
                    hitUV = uvH;
                    hitT = hi;
                }
                break;
            }
        }

        float3 refl = float3(0.0f);
        float strength = 0.0f;
        float roadCap = mix(p.roadMaxRefl, 0.60f, sh);
        float puddleCap = mix(p.puddleMaxRefl, 0.88f, sh);
        float paintCap = mix(0.42f, 0.78f, sh);   // tăng lượng phản chiếu trên clearcoat để màu môi trường hiện rõ hơn trên sơn xe
        float maxStr = mix(mix(roadCap, puddleCap, puddle * roadW), paintCap, saturate(paintW));
        float fineN = fbm(wp * 2.3f + float2(11.7f, 4.3f), 3);
        float damp = mix(mix(0.30f, 0.80f, sh), 1.0f, smoothstep(0.30f, 0.70f, 0.6f * lowN + 0.4f * fineN));   // loang lổ: chỗ ẩm nhiều / ít
        damp = mix(damp, 1.0f, puddle);                    // vũng nước luôn ẩm đều, không loang
        float roadK = mix(1.0f, mix(0.5f, 0.95f, sh), saturate(roadW * (1.0f - puddle)));   // chỉ giảm phản xạ trên đường khô-ẩm; vũng và sơn xe giữ nguyên
        float baseStr = min(saturate(F * p.intensity * surfW * roadK * mix(1.0f, damp, roadW)), maxStr) * dirFade * surfFade;

        float nearK = 0.0f;   // vật gần trên phần nhựa ẩm thường: tăng độ rõ phản chiếu
        float puddleNearK = 0.0f; // vật gần trong vũng: giữ màu xe và làm bóng xe rõ hơn, cảnh xa vẫn mờ
        if (hit) {
            float objectNear = 1.0f - smoothstep(8.0f, mix(32.0f, 70.0f, sh), hitT);
            nearK = objectNear * saturate(roadW) * (1.0f - puddle);   // vật gần trên nhựa ẩm
            puddleNearK = objectNear * saturate(roadW) * puddle;      // xe gần phản chiếu rõ trong vũng nước
            float2 e2 = min(hitUV, float2(1.0f) - hitUV);
            float edgeFade = smoothstep(0.0f, 0.10f, min(e2.x, e2.y));
            float distFade = 1.0f - smoothstep(p.fadeDistance, p.maxDistance, hitT * mix(1.0f, 0.6f, sh));
            float dampN = mix(damp, 1.0f, nearK);
            float roadKN = mix(roadK, 1.0f, nearK);
            float capN = mix(maxStr, puddleCap, max(nearK * 0.20f, puddleNearK));
            float baseN = min(saturate(F * p.intensity * surfW * roadKN * mix(1.0f, dampN, roadW)), capN) * dirFade * surfFade;
            baseN *= mix(1.0f, 1.18f, puddleNearK); // nhấn nhẹ phản chiếu xe trong vũng
            strength = baseN * edgeFade * distFade;
            if (strength <= 0.002f) return;

            // bán kính mờ (pixel): nền + theo khoảng cách + theo độ nhám hạt nhựa
            float pk = saturate(paintW);                        // xe giữ độ nét như bản gốc (1.5 / 0.12), đường dùng độ mờ mới
            float rr = (mix(p.blurBase, 1.5f, pk) + mix(p.blurDist, 0.12f, pk) * hitT) * size.y * 0.002f;
            rr *= mix(1.0f, 0.14f, puddle * roadW);            // vũng nước: bóng xe rõ và ít nhòe hơn
            rr *= mix(1.0f, 0.75f, nearK);                     // bóng xe/vật gần trên đường: nét như vũng nước
            rr *= mix(1.0f, 0.38f, saturate(paintW));          // sơn xe: giảm blur mạnh hơn, giữ chi tiết màu sơn và phản chiếu
            rr *= 1.0f + 0.6f * rough * (1.0f - nearK) * p.roadRough;   // nhựa sần: tán xạ rộng hơn (vật gần thì không)
            rr *= mix(1.0f, 0.16f, sh);                  // sau mưa: phản chiếu xe/đường nét hơn
            rr = clamp(rr, 1.0f, 56.0f);
            float stretch = 1.0f + (p.streak - 1.0f) * roadW * (1.0f - 0.85f * puddle) * (1.0f - 0.85f * nearK) * (1.0f - 0.85f * sh);
            refl = gatherRefl(src, hitUV, rr, stretch, jitter, p);
        } else {
            // tia thoát lên trời: vũng nước phản chiếu màu bầu trời
            float skyAmt = roadW * mix(0.40f, 1.0f, puddle);
            if (skyAmt < 0.05f || R.y < 0.12f) return;
            float skyY = 0.06f * size.y;
            constexpr sampler smpS(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
            float skLod = min(4.0f, p.maxLod);
            float3 sk = src.sample(smpS, float2(0.25f, 0.06f), level(skLod)).rgb
                      + src.sample(smpS, float2(0.50f, 0.06f), level(skLod)).rgb
                      + src.sample(smpS, float2(0.75f, 0.06f), level(skLod)).rgb;
            refl = sk / 3.0f;
            strength = baseStr * 0.55f * skyAmt * smoothstep(0.12f, 0.40f, R.y);
            if (strength <= 0.002f) return;
        }

        // đèn đường / đèn hậu tán xạ lấp lánh trên nhựa sần
        float rl = luma(refl);
        float glint = smoothstep(0.65f, 1.10f, rl);
        refl *= 1.0f + 0.65f * glint * rough;
        strength = saturate(strength * (1.0f + 0.25f * glint * rough));

        float rlum = luma(refl);
        float3 reflRoad = mix(float3(rlum), refl, 0.68f) * mix(0.82f, 0.96f, glint);   // giảm bão hoà + hơi tối, đèn sáng vẫn lấp lánh
        refl = mix(refl, reflRoad, saturate(rough) * (1.0f - 0.85f * nearK));         // chỉ áp cho nhựa đường sần; bóng xe giữ màu, vũng nước giữ nguyên
        strength *= 1.0f - 0.48f * rough * (1.0f - nearK);
        strength *= 1.0f - 0.25f * (1.0f - glint) * rough * (1.0f - sh);        // vùng không có nguồn sáng: phản chiếu mờ nhạt hơn (trừ vật gần)
        dst.write(float4(mix(wetBase, refl, strength), base.a), gid);
    }

    // ------------------------------ giọt mưa ------------------------------
    float slideX(float y, float r1, float r3) {
        return 0.5f + (r1 - 0.5f) * 0.3f + 0.07f * sin(y * 5.0f + r3 * 6.283f) + 0.02f * sin(y * 17.0f + r1 * 9.0f);
    }

    // Giọt lớn trượt từ trên xuống, có vệt nước và hạt li ti phía sau
    DropOut slideLayer(float2 st, float t, float cols, float seed, float density) {
        DropOut o;
        o.off = float2(0.0f); o.mask = 0.0f; o.trail = 0.0f; o.spec = 0.0f; o.rim = 0.0f;

        float2 sc = float2(st.x * cols, st.y * cols * 0.5f);
        sc.y += hash11(floor(sc.x) + seed * 13.7f) * 20.0f;
        float2 id = floor(sc);
        float2 l = float2(fract(sc.x), fract(sc.y) * 2.0f);
        float3 r = hash32(id + float2(seed * 17.3f, seed * 5.1f));
        if (r.x > density) return o;

        float R0 = 0.11f + 0.07f * r.y;
        float life = fract(t * (0.035f + 0.05f * r.y) + r.z);
        float s = saturate(life + 0.035f * sin(life * 34.0f + r.z * 6.283f));
        float py = mix(0.35f, 1.65f, s);
        float grow = smoothstep(0.0f, 0.06f, life) * (1.0f - smoothstep(0.93f, 1.0f, life));
        float rad = R0 * grow;
        if (rad < 0.012f) return o;
        float tf = 1.0f - smoothstep(0.85f, 1.0f, life);
        float3 L = normalize(float3(-0.5f, -0.6f, 0.62f));

        float px = slideX(py, r.y, r.z);
        float2 dv = l - float2(px, py);
        float dd = length(dv * float2(1.0f, 0.85f)) / rad;
        float2 nn = dv / rad;
        float nl = length(nn);
        if (nl > 1.0f) nn /= nl;
        nl = min(nl, 1.0f);
        float hz = sqrt(max(0.0f, 1.0f - nl * nl));
        float m = 1.0f - smoothstep(0.80f, 1.0f, dd);
        o.mask = m;
        o.off = -nn * (rad / cols) * 1.7f * m;
        o.spec = pow(saturate(dot(normalize(float3(nn, hz)), L)), 60.0f) * m;
        o.rim = smoothstep(0.6f, 1.0f, nl) * m;

        if (l.y < py && l.y > 0.35f) {
            float t01 = (l.y - 0.35f) / max(py - 0.35f, 0.02f);
            float xt = slideX(l.y, r.y, r.z);
            float cd = l.x - xt;
            float w = R0 * mix(0.10f, 0.42f, t01);
            float tm = (1.0f - smoothstep(0.3f * w, w, fabs(cd))) * smoothstep(0.0f, 0.3f, t01) * tf;
            o.trail = tm;
            o.off.x += -(cd / max(w, 1e-3f)) * tm * (w / cols) * 0.4f;

            // hạt nước li ti nằm dọc đường trượt
            float rowsN = 9.0f;
            float rowId = floor(l.y * rowsN);
            float3 hb = hash32(float2(rowId + id.x * 31.0f + seed * 3.0f, id.y * 17.0f + 5.0f));
            if (hb.x > 0.4f) {
                float by = (rowId + 0.25f + 0.5f * hb.y) / rowsN;
                if (by < py - 0.6f * R0 && by > 0.4f) {
                    float br = max(R0 * (0.14f + 0.16f * hb.z) * tf, 1e-3f);
                    float2 bp = float2(slideX(by, r.y, r.z) + (hb.z - 0.5f) * R0 * 0.9f, by);
                    float2 bv = l - bp;
                    float bm = 1.0f - smoothstep(0.7f, 1.0f, length(bv) / br);
                    if (bm > 0.0f) {
                        float2 bn = bv / br;
                        float bl = length(bn);
                        if (bl > 1.0f) bn /= bl;
                        bl = min(bl, 1.0f);
                        float bh = sqrt(max(0.0f, 1.0f - bl * bl));
                        o.off += -bn * (br / cols) * 1.7f * bm;
                        o.mask = max(o.mask, bm);
                        o.spec = max(o.spec, pow(saturate(dot(normalize(float3(bn, bh)), L)), 60.0f) * bm);
                        o.rim = max(o.rim, smoothstep(0.6f, 1.0f, bl) * bm);
                    }
                }
            }
        }
        return o;
    }

    // Giọt nhỏ bám tại chỗ, thỉnh thoảng rung nhẹ
    DropOut staticLayer(float2 st, float t, float cols, float seed, float density, float sz) {
        DropOut o;
        o.off = float2(0.0f); o.mask = 0.0f; o.trail = 0.0f; o.spec = 0.0f; o.rim = 0.0f;

        float2 sc = st * cols;
        float2 id = floor(sc);
        float2 l = fract(sc);
        float3 r = hash32(id + float2(seed * 11.1f, seed * 3.7f));
        if (r.x > density) return o;

        float life = 0.5f + 0.5f * sin(t * (0.04f + 0.08f * r.y) * 6.283f + r.z * 6.283f);
        float vis = 0.8f + 0.2f * smoothstep(0.2f, 0.55f, life);
        float shake = pow(saturate(sin(t * 1.3f + r.x * 60.0f)), 6.0f);
        float2 jit = 0.04f * shake * float2(sin(t * 45.0f + r.y * 50.0f), cos(t * 39.0f + r.z * 50.0f));
        float2 pos = float2(0.5f) + (r.yz - 0.5f) * 0.35f + jit;
        float rad = sz * (0.45f + 0.55f * r.z) * vis;
        if (rad < 0.01f) return o;

        float2 dv = l - pos;
        float2 nn = dv / rad;
        float nl = length(nn);
        float m = 1.0f - smoothstep(0.80f, 1.0f, nl);
        if (nl > 1.0f) nn /= nl;
        nl = min(nl, 1.0f);
        float hz = sqrt(max(0.0f, 1.0f - nl * nl));
        float3 L = normalize(float3(-0.5f, -0.6f, 0.62f));
        o.mask = m;
        o.off = -nn * (rad / cols) * 1.7f * m;
        o.spec = pow(saturate(dot(normalize(float3(nn, hz)), L)), 60.0f) * m;
        o.rim = smoothstep(0.6f, 1.0f, nl) * m;
        return o;
    }

    // ------------------------------ giọt mưa kiểu QuantV ------------------------------
    // Giọt tròn dày đặc, lõi trong, viền sáng (giống đĩa LensRain.png), khúc xạ đảo ngược như thấu kính nước.
    // racing > 0: giọt bị gió thổi bay lên theo chiều dọc, kéo giãn thành vệt (kiểu Racing của QuantV).
    DropOut quantLayer(float2 st, float t, float cols, float seed, float density, float sz, float racing) {
        DropOut o;
        o.off = float2(0.0f); o.mask = 0.0f; o.trail = 0.0f; o.spec = 0.0f; o.rim = 0.0f;

        float2 sc = st * cols;
        sc.y += racing * t * (1.6f + 0.9f * hash11(floor(sc.x) + seed * 7.3f));   // giọt bay lên, mỗi cột tốc độ khác nhau
        sc.x += racing * 0.35f * sin(sc.y * 0.7f + t * 1.7f);                        // lắc ngang nhẹ theo gió
        float2 id = floor(sc);
        float2 l = fract(sc);
        float3 r = hash32(id + float2(seed * 19.7f, seed * 4.3f));
        if (r.x > density) return o;

        // vòng đời: lớn dần -> giữ -> bay hơi/rơi mất
        float life = fract(t * (0.05f + 0.07f * r.y) * (1.0f + 2.0f * racing) + r.z * 7.0f);
        float grow = smoothstep(0.0f, 0.12f, life) * (1.0f - smoothstep(0.80f, 1.0f, life));
        float rad = sz * (0.20f + 0.80f * r.y * r.y * r.y) * grow;   // nhiều giọt nhỏ, ít giọt to
        if (rad < 0.012f) return o;

        float stretch = min(1.12f + 0.25f * r.z + racing * 2.6f * r.y, 0.46f / rad);   // vệt dài theo chiều bay, không vượt ô lưới
        float2 pos = float2(0.5f) + (r.yz - 0.5f) * (1.0f - 2.0f * rad * float2(1.0f, stretch));   // giữ giọt nằm trọn trong ô => không bị cắt thành lưỡi liềm
        float2 dv = (l - pos) * float2(1.0f, 1.0f / stretch);
        float2 nn = dv / rad;
        nn.x /= (1.0f + 0.16f * clamp(nn.y, -1.0f, 1.0f));          // đáy giọt phình ra như giọt nước sệ xuống do trọng lực
        float nl = length(nn);
        float m = 1.0f - smoothstep(0.86f, 1.0f, nl);
        if (m <= 0.0f) return o;
        if (nl > 1.0f) nn /= nl;
        nl = min(nl, 1.0f);
        float hz = sqrt(max(0.0f, 1.0f - nl * nl));
        float3 N = normalize(float3(nn, hz));
        float3 L = normalize(float3(-0.5f, -0.6f, 0.62f));

        o.mask = m;
        o.off  = -nn * (rad / cols) * 4.6f * m;                    // khúc xạ ngược (đảo ảnh), đủ mạnh để thấy ảnh đảo trong giọt
        // điểm sáng chính + viền sáng mảnh ở mép giọt (đặc trưng LensRain)
        float hl   = pow(saturate(dot(N, L)), 48.0f);
        float ring = smoothstep(0.72f, 0.93f, nl) * (1.0f - smoothstep(0.96f, 1.0f, nl));
        float lit  = 0.5f + 0.5f * dot(normalize(nn + 1e-4f), L.xy * -1.0f);
        o.spec = saturate(hl + ring * 0.12f * lit * lit) * m;          // chỉ còn điểm sáng + ánh viền rất nhẹ phía hứng sáng (hết kiểu bong bóng)
        o.rim  = saturate(smoothstep(0.45f, 0.95f, nl) * (0.35f + 0.65f * (1.0f - lit)) * 1.4f) * m;   // viền tối, đậm nhất phía khuất sáng
        // vệt nước phía sau giọt khi bay (racing)
        o.trail = racing * (1.0f - smoothstep(0.0f, 1.0f, fabs(dv.x) / (rad * 0.8f))) * step(0.0f, dv.y) * 0.5f * (1.0f - smoothstep(0.0f, stretch * 1.2f, dv.y / rad));
        return o;
    }

    // ------------------------------ dò mưa của game (lưới 96x54, đọc lại ở CPU) ------------------------------
    kernel void ssr_probe(texture2d<float, access::sample> src [[texture(0)]],
                          device float *outE                   [[buffer(1)]],
                          constant SSRParams &p                [[buffer(0)]],
                          uint2 gid                            [[thread_position_in_grid]])
    {
        if (gid.x >= 96u || gid.y >= 54u) return;
        float2 uv = (float2(gid) + 0.5f) / float2(96.0f, 54.0f);
        float e = 0.0f;
        bool hud = (uv.x < 0.24f && uv.y > 0.78f) || (uv.y < 0.10f && uv.x > 0.78f) || (uv.y > 0.86f && uv.x > 0.70f);
        if (!hud) {
            constexpr sampler s2(coord::normalized, address::clamp_to_edge, filter::linear);
            float2 size = float2(float(src.get_width()), float(src.get_height()));
            float rpx = max(2.0f, p.destreakR * size.y);
            float2 o  = float2(rpx) / size;
            float2 od = o * 0.7071f;
            float lc = luma(src.sample(s2, uv, level(0.0f)).rgb);
            float lL = luma(src.sample(s2, uv + float2(-o.x, 0.0f), level(0.0f)).rgb);
            float lR = luma(src.sample(s2, uv + float2( o.x, 0.0f), level(0.0f)).rgb);
            float lU = luma(src.sample(s2, uv + float2(0.0f, -o.y), level(0.0f)).rgb);
            float lD = luma(src.sample(s2, uv + float2(0.0f,  o.y), level(0.0f)).rgb);
            float a1 = luma(src.sample(s2, uv + float2(-od.x, -od.y), level(0.0f)).rgb);
            float a2 = luma(src.sample(s2, uv + float2( od.x,  od.y), level(0.0f)).rgb);
            float b1 = luma(src.sample(s2, uv + float2( od.x, -od.y), level(0.0f)).rgb);
            float b2 = luma(src.sample(s2, uv + float2(-od.x,  od.y), level(0.0f)).rgb);
            float bg = min(min(max(lL, lR), max(lU, lD)), min(max(a1, a2), max(b1, b2)));
            e = clamp(lc - bg, 0.0f, 0.35f);
        }
        outE[gid.y * 96u + gid.x] = e;
        // độ sáng trung bình mỗi ô: để phát hiện chuyển cảnh/mờ dần khi vào game (không tính là mưa)
        constexpr sampler s0(coord::normalized, address::clamp_to_edge, filter::linear);
        outE[96u * 54u + gid.y * 96u + gid.x] = luma(src.sample(s0, uv, level(0.0f)).rgb);
    }

    // Xoá vệt mưa mảnh sáng của game: lấy "nền" = min của max(từng cặp đối xứng). Đường mảnh sáng (mọi hướng) bị loại,
    // cạnh vật thể thì giữ nguyên. Nét rất sáng (chữ HUD, đèn) được bảo vệ bằng gate theo độ chênh.
    float3 destreakRain(texture2d<float, access::sample> src, float2 uv, float2 size, float3 c,
                        constant SSRParams &p)
    {
        if (p.destreak < 0.01f) return c;
        constexpr sampler s2(coord::normalized, address::clamp_to_edge, filter::linear);
        float rpx = max(2.0f, p.destreakR * size.y);
        float2 o  = float2(rpx) / size;
        float2 od = o * 0.7071f;
        float3 L  = src.sample(s2, uv + float2(-o.x, 0.0f), level(0.0f)).rgb;
        float3 R  = src.sample(s2, uv + float2( o.x, 0.0f), level(0.0f)).rgb;
        float3 U  = src.sample(s2, uv + float2(0.0f, -o.y), level(0.0f)).rgb;
        float3 D  = src.sample(s2, uv + float2(0.0f,  o.y), level(0.0f)).rgb;
        float3 UL = src.sample(s2, uv + float2(-od.x, -od.y), level(0.0f)).rgb;
        float3 DR = src.sample(s2, uv + float2( od.x,  od.y), level(0.0f)).rgb;
        float3 UR = src.sample(s2, uv + float2( od.x, -od.y), level(0.0f)).rgb;
        float3 DL = src.sample(s2, uv + float2(-od.x,  od.y), level(0.0f)).rgb;
        float3 bg = min(min(max(L, R), max(U, D)), min(max(UL, DR), max(UR, DL)));
        float3 diff = max(c - bg, float3(0.0f));
        float gate = 1.0f - smoothstep(0.22f, 0.45f, luma(diff));
        return c - diff * (p.destreak * gate);
    }

    // ------------------------------ PASS 2: refractive raindrops ------------------------------
    kernel void ssr_drops(texture2d<float, access::sample> src [[texture(0)]],
                          texture2d<float, access::write>  dst [[texture(1)]],
                          constant SSRParams &p                [[buffer(0)]],
                          uint2 gid                            [[thread_position_in_grid]])
    {
        uint W = dst.get_width();
        uint H = dst.get_height();
        if (gid.x >= W || gid.y >= H) return;
        float2 size = float2(float(W), float(H));
        float2 uv = (float2(gid) + 0.5f) / size;
        constexpr sampler smp(coord::normalized, address::clamp_to_edge, filter::linear);

        float4 base = src.sample(smp, uv, level(0.0f));

        // giọt mưa chỉ bám 2 bên màn hình, giữa màn hình giữ nguyên trong và nét
        float edge = 1.0f;
        if (p.dropEdge > 0.01f) {
            float ex = fabs(uv.x - 0.5f) * 2.0f;
            edge = smoothstep(p.dropEdge, min(p.dropEdge + 0.22f, 0.99f), ex);
            if (edge < 0.01f) { dst.write(float4(destreakRain(src, uv, size, base.rgb, p), base.a), gid); return; }
        }

        // độ sáng toàn cảnh: nắng gắt -> ẩn giọt mưa; mưa/hoàng hôn/đêm -> hiện rõ
        float gl = 0.0f;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                float2 q = float2(0.2f + 0.3f * float(i), 0.2f + 0.3f * float(j));
                gl += luma(src.sample(smp, q, level(0.0f)).rgb);
            }
        }
        gl /= 9.0f;
        // hết mưa: vùng kính sạch quét từ trên xuống, giọt trượt nhanh dần xuống dưới
        float drn = saturate(p.drain);
        float front = mix(-0.15f, 1.25f, drn);
        float clearK = smoothstep(front - 0.12f, front + 0.12f, uv.y);
        float vis = p.dropStrength * saturate(p.rain) * (1.0f - smoothstep(0.55f, 0.85f, gl)) * edge * clearK;
        if (vis < 0.01f) { dst.write(float4(destreakRain(src, uv, size, base.rgb, p), base.a), gid); return; }
        float night = 1.0f - smoothstep(0.20f, 0.60f, gl);

        float asp = size.x / size.y;
        float2 st = float2(uv.x * asp, uv.y - drn * drn * 1.8f);   // giọt chảy xuống khi hết mưa
        float t = p.time + drn * 3.0f;                              // giọt trượt nhanh hơn lúc thoát nước

        // Khớp video: giọt li ti dày đặc, giọt vừa thưa, giọt lớn trượt rất ít.
        float dd = p.dropDensity;
        float qm = saturate(p.quantMix);
        float ddc = dd * (1.0f - qm);                                    // QuantV = 1.0 thay hẳn giọt cũ; 0 = chỉ giọt cũ; ở giữa = trộn cả hai
        DropOut a = DropOut{float2(0.0f), 0.0f, 0.0f, 0.0f, 0.0f};
        DropOut b = a;
        DropOut c = a;
        DropOut d = a;
        DropOut e = a;
        if (ddc > 0.001f) {                                              // giọt cũ chỉ tính khi còn dùng => nhẹ máy hơn
            a = slideLayer(st, t,  9.0f, 1.0f, 0.040f * ddc);            // giọt lớn trượt
            b = slideLayer(st, t, 22.0f, 2.0f, 0.080f * ddc);            // giọt vừa trượt
            c = staticLayer(st, t, 34.0f, 3.0f, 0.08f * ddc, 0.19f);     // giọt vừa bám
            d = staticLayer(st, t, 60.0f, 4.0f, 0.13f * ddc, 0.22f);     // giọt nhỏ
            e = staticLayer(st, t, 110.0f, 5.0f, 0.16f * ddc, 0.20f);    // giọt li ti
        }
        // lớp giọt kiểu QuantV: 3 cỡ (to / vừa / li ti), cộng dồn vào cùng bộ khúc xạ
        DropOut qa = DropOut{float2(0.0f), 0.0f, 0.0f, 0.0f, 0.0f};
        DropOut qb = qa;
        DropOut qc = qa;
        if (qm > 0.01f) {
            float qs = max(0.3f, p.quantSize);
            qa = quantLayer(st, t,  11.0f, 6.0f, 0.24f * dd * qm, 0.40f * qs, p.quantRacing);
            qb = quantLayer(st, t,  24.0f, 7.0f, 0.32f * dd * qm, 0.34f * qs, p.quantRacing);
            qc = quantLayer(st, t,  52.0f, 8.0f, 0.40f * dd * qm, 0.28f * qs, p.quantRacing * 0.6f);
        }

        float2 off = a.off + b.off + c.off + d.off + e.off + qa.off + qb.off + qc.off;
        float m = max(max(max(a.mask, b.mask), max(c.mask, d.mask)), e.mask);
        m = max(m, max(qa.mask, max(qb.mask, qc.mask)));
        float trail = max(a.trail, b.trail);
        trail = max(trail, max(qa.trail, max(qb.trail, qc.trail)));
        trail = max(trail, drn * 0.6f * m);   // vệt nước khi chảy
        float spec = max(max(max(a.spec, b.spec), max(c.spec, d.spec)), e.spec);
        spec = max(spec, max(qa.spec, max(qb.spec, qc.spec)));
        float rim = max(max(max(a.rim, b.rim), max(c.rim, d.rim)), e.rim);
        rim = max(rim, max(qa.rim, max(qb.rim, qc.rim)));

        float mq = max(qa.mask, max(qb.mask, qc.mask));          // vùng giọt QuantV
        float2 offS = float2(off.x / asp, off.y) * vis;
        float2 suv = uv + offS;
        float3 col = src.sample(smp, suv, level(0.0f)).rgb;
        col = destreakRain(src, suv, size, col, p);

        // vệt nước: mờ nhẹ và tối nhẹ
        float2 px = 1.0f / size;
        float3 blur = (col
                     + src.sample(smp, suv + float2(px.x * 3.0f, 0.0f), level(0.0f)).rgb
                     + src.sample(smp, suv - float2(px.x * 3.0f, 0.0f), level(0.0f)).rgb
                     + src.sample(smp, suv + float2(0.0f, px.y * 3.0f), level(0.0f)).rgb
                     + src.sample(smp, suv - float2(0.0f, px.y * 3.0f), level(0.0f)).rgb) / 5.0f;
        col = mix(col, blur * 0.93f, saturate(trail * (1.0f - m) * 0.8f * vis));
        // lõi giọt QuantV: hơi mờ + sáng lên như đĩa nước trong LensRain.png
        float3 lensCore = blur * 1.12f + float3(0.035f);
        col = mix(col, lensCore, saturate(mq * 0.45f * vis * qm));

        // hình thái giọt: viền tối, lõi sáng nhẹ, điểm sáng phản chiếu
        col *= 1.0f - rim * 0.22f * vis;
        col *= 1.0f + 0.04f * m * vis;
        col += float3(spec * vis * (0.30f + 0.90f * night + 2.5f * p.flashAmt));   // giọt lóe sáng khi chớp

        // sấm chớp: cả khung sáng lên xanh trắng, bầu trời sáng hơn
        float fl = p.flashAmt;
        if (fl > 0.001f) {
            float3 tint = float3(0.78f, 0.86f, 1.0f);
            col = col * (1.0f + 0.9f * fl) + tint * 0.10f * fl * (0.4f + night);
            col += tint * 0.12f * fl * smoothstep(0.55f, 0.0f, uv.y);
        }

        dst.write(float4(col, base.a), gid);
    }
    );
}

#pragma mark - State

static id<MTLDevice>               gDev;
static id<MTLComputePipelineState> gPSO;
static id<MTLComputePipelineState> gPSODrops;
static id<MTLTexture>              gScratch;
static id<MTLTexture>              gScratch2;
static id<MTLTexture>              gHist;        // ảnh khung trước (ổn định viền theo thời gian)
static BOOL                        gHistValid;
static id<MTLTexture>              gDepthCopy;
static os_unfair_lock              gLock = OS_UNFAIR_LOCK_INIT;
static NSMutableArray<id<MTLTexture>> *gCand;
static NSMutableArray<NSNumber *>     *gCandRev;
static volatile uint32_t           gDrawW, gDrawH;
static uint32_t                    gFrame;
static uint32_t                    gSteps = SSR_MAX_STEPS;
static BOOL                        gThermalSkip;
static BOOL                        gLite;
static BOOL                        gHot;
static BOOL                        gDropsUser = YES;   // ssr.ini: drops=0 để tắt tay
static id<MTLComputePipelineState> gPSOProbe;
static id<MTLBuffer>               gProbeBuf[3];
static float                       gPrevE[SSR_PROBE_W * SSR_PROBE_H];
static BOOL                        gHavePrev;
static BOOL                        gMetalHooked;
static char                        kDrawKey;

static BOOL swizzleInstance(Class cls, SEL sel, IMP imp, IMP *orig) {
    if (*orig) return YES;
    Method m = class_getInstanceMethod(cls, sel);
    if (!m) {
        SSRLog(@"swizzle thất bại: -[%s %s] không tồn tại", class_getName(cls), sel_getName(sel));
        return NO;
    }
    IMP old = method_getImplementation(m);
    if (old == imp) return YES;
    *orig = old;
    method_setImplementation(m, imp);
    return YES;
}

#pragma mark - CAMetalLayer: ép framebufferOnly = NO

static void (*orig_setFBO)(id, SEL, BOOL);
static void my_setFBO(id self, SEL _c, BOOL v) {
    orig_setFBO(self, _c, NO);
}

static id (*orig_nextDrawable)(id, SEL);
static id my_nextDrawable(CAMetalLayer *self, SEL _c) {
    if (self.framebufferOnly) {
        self.framebufferOnly = NO;   // layer đã tạo trước khi dylib load
        SSR_LOG_ONCE(@"fallback: ép framebufferOnly=NO trong nextDrawable");
    }
    CGSize s = self.drawableSize;
    gDrawW = (uint32_t)s.width;
    gDrawH = (uint32_t)s.height;
    return orig_nextDrawable(self, _c);
}

static void installLayerHooks(void) {
    Class c = [CAMetalLayer class];
    BOOL a = swizzleInstance(c, @selector(setFramebufferOnly:), (IMP)my_setFBO, (IMP *)&orig_setFBO);
    BOOL b = swizzleInstance(c, @selector(nextDrawable), (IMP)my_nextDrawable, (IMP *)&orig_nextDrawable);
    SSRLog(@"CAMetalLayer hooks: setFramebufferOnly=%d nextDrawable=%d", a, b);
}

static void fixLayerTree(CALayer *l) {
    if ([l isKindOfClass:[CAMetalLayer class]]) {
        CAMetalLayer *m = (CAMetalLayer *)l;
        if (m.framebufferOnly) {
            m.framebufferOnly = NO;
            SSRLog(@"đã sửa framebufferOnly cho CAMetalLayer có sẵn %p", m);
        }
    }
    for (CALayer *s in l.sublayers) fixLayerTree(s);
}

static void fixExistingLayers(void) {
    void (^work)(void) = ^{
        UIApplication *app = UIApplication.sharedApplication;
        if (!app) return;
        for (UIScene *sc in app.connectedScenes) {
            if (![sc isKindOfClass:[UIWindowScene class]]) continue;
            for (UIWindow *w in ((UIWindowScene *)sc).windows) fixLayerTree(w.layer);
        }
    };
    if ([NSThread isMainThread]) work();
    else dispatch_async(dispatch_get_main_queue(), work);
}

#pragma mark - Pipeline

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
           (unsigned long)pso.maxTotalThreadsPerThreadgroup,
           (unsigned long)pso.threadExecutionWidth);
    return pso;
}

static BOOL buildPipeline(void) {
    MTLCompileOptions *opt = [MTLCompileOptions new];
    if (@available(iOS 14.0, *)) opt.languageVersion = MTLLanguageVersion2_3;

    NSError *err = nil;
    id<MTLLibrary> lib = [gDev newLibraryWithSource:ssrShaderSource() options:opt error:&err];
    if (!lib) {
        SSRLog(@"LỖI biên dịch MTLLibrary: %@ (code %ld)\n%@",
               err.localizedDescription, (long)err.code, err.userInfo);
        return NO;
    }
    if (err) SSRLog(@"Cảnh báo khi biên dịch shader: %@", err.localizedDescription);

    gPSO = makePSO(lib, @"ssr");
    if (!gPSO) return NO;
#if SSR_DROPS_ENABLED
    gPSODrops = makePSO(lib, @"ssr_drops");
    if (!gPSODrops) SSRLog(@"Hiệu ứng giọt mưa bị tắt do lỗi pipeline, SSR vẫn chạy bình thường");
#endif
    gPSOProbe = makePSO(lib, @"ssr_probe");
    if (gPSOProbe) {
        for (int i = 0; i < 3; i++)
            gProbeBuf[i] = [gDev newBufferWithLength:SSR_PROBE_W * SSR_PROBE_H * sizeof(float) * 2
                                             options:MTLResourceStorageModeShared];
        if (!gProbeBuf[0] || !gProbeBuf[1] || !gProbeBuf[2]) gPSOProbe = nil;
    }
    if (!gPSOProbe) SSRLog(@"dò mưa tự động không khả dụng: chế độ TỰ ĐỘNG sẽ giữ KÍNH KHÔ để tránh nhận nhầm");
    return YES;
}

#pragma mark - Bắt depth

static BOOL isDepthFmt(MTLPixelFormat f) {
    return f == MTLPixelFormatDepth32Float ||
           f == MTLPixelFormatDepth16Unorm ||
           f == MTLPixelFormatDepth32Float_Stencil8;
}

static BOOL sizeMatches(NSUInteger w, NSUInteger h, NSUInteger cw, NSUInteger ch) {
    if (!w || !h || !cw || !ch) return NO;
    double a = (double)w / (double)h;
    double b = (double)cw / (double)ch;
    if (fabs(a - b) / b > 0.04) return NO;
    double s = (double)w / (double)cw;
    return s >= 0.25 && s <= 2.0;
}

static id (*orig_rce)(id, SEL, MTLRenderPassDescriptor *);
static id my_rce(id self, SEL _c, MTLRenderPassDescriptor *d) {
    MTLRenderPassDepthAttachmentDescriptor *da = d.depthAttachment;
    id<MTLTexture> t = da.texture;
    uint32_t dw = gDrawW, dh = gDrawH;
    if (t && gPSO && dw && dh && isDepthFmt(t.pixelFormat) && sizeMatches(t.width, t.height, dw, dh)) {
        if (t.textureType != MTLTextureType2D) {
            SSR_LOG_ONCE(@"depth là texture multisample, bỏ qua (cần resolve depth)");
        } else if (t.storageMode == MTLStorageModeMemoryless) {
            SSR_LOG_ONCE(@"depth là memoryless, không thể đọc lại để làm SSR");
        } else {
            if (da.storeAction == MTLStoreActionDontCare) {
                da.storeAction = MTLStoreActionStore;
                SSR_LOG_ONCE(@"đã ép depth storeAction = Store (%lux%lu)",
                             (unsigned long)t.width, (unsigned long)t.height);
            }
            BOOL rev = (da.loadAction == MTLLoadActionClear) ? (da.clearDepth < 0.5)
                                                              : (SSR_ASSUME_REVERSED_Z != 0);
            os_unfair_lock_lock(&gLock);
            if (!gCand) { gCand = [NSMutableArray new]; gCandRev = [NSMutableArray new]; }
            if ([gCand indexOfObjectIdenticalTo:t] == NSNotFound) {
                if (gCand.count >= 16) { [gCand removeObjectAtIndex:0]; [gCandRev removeObjectAtIndex:0]; }
                [gCand addObject:t];
                [gCandRev addObject:@(rev)];
            }
            os_unfair_lock_unlock(&gLock);
        }
    }
    return orig_rce(self, _c, d);
}

#pragma mark - Encode SSR

static id<MTLTexture> makeScratch(MTLPixelFormat cf, NSUInteger w, NSUInteger h, MTLTextureUsage usage, BOOL mips) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:cf
                                                                                  width:w
                                                                                 height:h
                                                                              mipmapped:mips];
    td.usage = usage;
    td.storageMode = MTLStorageModePrivate;
    return [gDev newTextureWithDescriptor:td];
}

static float gRainAmt = 0.0f;                  // mưa hiệu dụng 0..1 đã làm mượt (tự tính mỗi frame)
static int   gRainMode = SSR_RAIN_MODE;        // 0 auto, 1 bật, 2 tắt
static volatile BOOL gAutoRaining;
static float gThrE = SSR_AUTO_E, gThrT = SSR_AUTO_T;
static float gDropDensity = SSR_DROP_DENSITY;
static float gDropEdge = SSR_DROP_EDGE;
static float gDrain = 0.0f;                    // 0..1: tiến độ giọt chảy hết sau khi tạnh mưa
static float gDrainTime = SSR_DRAIN_TIME;
static float gSharp = SSR_SHARP;               // 0..1: độ nét phản chiếu hiện tại (làm mượt)
static float gSharpMax = SSR_SHARP;
static float gDestreak = SSR_DESTREAK;
static float gQuantAmt = SSR_QUANTV_AMOUNT;
static float gQuantRacing = SSR_QUANTV_RACING;
static float gQuantSize = SSR_QUANTV_SIZE;
static BOOL  gQuantOn = NO;                  // khóa tắt giọt mưa trên xe
static float gAA = SSR_AA;
static NSDate *gIniDate;
static BOOL  gFlashOn = NO; // flash désactivé par défaut
static double gNextFlash = 0.0;
static double gFlashStart = -100.0;

// Đọc Documents/ssr.ini (mỗi ~2 giây) lúc đang chơi: rain=0..1 (mưa trên kính), density=0..3 (mật độ giọt), flash=0/1 (chớp sáng).
static void ssrReloadConfig(void) {
    NSString *dir = [logPath() stringByDeletingLastPathComponent];
    NSString *iniPath = [dir stringByAppendingPathComponent:@"ssr.ini"];
    NSString *t = [NSString stringWithContentsOfFile:iniPath encoding:NSUTF8StringEncoding error:nil];
    if (!t) {
        SSR_LOG_ONCE(@"không có ssr.ini tại %@ (dùng mặc định rain=%.2f density=%.2f flash=%d)",
                     iniPath, gRainAmt, gDropDensity, gFlashOn);
        return;
    }
    NSDate *md = [[NSFileManager.defaultManager attributesOfItemAtPath:iniPath error:nil] fileModificationDate];
    if (md && gIniDate && [md isEqualToDate:gIniDate]) return;   // file chưa đổi: không ghi đè nút bật/tắt trong game
    gIniDate = md;
    SSR_LOG_ONCE(@"đã đọc ssr.ini tại %@", iniPath);
    for (NSString *line in [t componentsSeparatedByCharactersInSet:NSCharacterSet.newlineCharacterSet]) {
        NSString *l = [line stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
        if ([l hasPrefix:@"rain="]) {
            NSString *v = [[l substringFromIndex:5] lowercaseString];
            if ([v hasPrefix:@"auto"]) gRainMode = 0;   // chỉ có chế độ tự động
            else SSRLog(@"bỏ qua rain=%@ trong ssr.ini: luôn chạy tự động", v);
        } else if ([l hasPrefix:@"auto_e="]) {
            gThrE = [[l substringFromIndex:7] floatValue];
        } else if ([l hasPrefix:@"auto_t="]) {
            gThrT = [[l substringFromIndex:7] floatValue];
        } else if ([l hasPrefix:@"edge="]) {
            gDropEdge = MAX(0.0f, MIN(0.9f, [[l substringFromIndex:5] floatValue]));
        } else if ([l hasPrefix:@"density="]) {
            float v = [[l substringFromIndex:8] floatValue];
            gDropDensity = MAX(0.0f, MIN(3.0f, v));
        } else if ([l hasPrefix:@"destreak="]) {
            gDestreak = MAX(0.0f, MIN(1.0f, [[l substringFromIndex:9] floatValue]));
        } else if ([l hasPrefix:@"drain="]) {
            gDrainTime = MAX(1.0f, MIN(15.0f, [[l substringFromIndex:6] floatValue]));
        } else if ([l hasPrefix:@"sharp="]) {
            gSharpMax = MAX(0.0f, MIN(1.0f, [[l substringFromIndex:6] floatValue]));
        } else if ([l hasPrefix:@"aa="]) {
            gAA = MAX(0.0f, MIN(1.0f, [[l substringFromIndex:3] floatValue]));
        } else if ([l hasPrefix:@"quantv="]) {
            gQuantOn = NO; // khóa cứng: bỏ qua quantv=1 trong ssr.ini
        } else if ([l hasPrefix:@"quantv_amount="]) {
            gQuantAmt = MAX(0.0f, MIN(1.0f, [[l substringFromIndex:14] floatValue]));
        } else if ([l hasPrefix:@"quantv_size="]) {
            gQuantSize = MAX(0.3f, MIN(2.0f, [[l substringFromIndex:12] floatValue]));
        } else if ([l hasPrefix:@"racing="]) {
            gQuantRacing = MAX(0.0f, MIN(1.0f, [[l substringFromIndex:7] floatValue]));
        } else if ([l hasPrefix:@"drops="]) {
            gDropsUser = ([[l substringFromIndex:6] floatValue] > 0.5f);
        } else if ([l hasPrefix:@"flash="]) {
            gFlashOn = NO; // bỏ qua flash=1 trong ssr.ini: tắt chớp hoàn toàn
        }
    }
}

// Chớp sáng ngẫu nhiên 8..24 giây/lần, 2-3 nhịp nháy tắt dần. Chỉ hoạt động khi đang mưa.
static float ssrFlash(void) {
    if (!gFlashOn || gRainAmt < 0.2f) return 0.0f;
    double now = CACurrentMediaTime();
    if (gNextFlash == 0.0) gNextFlash = now + 6.0;
    if (now >= gNextFlash) {
        gFlashStart = now;
        gNextFlash = now + 8.0 + 16.0 * ((double)arc4random() / 4294967295.0);
    }
    double t = now - gFlashStart;
    if (t < 0.0 || t > 1.2) return 0.0f;
    double a = exp(-t * 10.0);
    double b = (t > 0.16) ? 0.75 * exp(-(t - 0.16) * 6.0) : 0.0;
    double c = (t > 0.42) ? 0.40 * exp(-(t - 0.42) * 8.0) : 0.0;
    return (float)fmin(1.0, fmax(a, fmax(b, c)));
}

// Chạy ở callback khi GPU xong frame: tính độ "mưa" từ lưới dò rồi quyết định bật/tắt (có trễ để không nhấp nháy).
static void ssrProbeConsume(uint32_t idx) {
    id<MTLBuffer> bf = gProbeBuf[idx];
    if (!bf) return;
    const float *e = (const float *)bf.contents;
    const uint32_t n = SSR_PROBE_W * SSR_PROBE_H;
    double sum = 0.0, dsum = 0.0, lsum = 0.0;
    BOOL have = gHavePrev;
    for (uint32_t i = 0; i < n; i++) {
        sum += e[i];
        lsum += e[n + i];
        if (have) dsum += fabsf(e[i] - gPrevE[i]);
        gPrevE[i] = e[i];
    }
    float Lm = (float)(lsum / n);
    gHavePrev = YES;
    float E = (float)(sum / n);
    float T = have ? (float)(dsum / n) / (E + 0.004f) : 0.0f;
    static float eE, eT;
    static double since, lastTrue, lastLog;
    eE += (E - eE) * 0.08f;
    eT += (T - eT) * 0.08f;
    double now = CACurrentMediaTime();

    // Chống nhận nhầm khi vào game / chuyển cảnh: (1) chờ 6 giây đầu, (2) độ sáng cả khung đổi nhanh
    // (mờ dần, cắt cảnh, tải màn) thì chặn bật mưa thêm 5 giây. Mưa đã bật thì không bị chặn tắt.
    static float eL;
    static double startT, blockUntil;
    if (startT == 0.0) { startT = now; eL = Lm; }
    if (fabsf(Lm - eL) > 0.08f) blockUntil = now + 3.0;   // chỉ chặn khi đổi cảnh thật sự (log: vào game nhảy 0.2-0.4, camera đi lại chỉ ~0.03)
    eL += (Lm - eL) * 0.05f;
    BOOL canEnable = (now - startT) > 6.0 && now > blockUntil;

    // Ngưỡng nền tự học chậm khi cảnh ổn định và đang ở trạng thái khô.
    // Không học trong lúc camera/cảnh đang biến động để tránh coi chuyển động là nền trời quang.
    static float dryBaseE = 0.0060f;
    if (!gAutoRaining && eT < 0.075f && fabsf(Lm - eL) < 0.025f) {
        dryBaseE += (eE - dryBaseE) * 0.008f;
        dryBaseE = MIN(0.012f, MAX(0.0035f, dryBaseE));
    }
    float enterE = MAX(gThrE * 0.88f, dryBaseE + 0.0018f);
    float holdE  = MAX(0.0070f, dryBaseE + 0.0012f);

    // Bật: cần cả dấu hiệu vệt sáng và biến đổi theo thời gian; ngưỡng có thích nghi theo nền khô.
    // Giữ: ngưỡng thấp hơn để mưa nhẹ/đứng camera không làm hiệu ứng tắt bật liên tục.
    BOOL enter = (eE > enterE && eT > MAX(0.040f, gThrT * 0.24f)) && canEnable;
    BOOL hold  = (eE > holdE && eT > 0.045f);
    BOOL score = gAutoRaining ? hold : enter;
    if (score) { if (since == 0.0) since = now; lastTrue = now; } else since = 0.0;
    if (!gAutoRaining && score && (now - since) > 1.4) gAutoRaining = YES;
    else if (gAutoRaining && !score && (now - lastTrue) > 1.2) gAutoRaining = NO;   // xác nhận tạnh nhanh hơn khi chuyển sang nhiều mây; giữ 4.5s rồi mới chảy
    if (now - lastLog > 2.0) {
        lastLog = now;
        SSRLog(@"auto mưa: E=%.4f T=%.2f L=%.3f base=%.4f enterE=%.4f holdE=%.4f chờ=%d chặn=%d => %@", eE, eT, Lm, dryBaseE, enterE, holdE,
               (now - startT) <= 6.0, now <= blockUntil, gAutoRaining ? @"ĐANG MƯA" : @"không mưa");
    }
}

// ---- thời tiết do script trong game ghi ra scripts/ssr_weather.txt ("1" = ướt, "0" = khô) ----
static volatile BOOL gScriptRain;
static volatile BOOL gScriptSeen;

static void ssrPollWeather(void) {
    static dispatch_queue_t q;
    static dispatch_once_t once;
    static NSDate *start;
    dispatch_once(&once, ^{
        q = dispatch_queue_create("ssr.weather", DISPATCH_QUEUE_SERIAL);
        start = NSDate.date;   // bỏ qua file cũ từ lần chơi trước
    });
    dispatch_async(q, ^{
        static NSString *path;
        static double nextSearch;
        NSFileManager *fm = NSFileManager.defaultManager;
        if (!path) {
            double now = CACurrentMediaTime();
            if (now < nextSearch) return;
            nextSearch = now + 10.0;
            NSString *home = NSHomeDirectory();
            static int tries;
            BOOL report = (++tries == 3);   // sau ~20s vẫn chưa thấy thì ghi chẩn đoán 1 lần
            NSDirectoryEnumerator *en = [fm enumeratorAtPath:home];
            for (NSString *rel in en) {
                if (report && [rel.lastPathComponent isEqualToString:@"Screen_Effect.dll"])
                    SSRLog(@"chẩn đoán: thấy script tại %@/%@", home, rel);
                if (report && [en.fileAttributes.fileType isEqualToString:NSFileTypeSymbolicLink])
                    SSRLog(@"chẩn đoán: liên kết %@ -> %@", rel,
                           [fm destinationOfSymbolicLinkAtPath:[home stringByAppendingPathComponent:rel] error:nil]);
                if (![rel.lastPathComponent isEqualToString:@"ssr_weather.txt"]) continue;
                if (report) SSRLog(@"chẩn đoán: có %@/%@ (nếu vẫn chưa kết nối thì file không được cập nhật)", home, rel);
                NSString *full = [home stringByAppendingPathComponent:rel];
                NSDate *md = [[fm attributesOfItemAtPath:full error:nil] fileModificationDate];
                if (md && [md compare:start] == NSOrderedDescending) { path = full; break; }
            }
            if (!path) {
                if (report) SSRLog(@"chẩn đoán: chưa có ssr_weather.txt mới trong %@", home);
                return;
            }
            SSRLog(@"đã thấy file thời tiết: %@", path);
        }
        NSString *t = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil];
        // đọc trúng lúc đang ghi thì rỗng: giữ trạng thái cũ
        if ([t hasPrefix:@"1"]) { gScriptRain = YES; gScriptSeen = YES; }
        else if ([t hasPrefix:@"0"]) { gScriptRain = NO; gScriptSeen = YES; }
    });
}

static NSString *rainTitle(void) {
    return gRainMode == 0 ? (gScriptSeen ? @"MƯA: TỰ ĐỘNG" : @"MƯA: CHỜ SCRIPT") : (gRainMode == 1 ? @"MƯA: BẬT" : @"MƯA: TẮT");
}

#pragma mark - Nút bật/tắt mưa trong game

@interface SSRToggle : NSObject
+ (void)tap:(UIButton *)b;
@end
@implementation SSRToggle
+ (void)tap:(UIButton *)b {
    gRainMode = (gRainMode + 1) % 3;   // TỰ ĐỘNG -> BẬT -> TẮT
    [b setTitle:rainTitle() forState:UIControlStateNormal];
    SSRLog(@"nút mưa: mode=%d (0=tự động, 1=bật, 2=tắt)", gRainMode);
}
@end

static UIButton *gToggleBtn;

__attribute__((unused)) static void installToggleButton(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        if (gToggleBtn) return;
        UIWindow *win = nil;
        for (UIScene *sc in UIApplication.sharedApplication.connectedScenes) {
            if (![sc isKindOfClass:[UIWindowScene class]]) continue;
            for (UIWindow *w in ((UIWindowScene *)sc).windows) { if (w.isKeyWindow) { win = w; break; } }
            if (win) break;
        }
        if (!win) {
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{ installToggleButton(); });
            return;
        }
        UIButton *b = [UIButton buttonWithType:UIButtonTypeCustom];
        b.frame = CGRectMake(win.bounds.size.width - 128, win.safeAreaInsets.top + 6, 120, 26);
        b.backgroundColor = [UIColor colorWithWhite:0.0 alpha:0.35];
        b.layer.cornerRadius = 8;
        b.alpha = 0.65;
        b.titleLabel.font = [UIFont boldSystemFontOfSize:11];
        [b setTitle:rainTitle() forState:UIControlStateNormal];
        [b setTitleColor:UIColor.whiteColor forState:UIControlStateNormal];
        [b addTarget:[SSRToggle class] action:@selector(tap:) forControlEvents:UIControlEventTouchUpInside];
        b.layer.zPosition = 10000;
        [win addSubview:b];
        gToggleBtn = b;
        SSRLog(@"đã gắn nút bật/tắt mưa");
    });
}

static void ssrEncode(id<MTLCommandBuffer> cb, id<CAMetalDrawable> drawable) {
    if (!gPSO || !cb || !drawable) return;
#if SSR_DEBUG_BYPASS
    SSR_LOG_ONCE(@"SSR_DEBUG_BYPASS=1: SSR đang bị tắt để kiểm tra");
    return;
#endif

    NSArray<id<MTLTexture>> *cands;
    NSArray<NSNumber *> *revs;
    os_unfair_lock_lock(&gLock);
    cands = [gCand copy];
    revs  = [gCandRev copy];
    [gCand removeAllObjects];
    [gCandRev removeAllObjects];
    os_unfair_lock_unlock(&gLock);

    gFrame++;
    if ((gFrame % 30) == 1) {
        ssrPollWeather();
        dispatch_async(dispatch_get_main_queue(), ^{
            [gToggleBtn setTitle:rainTitle() forState:UIControlStateNormal];
        });
    }
    if ((gFrame % 120) == 1) ssrReloadConfig();

    // mưa hiệu dụng: theo bộ dò hình ảnh; giữ giọt 4.5s sau khi tạnh rồi mới chảy trong 4.5s.
    {
        static double lastT = 0.0;
        double nowT = CACurrentMediaTime();
        float dt = lastT > 0.0 ? (float)fmin(0.2, nowT - lastT) : 0.016f;
        lastT = nowT;
        BOOL wantRain = (gRainMode == 1) ? YES : (gRainMode == 2) ? NO
                      : gScriptRain; // AUTO: theo thời tiết thật do script báo; chưa thấy script thì KHÔ
        static float dryHoldRemaining = 0.0f;
        if (wantRain) {
            dryHoldRemaining = SSR_DRAIN_HOLD;
            if (gRainAmt <= 0.001f) gDrain = 0.0f;   // mưa mới: kính bắt đầu từ trạng thái ướt đầy đủ
            // đang mưa: giọt hiện lên trong 1s, nếu đang chảy dở thì kéo ngược lại
            gRainAmt = MIN(1.0f, gRainAmt + dt / 1.0f);
            gDrain   = MAX(0.0f, gDrain - dt / 1.0f);
        } else if (gRainAmt > 0.001f) {
            // vừa tạnh đã được xác nhận: giữ nguyên các giọt 4.5 giây, sau đó mới cho chúng trượt chậm xuống
            if (dryHoldRemaining > 0.0f) {
                dryHoldRemaining = MAX(0.0f, dryHoldRemaining - dt);
                gDrain = 0.0f;
            } else {
                gDrain = MIN(1.0f, gDrain + dt / gDrainTime);
                if (gDrain >= 1.0f) { gRainAmt = 0.0f; }
            }
        } else {
            dryHoldRemaining = SSR_DRAIN_HOLD;
        }
        // phản chiếu: lúc mưa / kính còn ướt giữ như cũ; kính sạch rồi thì nét dần
        BOOL glassWet = (gRainAmt > 0.001f) && (gDrain < 0.6f);
        float sT = glassWet ? 0.0f : gSharpMax;
        float sRate = (sT > gSharp) ? 2.0f : 0.8f;
        gSharp += (sT - gSharp) * MIN(1.0f, dt / sRate);
        if (gRainMode != 0) { gHavePrev = NO; }
    }
    if ((gFrame % 60) == 1) {
        NSProcessInfo *pi = NSProcessInfo.processInfo;
        NSProcessInfoThermalState ts = pi.thermalState;
        gThermalSkip = (ts == NSProcessInfoThermalStateCritical);
        gLite = (ts == NSProcessInfoThermalStateSerious) || pi.lowPowerModeEnabled;
        gHot  = (ts == NSProcessInfoThermalStateSerious);   // Low Power Mode chỉ giảm số bước ray, vẫn giữ giọt mưa
        uint32_t s = SSR_MAX_STEPS;
        if (ts == NSProcessInfoThermalStateSerious) s = SSR_MAX_STEPS / 2;
        if (pi.lowPowerModeEnabled) s = MIN(s, SSR_MAX_STEPS / 2);
        gSteps = MAX(s, 6u);
    }
    if (gThermalSkip || cands.count == 0) return;

    id<MTLTexture> color = drawable.texture;
    if (!color) return;
    if (color.isFramebufferOnly) {
        SSR_LOG_ONCE(@"drawable.texture vẫn framebufferOnly, không thể ghi SSR");
        return;
    }
    if (!(color.usage & MTLTextureUsageShaderWrite)) {
        SSR_LOG_ONCE(@"drawable.texture thiếu ShaderWrite (usage=%lu)", (unsigned long)color.usage);
        return;
    }
    MTLPixelFormat cf = color.pixelFormat;
    if (cf != MTLPixelFormatBGRA8Unorm && cf != MTLPixelFormatBGRA8Unorm_sRGB &&
        cf != MTLPixelFormatRGBA8Unorm && cf != MTLPixelFormatRGBA8Unorm_sRGB &&
        cf != MTLPixelFormatRGBA16Float && cf != MTLPixelFormatRGB10A2Unorm) {
        SSR_LOG_ONCE(@"pixelFormat %lu của drawable không được hỗ trợ", (unsigned long)cf);
        return;
    }

    id<MTLTexture> depth = nil;
    BOOL reversed = (SSR_ASSUME_REVERSED_Z != 0);
    NSUInteger bestArea = 0;
    int bestTier = 0;
    for (NSUInteger i = 0; i < cands.count; i++) {
        id<MTLTexture> t = cands[i];
        if (!sizeMatches(t.width, t.height, color.width, color.height)) continue;
        NSUInteger area = t.width * t.height;
        // Ưu tiên depth 32-bit của cảnh 3D chính (tier 2) hơn depth 16-bit/phụ (tier 1).
        // Cùng tier thì dùng ">" để giữ pass 3D đầu tiên, không bị depth phụ cuối frame ghi đè.
        BOOL is32 = (t.pixelFormat == MTLPixelFormatDepth32Float ||
                     t.pixelFormat == MTLPixelFormatDepth32Float_Stencil8);
        int tier = is32 ? 2 : 1;
        if (tier > bestTier || (tier == bestTier && area > bestArea)) {
            bestTier = tier; bestArea = area; depth = t; reversed = revs[i].boolValue;
        }
    }
    if (!depth) return;

    {
        static uint32_t sDbgCount = 0;
        if (sDbgCount < 6 && (gFrame % 120) == 1) {
            sDbgCount++;
            NSMutableString *ms = [NSMutableString string];
            for (NSUInteger i = 0; i < cands.count; i++) {
                id<MTLTexture> ct = cands[i];
                [ms appendFormat:@" [%lux%lu fmt=%lu rev=%d]", (unsigned long)ct.width,
                 (unsigned long)ct.height, (unsigned long)ct.pixelFormat, revs[i].boolValue];
            }
            SSRLog(@"DEBUG depth: %lu ứng viên:%@ => chọn fmt=%lu (%@) %lux%lu reversed=%d",
                   (unsigned long)cands.count, ms, (unsigned long)depth.pixelFormat,
                   (depth.pixelFormat == MTLPixelFormatDepth16Unorm) ? @"16-bit" : @"32-bit",
                   (unsigned long)depth.width, (unsigned long)depth.height, reversed);
        }
    }

    if (!gScratch || gScratch.width != color.width || gScratch.height != color.height ||
        gScratch.pixelFormat != cf) {
        gScratch = makeScratch(cf, color.width, color.height, MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget, YES);
        if (!gScratch) { SSRLog(@"LỖI: không tạo được scratch texture"); return; }
    }

    BOOL useDrops = (SSR_DROPS_ENABLED != 0) && gPSODrops && gDropsUser && (gRainAmt > 0.01f);
    id<MTLTexture> mid = nil;
    if (useDrops) {
        if (!gScratch2 || gScratch2.width != color.width || gScratch2.height != color.height ||
            gScratch2.pixelFormat != cf) {
            gScratch2 = makeScratch(cf, color.width, color.height,
                                    MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, NO);
            if (!gScratch2) { SSRLog(@"LỖI: không tạo được scratch2 texture, tắt giọt mưa"); useDrops = NO; }
        }
        mid = gScratch2;
    }

    id<MTLTexture> depthSrc = depth;
    BOOL needDepthCopy = !(depth.usage & MTLTextureUsageShaderRead);
    if (needDepthCopy) {
        if (!gDepthCopy || gDepthCopy.width != depth.width || gDepthCopy.height != depth.height ||
            gDepthCopy.pixelFormat != depth.pixelFormat) {
            gDepthCopy = makeScratch(depth.pixelFormat, depth.width, depth.height, MTLTextureUsageShaderRead, NO);
            if (!gDepthCopy) { SSRLog(@"LỖI: không tạo được depth copy texture"); return; }
            SSR_LOG_ONCE(@"depth không có ShaderRead, dùng blit copy sang texture riêng");
        }
        depthSrc = gDepthCopy;
    }

    SSRParams prm;
    memset(&prm, 0, sizeof(prm));
    prm.nearZ        = SSR_NEAR_Z;
    prm.farZ         = SSR_FAR_Z;
    prm.tanHalfFovY  = tanf(SSR_FOV_Y_DEG * (float)M_PI / 360.0f);
    prm.aspect       = (float)color.width / (float)color.height;
    prm.reversedZ    = reversed ? 1u : 0u;
    prm.maxSteps     = gSteps;
    prm.maxDistance  = SSR_MAX_DISTANCE;
    prm.fadeDistance = SSR_FADE_DISTANCE;
    prm.thickness    = SSR_THICKNESS;
    prm.intensity    = SSR_INTENSITY;
    prm.f0           = SSR_F0;
    prm.carMinN      = SSR_CAR_MIN_N;
    prm.carMaxN      = SSR_CAR_MAX_N;
    prm.frameIndex   = gFrame;
    prm.time         = (float)fmod(CACurrentMediaTime(), 7200.0);
    prm.rain         = gRainAmt;
    prm.roadRough    = SSR_ROAD_ROUGH;
    prm.puddleAmount = SSR_PUDDLE_AMOUNT;
    prm.wetDark      = SSR_WET_DARKEN;
    prm.wetContrast  = SSR_WET_CONTRAST;
    prm.dropStrength = SSR_DROP_STRENGTH;
    prm.roadMaxRefl   = SSR_ROAD_MAX_REFL;
    prm.puddleMaxRefl = SSR_PUDDLE_MAX_REFL;
    prm.blurBase      = SSR_BLUR_BASE;
    prm.blurDist      = SSR_BLUR_DIST;
    prm.streak        = SSR_STREAK;
    prm.dropDensity   = gDropDensity;
    prm.flashAmt      = ssrFlash();
    prm.destreak      = gDestreak;
    prm.destreakR     = SSR_DESTREAK_RADIUS;
    prm.sparkle       = SSR_SPARKLE;
    prm.dropEdge      = gDropEdge;
    prm.drain         = gDrain;
    prm.sharp         = gSharp;
    prm.quantMix      = gQuantOn ? gQuantAmt : 0.0f;
    SSR_LOG_ONCE(@"Giọt mưa trên xe: on=%d density=%.2f size=%.2f (giọt bám màn hình đã tắt)", gQuantOn, gQuantAmt, gQuantSize);
    prm.quantRacing   = gQuantRacing;
    prm.quantSize     = gQuantSize;
    prm.aa            = gAA;
    if (gAA > 0.01f && (!gHist || gHist.width != color.width || gHist.height != color.height || gHist.pixelFormat != cf)) {
        gHist = makeScratch(cf, color.width, color.height, MTLTextureUsageShaderRead, NO);
        gHistValid = NO;
        if (!gHist) SSRLog(@"không tạo được texture lịch sử khử răng cưa, chỉ dùng làm mịn trong khung hình");
    }
    prm.aaHist        = (gAA > 0.01f && gHist && gHistValid) ? 1.0f : 0.0f;
    prm.maxLod        = (float)MIN((NSUInteger)7, gScratch.mipmapLevelCount - 1);

    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    if (!bl) return;
    [bl copyFromTexture:color sourceSlice:0 sourceLevel:0
           sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(color.width, color.height, 1)
              toTexture:gScratch destinationSlice:0 destinationLevel:0
      destinationOrigin:MTLOriginMake(0, 0, 0)];
    [bl generateMipmapsForTexture:gScratch];
    if (needDepthCopy) [bl copyFromTexture:depth toTexture:gDepthCopy];
    [bl endEncoding];

    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    if (!ce) return;
    MTLSize tg = MTLSizeMake(8, 8, 1);
    MTLSize g  = MTLSizeMake((color.width + 7) / 8, (color.height + 7) / 8, 1);

    // dò mưa (chỉ ở chế độ TỰ ĐỘNG)
    if (0 && gPSOProbe) {   // không đoán mưa bằng hình ảnh nữa
        uint32_t pidx = gFrame % 3;
        [ce setComputePipelineState:gPSOProbe];
        [ce setTexture:gScratch atIndex:0];
        [ce setBuffer:gProbeBuf[pidx] offset:0 atIndex:1];
        [ce setBytes:&prm length:sizeof(prm) atIndex:0];
        [ce dispatchThreadgroups:MTLSizeMake((SSR_PROBE_W + 7) / 8, (SSR_PROBE_H + 7) / 8, 1) threadsPerThreadgroup:tg];
        [cb addCompletedHandler:^(id<MTLCommandBuffer> c) { ssrProbeConsume(pidx); }];
    }

    // Pass 1: nhựa đường ướt + SSR
    [ce setComputePipelineState:gPSO];
    [ce setTexture:gScratch  atIndex:0];
    [ce setTexture:depthSrc  atIndex:1];
    [ce setTexture:(useDrops ? mid : color) atIndex:2];
    [ce setTexture:(gHist ? gHist : gScratch) atIndex:3];   // lịch sử (không dùng khi aaHist = 0)
    [ce setBytes:&prm length:sizeof(prm) atIndex:0];
    [ce dispatchThreadgroups:g threadsPerThreadgroup:tg];

    // Pass 2: giọt mưa khúc xạ trên ống kính
    if (useDrops) {
        [ce setComputePipelineState:gPSODrops];
        [ce setTexture:mid   atIndex:0];
        [ce setTexture:color atIndex:1];
        [ce setBytes:&prm length:sizeof(prm) atIndex:0];
        [ce dispatchThreadgroups:g threadsPerThreadgroup:tg];
    }
    [ce endEncoding];

    // lưu khung hình vừa xử lý làm lịch sử cho khung sau
    if (gAA > 0.01f && gHist) {
        id<MTLBlitCommandEncoder> bh = [cb blitCommandEncoder];
        if (bh) {
            [bh copyFromTexture:(useDrops ? mid : color) sourceSlice:0 sourceLevel:0
                   sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(color.width, color.height, 1)
                      toTexture:gHist destinationSlice:0 destinationLevel:0
              destinationOrigin:MTLOriginMake(0, 0, 0)];
            [bh endEncoding];
            gHistValid = YES;
        }
    }

    if (SSR_DROPS_ENABLED && !useDrops) {
        static uint32_t sDropWhy = 0;
        if (sDropWhy < 3 && (gFrame % 300) == 1) {
            sDropWhy++;
            SSRLog(@"giọt mưa đang TẮT: rain=%.2f (cần >0.01) drops=%d psoDrops=%d", gRainAmt, gDropsUser, gPSODrops != nil);
        }
    }
    SSR_LOG_ONCE(@"SSR hoạt động: color=%lux%lu fmt=%lu depth=%lux%lu reversed=%d steps=%u drops=%d",
                 (unsigned long)color.width, (unsigned long)color.height, (unsigned long)cf,
                 (unsigned long)depth.width, (unsigned long)depth.height, reversed, gSteps, useDrops);
}

#pragma mark - Hook command buffer

static void (*orig_present)(id, SEL, id);
static void my_present(id self, SEL _c, id d) {
    objc_setAssociatedObject(self, &kDrawKey, d, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    orig_present(self, _c, d);
}

static void (*orig_presentAt)(id, SEL, id, CFTimeInterval);
static void my_presentAt(id self, SEL _c, id d, CFTimeInterval t) {
    objc_setAssociatedObject(self, &kDrawKey, d, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    orig_presentAt(self, _c, d, t);
}

static void (*orig_presentAfter)(id, SEL, id, CFTimeInterval);
static void my_presentAfter(id self, SEL _c, id d, CFTimeInterval t) {
    objc_setAssociatedObject(self, &kDrawKey, d, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    orig_presentAfter(self, _c, d, t);
}

static void (*orig_commit)(id, SEL);
static void my_commit(id self, SEL _c) {
    id d = objc_getAssociatedObject(self, &kDrawKey);
    if (d) {
        objc_setAssociatedObject(self, &kDrawKey, nil, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        ssrEncode((id<MTLCommandBuffer>)self, (id<CAMetalDrawable>)d);
    }
    orig_commit(self, _c);
}

static void installMetalHooks(void) {
    if (gMetalHooked) return;
    gDev = MTLCreateSystemDefaultDevice();
    if (!gDev) { SSRLog(@"LỖI: MTLCreateSystemDefaultDevice trả về nil"); return; }
    SSRLog(@"GPU: %@", gDev.name);
    if (!buildPipeline()) return;

    id<MTLCommandQueue> q = [gDev newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    if (!cb) { SSRLog(@"LỖI: không tạo được command buffer thử"); return; }
    Class cls = object_getClass(cb);
    SSRLog(@"lớp command buffer: %s", class_getName(cls));

    BOOL ok = YES;
    ok &= swizzleInstance(cls, @selector(renderCommandEncoderWithDescriptor:), (IMP)my_rce, (IMP *)&orig_rce);
    ok &= swizzleInstance(cls, @selector(commit), (IMP)my_commit, (IMP *)&orig_commit);
    BOOL p1 = swizzleInstance(cls, @selector(presentDrawable:), (IMP)my_present, (IMP *)&orig_present);
    BOOL p2 = swizzleInstance(cls, @selector(presentDrawable:atTime:), (IMP)my_presentAt, (IMP *)&orig_presentAt);
    BOOL p3 = swizzleInstance(cls, @selector(presentDrawable:afterMinimumDuration:), (IMP)my_presentAfter, (IMP *)&orig_presentAfter);
    SSRLog(@"hook: rce+commit=%d present=%d presentAt=%d presentAfter=%d", ok, p1, p2, p3);
    [cb commit];
    gMetalHooked = ok && (p1 || p2 || p3);
}

#pragma mark - Entry point

__attribute__((constructor)) static void ssr_init(void) {
    SSRLog(@"SSR.dylib đã load (pid %d)", getpid());
    installLayerHooks();
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{
        fixExistingLayers();
        installMetalHooks();
        // không có nút: giọt mưa hoàn toàn tự động theo thời tiết do script báo
    });
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{
        fixExistingLayers();
        installMetalHooks();
    });
}
