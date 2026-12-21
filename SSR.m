// SSR.m — Screen Space Reflections cho game Metal trên iOS (ARM64)
// Build bằng ARC: -fobjc-arc

#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <objc/runtime.h>
#import <os/lock.h>
#include <stdarg.h>
#include <math.h>

// ======================= CẤU HÌNH (chỉnh ở đây) =======================
#define SSR_NEAR_Z            0.1f     // near plane của game (ước lượng)
#define SSR_FAR_Z             1000.0f  // far plane của game (ước lượng)
#define SSR_FOV_Y_DEG         60.0f    // FOV dọc (độ)
#define SSR_ASSUME_REVERSED_Z 0        // 1 nếu game dùng reversed-Z và không clear depth
#define SSR_MAX_STEPS         24u      // số bước ray march
#define SSR_MAX_DISTANCE      60.0f    // quãng đường ray tối đa (đơn vị view-space)
#define SSR_FADE_DISTANCE     30.0f    // bắt đầu mờ dần theo khoảng cách
#define SSR_THICKNESS         0.30f    // độ dày giả định của vật thể
#define SSR_INTENSITY         2.2f     // độ mạnh phản chiếu (mặt đường ướt)
#define SSR_F0                0.06f    // độ phản xạ cơ bản (Fresnel)
#define SSR_MIN_UP_NORMAL     0.55f    // chỉ áp dụng cho bề mặt hướng lên (sàn/đường)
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
    float    minUpNormal;
    uint32_t frameIndex;
    uint32_t pad0;
} SSRParams;

static NSString *ssrShaderSource(void) {
    return @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct SSRParams {\n"
    "    float nearZ;\n"
    "    float farZ;\n"
    "    float tanHalfFovY;\n"
    "    float aspect;\n"
    "    uint  reversedZ;\n"
    "    uint  maxSteps;\n"
    "    float maxDistance;\n"
    "    float fadeDistance;\n"
    "    float thickness;\n"
    "    float intensity;\n"
    "    float f0;\n"
    "    float minUpNormal;\n"
    "    uint  frameIndex;\n"
    "    uint  pad0;\n"
    "};\n"
    "\n"
    "constant float2 kTaps[8] = {\n"
    "    float2(1.0f, 0.0f), float2(-1.0f, 0.0f), float2(0.0f, 1.0f), float2(0.0f, -1.0f),\n"
    "    float2(0.7071f, 0.7071f), float2(-0.7071f, 0.7071f), float2(0.7071f, -0.7071f), float2(-0.7071f, -0.7071f)\n"
    "};\n"
    "\n"
    "float linDepth(float z, constant SSRParams &p) {\n"
    "    float zz = (p.reversedZ != 0u) ? (1.0f - z) : z;\n"
    "    return (p.nearZ * p.farZ) / max(p.farZ - zz * (p.farZ - p.nearZ), 1e-5f);\n"
    "}\n"
    "\n"
    "bool isSky(float z, constant SSRParams &p) {\n"
    "    return (p.reversedZ != 0u) ? (z <= 1e-6f) : (z >= 0.999999f);\n"
    "}\n"
    "\n"
    "float fetchDepth(depth2d<float, access::read> d, float2 uv) {\n"
    "    float2 sz = float2(float(d.get_width()), float(d.get_height()));\n"
    "    float2 c = clamp(uv * sz, float2(0.0f), sz - float2(1.0f));\n"
    "    return d.read(uint2(c));\n"
    "}\n"
    "\n"
    "float3 viewPos(float2 uv, float L, constant SSRParams &p) {\n"
    "    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);\n"
    "    float tx = p.tanHalfFovY * p.aspect;\n"
    "    return float3(ndc.x * tx * L, ndc.y * p.tanHalfFovY * L, -L);\n"
    "}\n"
    "\n"
    "float3 posAt(depth2d<float, access::read> d, float2 uv, constant SSRParams &p) {\n"
    "    float2 u = clamp(uv, float2(0.0f), float2(1.0f));\n"
    "    return viewPos(u, linDepth(fetchDepth(d, u), p), p);\n"
    "}\n"
    "\n"
    "float rayDiff(float3 O, float3 R, float t, depth2d<float, access::read> d,\n"
    "              constant SSRParams &p, thread float2 &uvOut, thread bool &valid) {\n"
    "    float3 Q = O + R * t;\n"
    "    float L = -Q.z;\n"
    "    valid = false;\n"
    "    uvOut = float2(0.0f);\n"
    "    if (L < p.nearZ) return -1.0f;\n"
    "    float tx = p.tanHalfFovY * p.aspect;\n"
    "    float2 ndc = float2(Q.x / (L * tx), Q.y / (L * p.tanHalfFovY));\n"
    "    uvOut = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);\n"
    "    if (uvOut.x < 0.0f || uvOut.y < 0.0f || uvOut.x >= 1.0f || uvOut.y >= 1.0f) return -1.0f;\n"
    "    valid = true;\n"
    "    return L - linDepth(fetchDepth(d, uvOut), p);\n"
    "}\n"
    "\n"
    "kernel void ssr(texture2d<float, access::read>  src   [[texture(0)]],\n"
    "                depth2d<float, access::read>    depth [[texture(1)]],\n"
    "                texture2d<float, access::write> dst   [[texture(2)]],\n"
    "                constant SSRParams &p                 [[buffer(0)]],\n"
    "                uint2 gid                             [[thread_position_in_grid]])\n"
    "{\n"
    "    uint W = src.get_width();\n"
    "    uint H = src.get_height();\n"
    "    if (gid.x >= W || gid.y >= H) return;\n"
    "    float2 size = float2(float(W), float(H));\n"
    "    float2 uv = (float2(gid) + 0.5f) / size;\n"
    "\n"
    "    float z0 = fetchDepth(depth, uv);\n"
    "    if (isSky(z0, p)) return;\n"
    "    float2 dt = 1.0f / float2(float(depth.get_width()), float(depth.get_height()));\n"
    "    float L0 = linDepth(z0, p);\n"
    "    float3 P0 = viewPos(uv, L0, p);\n"
    "    float3 Pr = posAt(depth, uv + float2(dt.x, 0.0f), p);\n"
    "    float3 Pl = posAt(depth, uv - float2(dt.x, 0.0f), p);\n"
    "    float3 Pd = posAt(depth, uv + float2(0.0f, dt.y), p);\n"
    "    float3 Pu = posAt(depth, uv - float2(0.0f, dt.y), p);\n"
    "    float lim = -0.9f * p.farZ;\n"
    "    if (Pr.z < lim || Pl.z < lim || Pd.z < lim || Pu.z < lim) return;\n"
    "\n"
    "    float3 dx = (fabs(Pr.z - P0.z) < fabs(P0.z - Pl.z)) ? (Pr - P0) : (P0 - Pl);\n"
    "    float3 dy = (fabs(Pd.z - P0.z) < fabs(P0.z - Pu.z)) ? (Pd - P0) : (P0 - Pu);\n"
    "    float3 nraw = cross(dy, dx);\n"
    "    float nlen = length(nraw);\n"
    "    if (nlen < 1e-8f) return;\n"
    "    float3 N = nraw / nlen;\n"
    "    float3 V = normalize(P0);\n"
    "    if (dot(N, -V) < 0.0f) N = -N;\n"
    "    if (N.y < p.minUpNormal) return;\n"
    "\n"
    "    float3 R = reflect(V, N);\n"
    "    if (R.z > -0.02f) return;\n"
    "    float dirFade = smoothstep(0.02f, 0.25f, -R.z);\n"
    "    float surfFade = 1.0f - smoothstep(p.maxDistance, p.maxDistance * 2.5f, L0);\n"
    "    float cosT = saturate(dot(N, -V));\n"
    "    float F = p.f0 + (1.0f - p.f0) * pow(1.0f - cosT, 5.0f);\n"
    "    if (F * p.intensity * dirFade * surfFade < 0.002f) return;\n"
    "\n"
    "    float jitter = fract(52.9829189f * fract(dot(float2(gid) + float(p.frameIndex % 64u) * 5.588238f,\n"
    "                                                 float2(0.06711056f, 0.00583715f))));\n"
    "    float3 O = P0 + N * (0.01f * L0 + 0.02f);\n"
    "    float stepLen = max(0.1f, L0 * 0.02f) * (0.6f + 0.8f * jitter);\n"
    "    float t = 0.0f;\n"
    "    float prevT = 0.0f;\n"
    "    bool hit = false;\n"
    "    float2 hitUV = float2(0.0f);\n"
    "    float hitT = 0.0f;\n"
    "\n"
    "    for (uint i = 0u; i < p.maxSteps; ++i) {\n"
    "        prevT = t;\n"
    "        t += stepLen;\n"
    "        stepLen *= 1.12f;\n"
    "        if (t > p.maxDistance) break;\n"
    "        float2 uvQ;\n"
    "        bool ok;\n"
    "        float diff = rayDiff(O, R, t, depth, p, uvQ, ok);\n"
    "        if (!ok) break;\n"
    "        float thick = p.thickness + stepLen * 0.75f;\n"
    "        if (diff > 0.0f && diff < thick) {\n"
    "            float lo = prevT;\n"
    "            float hi = t;\n"
    "            for (int j = 0; j < 5; ++j) {\n"
    "                float mid = 0.5f * (lo + hi);\n"
    "                float2 uvM;\n"
    "                bool okM;\n"
    "                float dm = rayDiff(O, R, mid, depth, p, uvM, okM);\n"
    "                if (okM && dm > 0.0f) hi = mid; else lo = mid;\n"
    "            }\n"
    "            float2 uvH;\n"
    "            bool okH;\n"
    "            rayDiff(O, R, hi, depth, p, uvH, okH);\n"
    "            if (okH) { hit = true; hitUV = uvH; hitT = hi; }\n"
    "            break;\n"
    "        }\n"
    "    }\n"
    "    if (!hit) return;\n"
    "\n"
    "    float2 e = min(hitUV, float2(1.0f) - hitUV);\n"
    "    float edgeFade = smoothstep(0.0f, 0.10f, min(e.x, e.y));\n"
    "    float distFade = 1.0f - smoothstep(p.fadeDistance, p.maxDistance, hitT);\n"
    "    float strength = saturate(F * p.intensity) * edgeFade * distFade * dirFade * surfFade;\n"
    "    if (strength <= 0.002f) return;\n"
    "\n"
    "    float2 hp = hitUV * size;\n"
    "    float rad = clamp(hitT * 0.12f, 0.0f, 6.0f);\n"
    "    float2 maxC = size - float2(1.0f);\n"
    "    float3 acc = src.read(uint2(clamp(hp, float2(0.0f), maxC))).rgb;\n"
    "    float wsum = 1.0f;\n"
    "    for (int k = 0; k < 8; ++k) {\n"
    "        float2 q = clamp(hp + kTaps[k] * rad, float2(0.0f), maxC);\n"
    "        acc += src.read(uint2(q)).rgb;\n"
    "        wsum += 1.0f;\n"
    "    }\n"
    "    float3 refl = acc / wsum;\n"
    "\n"
    "    float4 base = src.read(gid);\n"
    "    dst.write(float4(mix(base.rgb, refl, strength), base.a), gid);\n"
    "}\n";
}

#pragma mark - State

static id<MTLDevice>               gDev;
static id<MTLComputePipelineState> gPSO;
static id<MTLTexture>              gScratch;
static id<MTLTexture>              gDepthCopy;
static os_unfair_lock              gLock = OS_UNFAIR_LOCK_INIT;
static NSMutableArray<id<MTLTexture>> *gCand;
static NSMutableArray<NSNumber *>     *gCandRev;
static volatile uint32_t           gDrawW, gDrawH;
static uint32_t                    gFrame;
static uint32_t                    gSteps = SSR_MAX_STEPS;
static BOOL                        gThermalSkip;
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

    id<MTLFunction> fn = [lib newFunctionWithName:@"ssr"];
    if (!fn) {
        SSRLog(@"LỖI: không tìm thấy hàm kernel \"ssr\" trong library");
        return NO;
    }

    err = nil;
    gPSO = [gDev newComputePipelineStateWithFunction:fn error:&err];
    if (!gPSO) {
        SSRLog(@"LỖI tạo MTLComputePipelineState: %@ (code %ld)\n%@",
               err.localizedDescription, (long)err.code, err.userInfo);
        return NO;
    }
    SSRLog(@"Pipeline OK. maxThreads=%lu execWidth=%lu",
           (unsigned long)gPSO.maxTotalThreadsPerThreadgroup,
           (unsigned long)gPSO.threadExecutionWidth);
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

static void ssrEncode(id<MTLCommandBuffer> cb, id<CAMetalDrawable> drawable) {
    if (!gPSO || !cb || !drawable) return;

    NSArray<id<MTLTexture>> *cands;
    NSArray<NSNumber *> *revs;
    os_unfair_lock_lock(&gLock);
    cands = [gCand copy];
    revs  = [gCandRev copy];
    [gCand removeAllObjects];
    [gCandRev removeAllObjects];
    os_unfair_lock_unlock(&gLock);

    gFrame++;
    if ((gFrame % 60) == 1) {
        NSProcessInfo *pi = NSProcessInfo.processInfo;
        NSProcessInfoThermalState ts = pi.thermalState;
        gThermalSkip = (ts == NSProcessInfoThermalStateCritical);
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
    for (NSUInteger i = 0; i < cands.count; i++) {
        id<MTLTexture> t = cands[i];
        if (!sizeMatches(t.width, t.height, color.width, color.height)) continue;
        NSUInteger area = t.width * t.height;
        if (area >= bestArea) { bestArea = area; depth = t; reversed = revs[i].boolValue; }
    }
    if (!depth) return;

    if (!gScratch || gScratch.width != color.width || gScratch.height != color.height ||
        gScratch.pixelFormat != cf) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:cf
                                                                                      width:color.width
                                                                                     height:color.height
                                                                                  mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        gScratch = [gDev newTextureWithDescriptor:td];
        if (!gScratch) { SSRLog(@"LỖI: không tạo được scratch texture"); return; }
    }

    id<MTLTexture> depthSrc = depth;
    BOOL needDepthCopy = !(depth.usage & MTLTextureUsageShaderRead);
    if (needDepthCopy) {
        if (!gDepthCopy || gDepthCopy.width != depth.width || gDepthCopy.height != depth.height ||
            gDepthCopy.pixelFormat != depth.pixelFormat) {
            MTLTextureDescriptor *dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:depth.pixelFormat
                                                                                          width:depth.width
                                                                                         height:depth.height
                                                                                      mipmapped:NO];
            dd.usage = MTLTextureUsageShaderRead;
            dd.storageMode = MTLStorageModePrivate;
            gDepthCopy = [gDev newTextureWithDescriptor:dd];
            if (!gDepthCopy) { SSRLog(@"LỖI: không tạo được depth copy texture"); return; }
            SSR_LOG_ONCE(@"depth không có ShaderRead, dùng blit copy sang texture riêng");
        }
        depthSrc = gDepthCopy;
    }

    SSRParams prm;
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
    prm.minUpNormal  = SSR_MIN_UP_NORMAL;
    prm.frameIndex   = gFrame;
    prm.pad0         = 0;

    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    if (!bl) return;
    [bl copyFromTexture:color toTexture:gScratch];
    if (needDepthCopy) [bl copyFromTexture:depth toTexture:gDepthCopy];
    [bl endEncoding];

    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    if (!ce) return;
    [ce setComputePipelineState:gPSO];
    [ce setTexture:gScratch  atIndex:0];
    [ce setTexture:depthSrc  atIndex:1];
    [ce setTexture:color     atIndex:2];
    [ce setBytes:&prm length:sizeof(prm) atIndex:0];
    MTLSize tg = MTLSizeMake(8, 8, 1);
    MTLSize g  = MTLSizeMake((color.width + 7) / 8, (color.height + 7) / 8, 1);
    [ce dispatchThreadgroups:g threadsPerThreadgroup:tg];
    [ce endEncoding];

    SSR_LOG_ONCE(@"SSR hoạt động: color=%lux%lu fmt=%lu depth=%lux%lu reversed=%d steps=%u",
                 (unsigned long)color.width, (unsigned long)color.height, (unsigned long)cf,
                 (unsigned long)depth.width, (unsigned long)depth.height, reversed, gSteps);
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
    });
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{
        fixExistingLayers();
        installMetalHooks();
    });
}
