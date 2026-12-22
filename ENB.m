// ENB.m - hiệu ứng kiểu ENB (bloom, tone, màu, nét, vignette), build thành ENB.dylib riêng.
// Chạy một mình được; khi có SSR.dylib (bản kèm theo) thì SSR gọi ENBEncode để ENB chạy sau SSR.
// Build giống SSR: ARC, liên kết Foundation, Metal, QuartzCore.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#import <os/lock.h>
#import <dlfcn.h>

static NSString * const kENBSource = @R"MSL(
#include <metal_stdlib>
using namespace metal;

    // ================= ENB: bloom + tone + màu + nét + vignette =================
    constant float ENB_EXPOSURE   = 1.04f;
    constant float ENB_BLOOM      = 0.35f;   // độ toả sáng đèn
    constant float ENB_BLOOM_THR  = 0.72f;   // chỉ vùng sáng hơn mức này mới toả
    constant float ENB_CONTRAST   = 0.22f;
    constant float ENB_SATURATION = 1.06f;
    constant float ENB_SHARPEN    = 0.18f;
    constant float ENB_VIGNETTE   = 0.18f;

    kernel void enb(texture2d<float, access::sample> src [[texture(0)]],
                    texture2d<float, access::write>  dst [[texture(1)]],
                    uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
        constexpr sampler s(filter::linear, mip_filter::linear, address::clamp_to_edge);
        float2 size = float2(dst.get_width(), dst.get_height());
        float2 px = 1.0f / size;
        float2 uv = (float2(gid) + 0.5f) * px;
        float4 c0 = src.sample(s, uv, level(0.0f));

        // làm nét nhẹ
        float3 n = (src.sample(s, uv + float2(px.x, 0), level(0.0f)).rgb
                  + src.sample(s, uv - float2(px.x, 0), level(0.0f)).rgb
                  + src.sample(s, uv + float2(0, px.y), level(0.0f)).rgb
                  + src.sample(s, uv - float2(0, px.y), level(0.0f)).rgb) * 0.25f;
        float3 c = c0.rgb + clamp(c0.rgb - n, -0.08f, 0.08f) * ENB_SHARPEN;

        // bloom từ các mức mipmap
        float3 bloom = float3(0.0f);
        for (int i = 2; i <= 5; i++) {
            float2 o = px * exp2(float(i)) * 0.5f;
            float3 b = (src.sample(s, uv + o, level(float(i))).rgb
                      + src.sample(s, uv - o, level(float(i))).rgb
                      + src.sample(s, uv + float2(o.x, -o.y), level(float(i))).rgb
                      + src.sample(s, uv + float2(-o.x, o.y), level(float(i))).rgb) * 0.25f;
            bloom += max(b - ENB_BLOOM_THR, 0.0f);
        }
        c += bloom * (ENB_BLOOM / (1.0f - ENB_BLOOM_THR) * 0.25f);

        // phơi sáng, nén vùng cháy sáng
        c *= ENB_EXPOSURE;
        float3 over = max(c - 0.8f, 0.0f);
        c = min(c, 0.8f) + 0.2f * over / (over + 0.2f);

        // tương phản kiểu filmic, bão hoà, tông lạnh bóng tối / ấm vùng sáng
        c = saturate(c);
        c = mix(c, c * c * (3.0f - 2.0f * c), ENB_CONTRAST);
        float l = dot(c, float3(0.2126f, 0.7152f, 0.0722f));
        c = mix(float3(l), c, ENB_SATURATION);
        c *= mix(float3(0.96f, 0.99f, 1.04f), float3(1.03f, 1.00f, 0.96f), smoothstep(0.15f, 0.75f, l));

        float2 d = uv - 0.5f;
        c *= 1.0f - ENB_VIGNETTE * smoothstep(0.18f, 0.55f, dot(d, d));
        dst.write(float4(saturate(c), c0.a), gid);
    }
)MSL";

static id<MTLComputePipelineState> gPSO;
static id<MTLTexture> gCopy;
static os_unfair_lock gLock = OS_UNFAIR_LOCK_INIT;
static char kDrawKey;

static BOOL buildPipeline(id<MTLDevice> dev) {
    static BOOL failed;
    if (gPSO) return YES;
    if (failed) return NO;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:kENBSource options:nil error:&err];
    id<MTLFunction> fn = [lib newFunctionWithName:@"enb"];
    if (fn) gPSO = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!gPSO) { failed = YES; NSLog(@"[ENB] lỗi shader: %@", err); }
    else NSLog(@"[ENB] sẵn sàng");
    return gPSO != nil;
}

__attribute__((visibility("default"), used))
void ENBEncode(id<MTLCommandBuffer> cb, id<CAMetalDrawable> drawable) {
    id<MTLTexture> color = drawable.texture;
    if (!color || color.framebufferOnly) return;
    os_unfair_lock_lock(&gLock);
    if (buildPipeline(cb.device)) {
        if (!gCopy || gCopy.width != color.width || gCopy.height != color.height ||
            gCopy.pixelFormat != color.pixelFormat) {
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:color.pixelFormat
                                           width:color.width height:color.height mipmapped:YES];
            d.storageMode = MTLStorageModePrivate;
            d.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
            gCopy = [cb.device newTextureWithDescriptor:d];
        }
        id<MTLBlitCommandEncoder> bl = gCopy ? [cb blitCommandEncoder] : nil;
        if (bl) {
            [bl copyFromTexture:color sourceSlice:0 sourceLevel:0
                   sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(color.width, color.height, 1)
                      toTexture:gCopy destinationSlice:0 destinationLevel:0
              destinationOrigin:MTLOriginMake(0, 0, 0)];
            [bl generateMipmapsForTexture:gCopy];
            [bl endEncoding];
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            if (ce) {
                [ce setComputePipelineState:gPSO];
                [ce setTexture:gCopy atIndex:0];
                [ce setTexture:color atIndex:1];
                [ce dispatchThreadgroups:MTLSizeMake((color.width + 7) / 8, (color.height + 7) / 8, 1)
                   threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [ce endEncoding];
            }
        }
    }
    os_unfair_lock_unlock(&gLock);
}

// ---------------- hook (chỉ tự xử lý khi không có SSR) ----------------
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
        if (!dlsym(RTLD_DEFAULT, "SSRCallsENB"))
            ENBEncode((id<MTLCommandBuffer>)self, (id<CAMetalDrawable>)d);
    }
    orig_commit(self, _c);
}

static void (*orig_setFBO)(id, SEL, BOOL);
static void my_setFBO(id self, SEL _c, BOOL v) { orig_setFBO(self, _c, NO); }
static id (*orig_nextDrawable)(id, SEL);
static id my_nextDrawable(CAMetalLayer *self, SEL _c) {
    if (self.framebufferOnly) self.framebufferOnly = NO;
    return orig_nextDrawable(self, _c);
}

static void hook(Class cls, SEL sel, IMP imp, IMP *orig) {
    if (*orig) return;
    Method m = class_getInstanceMethod(cls, sel);
    if (!m) return;
    *orig = method_getImplementation(m);
    method_setImplementation(m, imp);
}

static void installHooks(void) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandBuffer> cb = [[dev newCommandQueue] commandBuffer];
    if (!cb) return;
    Class cls = object_getClass(cb);
    hook(cls, @selector(presentDrawable:), (IMP)my_present, (IMP *)&orig_present);
    hook(cls, @selector(presentDrawable:atTime:), (IMP)my_presentAt, (IMP *)&orig_presentAt);
    hook(cls, @selector(presentDrawable:afterMinimumDuration:), (IMP)my_presentAfter, (IMP *)&orig_presentAfter);
    hook(cls, @selector(commit), (IMP)my_commit, (IMP *)&orig_commit);
    [cb commit];
}

__attribute__((constructor)) static void enb_init(void) {
    hook([CAMetalLayer class], @selector(setFramebufferOnly:), (IMP)my_setFBO, (IMP *)&orig_setFBO);
    hook([CAMetalLayer class], @selector(nextDrawable), (IMP)my_nextDrawable, (IMP *)&orig_nextDrawable);
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{ installHooks(); });
}
