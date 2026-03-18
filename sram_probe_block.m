// SRAM probe with transformer-block context (M1-compatible MIL structure)
// Embeds conv in RMSNorm + conv + concat structure like stories_mil.h
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <mach/mach_time.h>
#import <IOSurface/IOSurface.h>

static mach_timebase_info_data_t g_tb;
static double ticksToMs(uint64_t t) { return (double)t * g_tb.numer / g_tb.denom / 1e6; }

// Build FP16 weights in row-major [out_ch, in_ch] - matches ane_mil_gen.h format
static NSData *buildWeightBlob(int out_ch, int in_ch) {
    NSUInteger wsize = (NSUInteger)out_ch * in_ch * 2; // FP16
    NSUInteger total = 128 + wsize; // 64 global + 64 chunk + data
    uint8_t *buf = calloc(total, 1);
    // Global header
    buf[0] = 0x01; buf[4] = 0x02;
    // Chunk header
    uint8_t *chunk = buf + 64;
    chunk[0]=0xEF; chunk[1]=0xBE; chunk[2]=0xAD; chunk[3]=0xDE;
    chunk[4]=0x01;
    *(uint32_t*)(chunk + 8) = (uint32_t)wsize;
    *(uint32_t*)(chunk + 16) = 128;  // data offset from file start
    // FP16 data
    _Float16 *fp16 = (_Float16*)(buf + 128);
    for (NSUInteger j = 0; j < (NSUInteger)out_ch * in_ch; j++)
        fp16[j] = (_Float16)0.5f;
    return [NSData dataWithBytesNoCopy:buf length:total freeWhenDone:YES];
}

// MIL generator: RMSNorm -> Conv -> Concat (like gen_sdpa_fwd_taps but simpler)
// This structure matches what stories_mil.h generates and works on M1
static NSString *genConvWithRMSNorm(int ch, int sp) {
    float invd = 1.0f / (float)ch;
    NSMutableString *m = [NSMutableString string];

    // Header - exact match with stories_mil.h
    [m appendString:@"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n{\n"];

    // Function signature with ios18 annotation
    [m appendFormat:@"    func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n", ch, sp];

    // RMSNorm computation (exactly like gen_sdpa_fwd_taps lines 24-36)
    [m appendFormat:@"        tensor<fp16, [1,%d,1,%d]> sq = mul(x=x,y=x)[name=string(\"sq\")];\n", ch, sp];
    [m appendFormat:@"        tensor<int32, [1]> rax = const()[name=string(\"rax\"), val=tensor<int32, [1]>([1])];\n"];
    [m appendFormat:@"        bool kd = const()[name=string(\"kd\"), val=bool(true)];\n"];
    [m appendFormat:@"        tensor<fp16, [1,1,1,%d]> ss = reduce_sum(x=sq,axes=rax,keep_dims=kd)[name=string(\"ss\")];\n", sp];
    [m appendFormat:@"        fp16 invd = const()[name=string(\"invd\"), val=fp16(%f)];\n", invd];
    [m appendFormat:@"        tensor<fp16, [1,1,1,%d]> ss2 = mul(x=ss,y=invd)[name=string(\"ss2\")];\n", sp];
    [m appendFormat:@"        fp16 eps = const()[name=string(\"eps\"), val=fp16(0.00001)];\n"];
    [m appendFormat:@"        tensor<fp16, [1,1,1,%d]> ss3 = add(x=ss2,y=eps)[name=string(\"ss3\")];\n", sp];
    [m appendFormat:@"        fp16 nhalf = const()[name=string(\"nhalf\"), val=fp16(-0.5)];\n"];
    [m appendFormat:@"        tensor<fp16, [1,1,1,%d]> rrms = pow(x=ss3,y=nhalf)[name=string(\"rrms\")];\n", sp];
    [m appendFormat:@"        tensor<fp16, [1,%d,1,%d]> xr = mul(x=x,y=rrms)[name=string(\"xr\")];\n", ch, sp];
    [m appendFormat:@"        tensor<fp16, [1,%d,1,1]> rw = const()[name=string(\"rw\"), val=tensor<fp16, [1,%d,1,1]>(BLOBFILE(path=string(\"@model_path/weights/rms.bin\"), offset=uint64(64)))];\n", ch, ch];
    [m appendFormat:@"        tensor<fp16, [1,%d,1,%d]> xn = mul(x=xr,y=rw)[name=string(\"xn\")];\n", ch, sp];

    // Conv constants (short names like stories_mil.h)
    [m appendString:@"        string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"];
    [m appendString:@"        tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1,1])];\n"];
    [m appendString:@"        tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0,0,0,0])];\n"];
    [m appendString:@"        tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1,1])];\n"];
    [m appendString:@"        int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"];

    // Weight tensor [out_ch, in_ch, 1, 1] - matches stories_mil.h shape
    [m appendFormat:@"        tensor<fp16, [%d,%d,1,1]> W = const()[name=string(\"W\"), val=tensor<fp16, [%d,%d,1,1]>(BLOBFILE(path=string(\"@model_path/weights/W.bin\"), offset=uint64(64)))];\n", ch, ch, ch, ch];

    // Conv operation
    [m appendFormat:@"        tensor<fp16, [1,%d,1,%d]> y = conv(dilations=dl,groups=gr,pad=pd,pad_type=pt,strides=st,weight=W,x=xn)[name=string(\"conv\")];\n", ch, sp];

    // Concat output (like stories_mil.h - multiple taps)
    [m appendString:@"        int32 cax = const()[name=string(\"cax\"), val=int32(1)];\n"];
    [m appendString:@"        bool cid = const()[name=string(\"cid\"), val=bool(false)];\n"];
    [m appendFormat:@"        tensor<fp16, [1,%d,1,%d]> out = concat(axis=cax,interleave=cid,values=(y,xn))[name=string(\"cat\")];\n", 2*ch, sp];

    [m appendString:@"    } -> (out);\n}\n"];
    return m;
}

double bench(int ch, int sp) {
    @autoreleasepool {
        NSError *e = nil;

        // Generate MIL and weight blobs
        NSString *milText = genConvWithRMSNorm(ch, sp);
        NSData *milData = [milText dataUsingEncoding:NSUTF8StringEncoding];
        NSData *rmsBlob = buildWeightBlob(1, ch); // RMSNorm weight [1, ch]
        NSData *convBlob = buildWeightBlob(ch, ch); // Conv weight [ch, ch]

        Class D = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        Class I = NSClassFromString(@"_ANEInMemoryModel");
        Class AR = NSClassFromString(@"_ANERequest");
        Class AIO = NSClassFromString(@"_ANEIOSurfaceObject");

        // Two weight blobs: RMSNorm + Conv
        id desc = ((id(*)(Class,SEL,id,id,id))objc_msgSend)(
            D, @selector(modelWithMILText:weights:optionsPlist:),
            milData, @{
                @"@model_path/weights/rms.bin": @{ @"offset": @0, @"data": rmsBlob },
                @"@model_path/weights/W.bin": @{ @"offset": @0, @"data": convBlob }
            }, nil);
        if (!desc) {
            printf("  FAIL: descriptor=NULL\n");
            return -2;
        }

        id model = ((id(*)(Class,SEL,id))objc_msgSend)(
            I, @selector(inMemoryModelWithDescriptor:), desc);
        if (!model) {
            printf("  FAIL: model=NULL\n");
            return -3;
        }

        // Create temp dir for compiled model
        id hexId = ((id(*)(id,SEL))objc_msgSend)(model, @selector(hexStringIdentifier));
        NSString *tmpDir = [NSTemporaryDirectory() stringByAppendingPathComponent:hexId];
        NSString *weightsDir = [tmpDir stringByAppendingPathComponent:@"weights"];
        NSFileManager *fm = [NSFileManager defaultManager];
        [fm createDirectoryAtPath:weightsDir withIntermediateDirectories:YES attributes:nil error:nil];
        [milData writeToFile:[tmpDir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
        [rmsBlob writeToFile:[weightsDir stringByAppendingPathComponent:@"rms.bin"] atomically:YES];
        [convBlob writeToFile:[weightsDir stringByAppendingPathComponent:@"W.bin"] atomically:YES];

        // Compile
        BOOL ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
                model, @selector(compileWithQoS:options:error:), 21, @{}, &e);
        if (!ok) {
            fprintf(stderr, "COMPILE ERROR (ch=%d, sp=%d): %s\n", ch, sp, [[e localizedDescription] UTF8String]);
            fprintf(stderr, "MIL:\\n%s\\n", [milText UTF8String]);
            fprintf(stderr, "Temp dir preserved: %s\\n", [tmpDir UTF8String]);
            return -4;
        }

        // Load
        ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
                model, @selector(loadWithQoS:options:error:), 21, @{}, &e);
        if (!ok) {
            fprintf(stderr, "LOAD ERROR (ch=%d, sp=%d): %s\\n", ch, sp, [[e localizedDescription] UTF8String]);
            [fm removeItemAtPath:tmpDir error:nil];
            return -5;
        }

        // Create IOSurfaces for I/O
        NSUInteger bytes = ch * sp * 2; // FP16
        IOSurfaceRef ioIn = IOSurfaceCreate((__bridge CFDictionaryRef)@{
            (id)kIOSurfaceWidth:@(bytes),(id)kIOSurfaceHeight:@1,
            (id)kIOSurfaceBytesPerElement:@1,(id)kIOSurfaceBytesPerRow:@(bytes),
            (id)kIOSurfaceAllocSize:@(bytes),(id)kIOSurfacePixelFormat:@0});
        IOSurfaceRef ioOut = IOSurfaceCreate((__bridge CFDictionaryRef)@{
            (id)kIOSurfaceWidth:@(bytes*2),(id)kIOSurfaceHeight:@1, // 2x for concat output
            (id)kIOSurfaceBytesPerElement:@1,(id)kIOSurfaceBytesPerRow:@(bytes*2),
            (id)kIOSurfaceAllocSize:@(bytes*2),(id)kIOSurfacePixelFormat:@0});
        id wIn = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(AIO, @selector(objectWithIOSurface:), ioIn);
        id wOut = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(AIO, @selector(objectWithIOSurface:), ioOut);
        id req = ((id(*)(Class,SEL,id,id,id,id,id,id,id))objc_msgSend)(AR,
            @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
            @[wIn], @[@0], @[wOut], @[@0], nil, nil, @0);

        // Warmup
        for (int i = 0; i < 5; i++)
            ((BOOL(*)(id,SEL,unsigned int,id,id,NSError**))objc_msgSend)(
                model, @selector(evaluateWithQoS:options:request:error:), 21, @{}, req, &e);

        // Benchmark
        int iters = 50;
        uint64_t t0 = mach_absolute_time();
        for (int i = 0; i < iters; i++)
            ((BOOL(*)(id,SEL,unsigned int,id,id,NSError**))objc_msgSend)(
                model, @selector(evaluateWithQoS:options:request:error:), 21, @{}, req, &e);
        double ms = ticksToMs(mach_absolute_time() - t0) / iters;

        // Cleanup
        ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(
            model, @selector(unloadWithQoS:error:), 21, &e);
        CFRelease(ioIn); CFRelease(ioOut);
        [fm removeItemAtPath:tmpDir error:nil];
        return ms;
    }
}

int main() {
    mach_timebase_info(&g_tb);
    dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);

    printf("=== ANE SRAM Probe (Transformer-Block Context, M1-compatible) ===\n\n");
    printf("Embeds conv in RMSNorm+conv+concat structure (like stories_mil.h).\n");
    printf("This structure works around M1 ANE compiler limitations.\\n\\n");
    printf("%-12s %8s %10s %8s %12s\\n", "Channels", "W (MB)", "ms/eval", "TFLOPS", "GFLOPS/MB");
    printf("--------------------------------------------------------------\\n");

    // Test channel widths - keep sp=64 constant to isolate SRAM lane effects
    // Fine-grained around inflection points (1024, 2048, 3072)
    int chs[] = {256, 512, 768, 896, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096, 4352, 4608, 4864, 5120};
    int sp = 64;

    for (int i = 0; i < 21; i++) {
        int ch = chs[i];
        double w_mb = (double)ch * ch * 2 / 1024 / 1024; // Conv weight only
        double gf = 2.0 * ch * ch * sp / 1e9; // Conv FLOPs
        double ms = bench(ch, sp);
        if (ms < 0) {
            printf("%6d ch   %7.1f  COMPILE/LOAD FAIL (%.0f)\\n", ch, w_mb, ms);
            continue;
        }
        double tf = gf / ms;
        double eff = tf * 1000 / w_mb;
        printf("%6d ch   %7.1f  %8.3f ms %7.2f  %10.1f %s\\n",
               ch, w_mb, ms, tf, eff,
               (i > 0 && eff < 100) ? " <-- spilling?" : "");
    }
    return 0;
}
