#import <Foundation/Foundation.h>
#include <assert.h>
#include "../src/unix/gpu_clock.h"

@interface FakeCommandBuffer : NSObject
@property(nonatomic, readonly) NSString *label;
@property(nonatomic, readonly) double GPUStartTime;
@property(nonatomic, readonly) double GPUEndTime;
@property(nonatomic, readonly) NSUInteger status;
@property(nonatomic, readonly) id commandQueue;
@property(nonatomic) NSUInteger callbacks;
@end

@implementation FakeCommandBuffer
- (NSString *)label { return @"vmdisplay 42"; }
- (double)GPUStartTime { return 1.25; }
- (double)GPUEndTime { return 2.5; }
- (NSUInteger)status { return 4; }
- (id)commandQueue { return self; }
- (void)addCompletedHandler:(MTLCommandBufferHandler)handler {
  self.callbacks++;
  handler((id<MTLCommandBuffer>)self);
}
@end

@interface FakeDrawable : NSObject
@property(nonatomic, readonly) double presentedTime;
@property(nonatomic, readonly) NSUInteger drawableID;
@property(nonatomic) NSUInteger callbacks;
@end

@implementation FakeDrawable
- (double)presentedTime { return 3.5; }
- (NSUInteger)drawableID { return 9; }
- (void)addPresentedHandler:(MTLDrawablePresentedHandler)handler {
  self.callbacks++;
  handler((id<MTLDrawable>)self);
}
@end

int main(int argc, char **argv) {
  assert(argc == 3);
  @autoreleasepool {
    bool enabled = strcmp(argv[1], "enabled") == 0;
    FakeCommandBuffer *cb = [FakeCommandBuffer new];
    FakeDrawable *drawable = [FakeDrawable new];
    vm_gpu_clock_commit((id<MTLCommandBuffer>)cb);
    vm_gpu_clock_present((id<MTLCommandBuffer>)cb, (id<MTLDrawable>)drawable);
    if (!enabled) {
      assert(cb.callbacks == 0 && drawable.callbacks == 0);
      assert(access(argv[2], F_OK) == -1);
      return 0;
    }
    assert(cb.callbacks == 1 && drawable.callbacks == 1);
    int fd = open(argv[2], O_RDONLY);
    assert(fd >= 0);
    uint64_t header[2], records[4][8];
    assert(read(fd, header, sizeof(header)) == sizeof(header));
    assert(header[0] == 4 && header[1] == 262144);
    assert(read(fd, records, sizeof(records)) == sizeof(records));
    assert(records[0][0] == 1 && records[1][0] == 2);
    assert(records[0][1] == records[1][1] && records[0][4] == (uintptr_t)cb);
    assert(records[1][4] == 1250000000 && records[1][5] == 2500000000);
    assert(records[2][0] == 6 && records[3][0] == 3);
    assert(records[2][1] == 42 && records[3][1] == 42);
    assert(records[3][4] == 3500000000 && records[3][5] == 9);
    for (uint64_t i = 0; i < header[1] / 2; ++i)
      vm_gpu_clock_commit((id<MTLCommandBuffer>)cb);
    assert(pread(fd, header, sizeof(header), 0) == sizeof(header));
    assert(header[0] == header[1] + 4);
    assert(lseek(fd, 0, SEEK_END) == 16 + 64 * header[1]);
    uint64_t first[8];
    assert(pread(fd, first, sizeof(first), 16) == sizeof(first));
    assert(memcmp(first, records[0], sizeof(first)) == 0);
    close(fd);
  }
  return 0;
}
