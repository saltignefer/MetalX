#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#include <stdio.h>
#include <string.h>

int main(int argc, const char *argv[]) {
    if (argc == 2 && strcmp(argv[1], "--source-hash") == 0) {
        puts(WINDOW_ID_SOURCE_HASH);
        return 0;
    }
    if (argc != 3 || strcmp(argv[1], WINDOW_ID_SOURCE_HASH) != 0) {
        fputs("window-id: cached helper changed. Retry the capture.\n", stderr);
        return 3;
    }

    @autoreleasepool {
        NSString *title = [NSString stringWithUTF8String:argv[2]];
        NSArray<NSDictionary *> *windows = CFBridgingRelease(CGWindowListCopyWindowInfo(
            kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements, kCGNullWindowID));
        NSNumber *windowID = nil;
        for (NSDictionary *window in windows) {
            if (![window[(__bridge NSString *)kCGWindowName] isEqualToString:title]) {
                continue;
            }
            if (windowID != nil) {
                fprintf(stderr, "window-id: multiple on-screen windows match \"%s\".\n", argv[2]);
                return 2;
            }
            windowID = window[(__bridge NSString *)kCGWindowNumber];
        }
        if (windowID == nil) {
            return 1;
        }
        printf("%u\n", windowID.unsignedIntValue);
        return 0;
    }
}
