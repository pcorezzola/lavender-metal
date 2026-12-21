/* lavbl NITS: set "brightness-nits" on the AppleARMBacklight service (what CoreBrightness would do). NITS is 0..500; the kernel
 * (AppleARMBacklight::setProperties -> WLED over SPMI, boot-arg sweetbl=1) turns it into the PM660L WLED level 1..4095. */
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <mach/mach.h>
#include <stdio.h>
#include <stdlib.h>

int
main(int argc, char ** argv)
{
	io_service_t service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleARMBacklight"));
	long nits = argc > 1 ? strtol(argv[1], NULL, 10) : 250;
	CFNumberRef num;
	kern_return_t kr;

	if (service == 0) {
		printf("no AppleARMBacklight service\n");
		return 1;
	}
	num = CFNumberCreate(NULL, kCFNumberLongType, &nits);
	/* the iOS SDK hides the call; the symbol is in IOKit */
	kern_return_t (*setprop)(io_registry_entry_t, CFStringRef, CFTypeRef) = dlsym(RTLD_DEFAULT, "IORegistryEntrySetCFProperty");

	if (setprop == NULL) {
		printf("no IORegistryEntrySetCFProperty\n");
		return 1;
	}
	kr = setprop(service, CFSTR("brightness-nits"), num);
	printf("brightness-nits %ld: kr %#x\n", nits, kr);
	CFRelease(num);
	return kr != 0;
}
