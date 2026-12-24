CC = gcc
BUILD_DIR ?= ../../../build/rf_c_loopback
STRICT_CFLAGS := -std=c11 -O2 -Wall -Wextra -Werror -pthread
SANITIZERS := -fsanitize=address,undefined -fno-omit-frame-pointer

source_root := $(abspath .)
build := $(abspath $(BUILD_DIR))
ifneq ($(filter $(source_root) $(source_root)/%,$(build)),)
$(error BUILD_DIR must be outside $(source_root))
endif

loopback := $(build)/rfai_loopback
stub := $(build)/libstub_bhsdr.so
asan_loopback := $(build)/asan/rfai_loopback
asan_stub := $(build)/asan/libstub_bhsdr.so

.PHONY: all host orin test-stub test-asan
all: host

host: $(loopback) $(stub)

orin: $(loopback)
	@printf 'Built %s\n' '$(loopback)'

$(build) $(build)/asan:
	mkdir -p "$@"

$(loopback): rfai_loopback.c Makefile | $(build)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT_CFLAGS) $< $(LDFLAGS) -o "$@" -ldl -lm

$(stub): stub_bhsdr.c Makefile | $(build)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT_CFLAGS) -fPIC -shared $< $(LDFLAGS) -o "$@" -lm

$(asan_loopback): rfai_loopback.c Makefile | $(build)/asan
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT_CFLAGS) $(SANITIZERS) -fno-pie -no-pie \
		$< $(LDFLAGS) -o "$@" -ldl -lm

$(asan_stub): stub_bhsdr.c Makefile | $(build)/asan
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT_CFLAGS) $(SANITIZERS) -fPIC -shared \
		$< $(LDFLAGS) -o "$@" -lm

test-stub: host
	"$(loopback)" --stub-mode --lib-path "$(stub)" --num-blocks 240

test-asan: $(asan_loopback) $(asan_stub)
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
		"$(asan_loopback)" --stub-mode --lib-path "$(asan_stub)" --num-blocks 240 --pool-blocks 2
