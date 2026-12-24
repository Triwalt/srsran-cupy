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

.PHONY: all host orin test-cli-guards test-stub test-asan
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

test-cli-guards: host
	@set -e; \
	for ch in 2 3; do \
		if out="$$("$(loopback)" --confirm-ota-ism --lib-path /nonexistent/libbhsdr_api.so \
			--tx-channel "$$ch" --rx-channel "$$ch" --rf-hz 2450000000 \
			--tx-bandwidth-hz 10000000 --tx-atten-db 10 --rx-gain-db 20 --num-blocks 1 2>&1)"; then \
			echo "FAIL: expected same-port OTA rejection for ch=$$ch" >&2; exit 1; \
		fi; \
		printf '%s\n' "$$out" | grep -qi "distinct cross-antenna" || { \
			echo "FAIL: unexpected error for ch=$$ch: $$out" >&2; exit 1; \
		}; \
		if printf '%s\n' "$$out" | grep -qi "dlopen"; then \
			echo "FAIL: dlopen reached before same-port rejection for ch=$$ch: $$out" >&2; exit 1; \
		fi; \
	done

test-stub: host test-cli-guards
	"$(loopback)" --stub-mode --lib-path "$(stub)" --num-blocks 240

test-asan: $(asan_loopback) $(asan_stub)
	@set -e; \
	for ch in 2 3; do \
		if out="$$(ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
			"$(asan_loopback)" --confirm-ota-ism --lib-path /nonexistent/libbhsdr_api.so \
			--tx-channel "$$ch" --rx-channel "$$ch" --rf-hz 2450000000 \
			--tx-bandwidth-hz 10000000 --tx-atten-db 10 --rx-gain-db 20 --num-blocks 1 2>&1)"; then \
			echo "FAIL: expected ASan same-port OTA rejection for ch=$$ch" >&2; exit 1; \
		fi; \
		printf '%s\n' "$$out" | grep -qi "distinct cross-antenna" || { \
			echo "FAIL: unexpected ASan error for ch=$$ch: $$out" >&2; exit 1; \
		}; \
		if printf '%s\n' "$$out" | grep -qi "dlopen"; then \
			echo "FAIL: ASan dlopen reached before same-port rejection for ch=$$ch: $$out" >&2; exit 1; \
		fi; \
	done
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
		"$(asan_loopback)" --stub-mode --lib-path "$(asan_stub)" --num-blocks 240 --pool-blocks 2
