.DEFAULT_GOAL := production
BUILD_DIR ?= build
PROFILE ?= B
PROFILES := B C
TEST_DIR := src
BENCH_DIR := src

ifeq ($(PROFILE),B)
ASM_PROFILE := 2
else ifeq ($(PROFILE),C)
ASM_PROFILE := 3
else
$(error Unsupported PROFILE "$(PROFILE)". Use B or C)
endif

# Use icx when it is on PATH and gcc otherwise. "make CC=..." overrides this.
ifeq ($(origin CC),default)
CC := $(if $(shell command -v icx 2>/dev/null),icx,gcc)
endif

# Debian and Ubuntu build with _FORTIFY_SOURCE by default. It turns fgets into an
# always-inline wrapper, which GCC cannot inline into the baseline x86-64 startup code.
ifeq ($(findstring icx,$(notdir $(CC))),)
override EXTRA_CFLAGS += -U_FORTIFY_SOURCE
endif

include src/modules.mk

LIBS_TARGETS := \
	$(NATIVE_LIBS_TARGETS) \
	$(BUILD_DIR)/libozaki_mxp.so

TEST_TARGETS := \
	$(NATIVE_TEST_TARGETS) \
	$(BUILD_DIR)/test_ozaki_amx \
	$(BUILD_DIR)/test_full_blas \
	$(BUILD_DIR)/test_zgemm_mxp

EXAMPLE_TARGETS := \
	$(BUILD_DIR)/quickstart_c

BENCH_TARGETS := \
	$(BUILD_DIR)/bench_v2_high_s \
	$(BUILD_DIR)/bench_preload_mkl \
	$(BUILD_DIR)/bench_mkl_standalone \
	$(BUILD_DIR)/bench_ozaki_standalone \
	$(BUILD_DIR)/bench_accuracy_boundary \
	$(BUILD_DIR)/bench_zgemm_mxp \
	$(BUILD_DIR)/bench_zgemm_mxp_native \
	$(BUILD_DIR)/bench_preload_zgemm
ifeq ($(HAVE_OPENBLAS),1)
BENCH_TARGETS += $(BUILD_DIR)/bench_openblas_standalone
endif

TARGETS := $(LIBS_TARGETS) $(TEST_TARGETS) $(BENCH_TARGETS) $(EXAMPLE_TARGETS)

.PHONY: all libs native-libs production phase35 tests benchmarks examples

# production (the default) needs no external BLAS. all also needs icx and oneMKL.
all: $(TARGETS)
# The Python loader suggests production and phase35 when a library is missing.
libs phase35: $(LIBS_TARGETS)
native-libs production: $(NATIVE_LIBS_TARGETS)
tests: $(TEST_TARGETS)
benchmarks: $(BENCH_TARGETS)
examples: $(EXAMPLE_TARGETS)

$(BUILD_DIR)/quickstart_c: examples/quickstart_c.c src/ozaki_blas.h src/ozaki_amx.h $(BUILD_DIR)/libozaki_core.so | $(BUILD_DIR)
	$(CC) -std=gnu11 -O3 -Wall -Wextra -Isrc $< -o $@ -L$(BUILD_DIR) -lozaki_core -Wl,-rpath,'$$ORIGIN' -lm -pthread
