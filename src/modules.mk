# Shared compile and link rules. The including Makefile sets the supported
# profiles, default goal and source directories.

ifeq ($(origin CC),default)
CC := icx
endif

PROFILE_STAMP := $(BUILD_DIR)/.ozaki-profile-$(PROFILE)
BUILD_MK_DEPS := $(MAKEFILE_LIST)
PROFILE_DEPS := $(PROFILE_STAMP) src/ozaki_asm_profile.h $(BUILD_MK_DEPS)
ifneq ($(PROFILE),C)
ASM_OBJ := $(BUILD_DIR)/amx_hetero_kernels.o
endif

ICX_FP_FLAGS := $(if $(findstring icx,$(notdir $(CC))),-no-ftz)
CFLAGS_BASE := -std=gnu11 -O3 -fPIC -march=sapphirerapids \
	-mamx-tile -mamx-int8 \
	-mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512cd \
	-mavx512ifma -mavx512vbmi -mavx512vbmi2 \
	-Wall -Wextra -pthread -Isrc -DOZAKI_ASM_PROFILE=$(ASM_PROFILE) $(EXTRA_CFLAGS)

CFLAGS_AMX := $(CFLAGS_BASE) -fno-finite-math-only -fno-reciprocal-math $(ICX_FP_FLAGS)
CFLAGS_STRICT := $(CFLAGS_AMX) -ffp-contract=off

# Optional libraries for hybrid solvers, benchmarks and reference tests.
MKL_DIR := $(firstword $(wildcard $(MKLROOT) /opt/intel/oneapi/mkl/latest))
OMP_DIR := $(firstword $(wildcard /opt/intel/oneapi/compiler/latest))
OPENBLAS_DIR ?= $(HOME)/local/openblas

HAVE_OPENBLAS := 0
ifneq ($(wildcard $(OPENBLAS_DIR)/lib/libopenblas.so),)
ifneq ($(wildcard $(OPENBLAS_DIR)/include/cblas.h),)
HAVE_OPENBLAS := 1
endif
endif
OPENBLAS_CFLAGS := -I$(OPENBLAS_DIR)/include
OPENBLAS_LDFLAGS := -L$(OPENBLAS_DIR)/lib -Wl,-rpath,$(OPENBLAS_DIR)/lib -lopenblas

ifneq ($(MKL_DIR),)
MKL_CFLAGS := -I$(MKL_DIR)/include
MKL_LDFLAGS := -qmkl=parallel -L$(MKL_DIR)/lib -Wl,-rpath,$(MKL_DIR)/lib
MKL_RT_LDFLAGS := -L$(MKL_DIR)/lib -Wl,-rpath,$(MKL_DIR)/lib -lmkl_rt
else
MKL_CFLAGS :=
MKL_LDFLAGS := -qmkl=parallel
MKL_RT_LDFLAGS := -lmkl_rt
endif

ifneq ($(OMP_DIR),)
OMP_LDFLAGS := -L$(OMP_DIR)/lib -Wl,-rpath,$(OMP_DIR)/lib
else
OMP_LDFLAGS :=
endif

ifneq ($(findstring icx,$(notdir $(CC))),)
OMP_COMPILE_FLAGS := -qopenmp
else
OMP_COMPILE_FLAGS := -fopenmp
endif

LDLIBS_BASE := $(MKL_LDFLAGS) $(OMP_LDFLAGS) -lm -pthread

CORE_OBJS := $(BUILD_DIR)/ozaki_moduli.o $(BUILD_DIR)/text_p4k_amx.o $(BUILD_DIR)/ozaki_amx_kernels.o \
	$(if $(ASM_OBJ),$(BUILD_DIR)/text_p4k_asm.o $(ASM_OBJ)) \
	$(BUILD_DIR)/ozaki_avx512_fp64.o $(BUILD_DIR)/ozaki_scaling.o
BLAS_OBJS := $(BUILD_DIR)/text_p4k_blas.o $(BUILD_DIR)/ozaki_numa_blas.o
ZGEMM_OBJS := $(BUILD_DIR)/text_p4k_zgemm.o $(BUILD_DIR)/ozaki_zgemm.o
MXP_OBJS := $(BUILD_DIR)/ozaki_mxp.o $(BUILD_DIR)/ozaki_bf16_amx.o

NATIVE_LIBS_TARGETS := \
	$(BUILD_DIR)/libozaki_core.so \
	$(BUILD_DIR)/libozaki_dgemm.so \
	$(BUILD_DIR)/libozaki_mxp_native.so

NATIVE_TEST_TARGETS := \
	$(BUILD_DIR)/test_v2_high_s \
	$(BUILD_DIR)/test_mxp_native

.PHONY: quickcheck clean
quickcheck: $(NATIVE_TEST_TARGETS)
	$(BUILD_DIR)/test_v2_high_s --quick
	$(BUILD_DIR)/test_mxp_native

clean:
	rm -rf $(BUILD_DIR)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

# A build directory holds one profile at a time. Parallel profile builds use distinct directories.
$(PROFILE_STAMP): | $(BUILD_DIR)
# The new stamp must be newer than existing objects even at one-second timestamp resolution.
ifneq ($(wildcard $(BUILD_DIR)/*.o),)
	@sleep 1
endif
	@rm -f $(foreach variant,$(filter-out $(PROFILE),$(PROFILES)),$(BUILD_DIR)/.ozaki-profile-$(variant))
# Remove stale solver libraries before Python can select a different profile.
	@rm -f $(BUILD_DIR)/libozaki_mxp.so $(BUILD_DIR)/libozaki_mxp_native.so
ifeq ($(PROFILE),C)
	@rm -f $(BUILD_DIR)/amx_hetero_kernels.o
endif
	@touch $@

# Core and optional solver objects
# 4 KiB .text alignment markers lock hot-kernel offsets mod-4096 across TUs.
$(BUILD_DIR)/text_p4k_%.o: $(PROFILE_DEPS) | $(BUILD_DIR)
	printf '.text\n.p2align 12\n#ifdef __ELF__\n.section .note.GNU-stack,"",@progbits\n#endif\n' | $(CC) -c -x assembler-with-cpp -fPIC - -o $@

$(BUILD_DIR)/ozaki_moduli.o: src/ozaki_moduli.c src/ozaki_amx.h $(PROFILE_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_STRICT) -c $< -o $@

$(BUILD_DIR)/ozaki_amx_kernels.o: src/ozaki_amx_kernels.c src/ozaki_amx.h src/amx_hetero_kernels.h \
        src/ozaki_avx512_fp64.h $(AMX_EXTRA_DEPS) src/ozaki_pack_internal.h src/ozaki_l2_geom.h $(PROFILE_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_AMX) $(AMX_CPPFLAGS) -c $< -o $@

$(BUILD_DIR)/ozaki_scaling.o: src/ozaki_scaling.c src/ozaki_scaling.h src/ozaki_amx.h src/ozaki_util.h $(PROFILE_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_STRICT) -c $< -o $@

ifneq ($(PROFILE),C)
$(BUILD_DIR)/amx_hetero_kernels.o: src/amx_hetero_kernels.S $(PROFILE_DEPS) $(ASM_EXTRA_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_AMX) $(AMX_CPPFLAGS) -c $< -o $@
endif

$(BUILD_DIR)/ozaki_avx512_fp64.o: src/ozaki_avx512_fp64.c src/ozaki_avx512_fp64.h src/ozaki_amx.h \
        src/amx_hetero_kernels.h src/ozaki_blas.h src/ozaki_blas_internal.h $(PROFILE_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_AMX) -c $< -o $@

$(BUILD_DIR)/ozaki_numa_blas.o: src/ozaki_numa_blas.c src/ozaki_blas_internal.h src/ozaki_blas.h \
        src/ozaki_amx.h src/ozaki_avx512_fp64.h src/ozaki_x86_baseline.h src/ozaki_pack_internal.h src/ozaki_l2_geom.h $(PROFILE_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_AMX) -c $< -o $@

$(BUILD_DIR)/ozaki_zgemm.o: src/ozaki_zgemm.c src/ozaki_zgemm.h src/ozaki_blas_internal.h src/ozaki_blas.h \
        src/ozaki_amx.h src/ozaki_avx512_fp64.h src/ozaki_pack_internal.h src/ozaki_l2_geom.h $(PROFILE_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_AMX) -c $< -o $@

MXP_HEADERS := src/ozaki_blas_internal.h src/ozaki_mxp.h src/ozaki_mxp_internal.h src/ozaki_blas.h src/ozaki_amx.h src/ozaki_avx512_fp64.h

$(BUILD_DIR)/ozaki_mxp.o: src/ozaki_mxp.c $(MXP_HEADERS) src/ozaki_bf16_amx.h $(PROFILE_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_AMX) -DOZAKI_MXP_ENABLE_MKL=1 $(OMP_COMPILE_FLAGS) $(MKL_CFLAGS) -c $< -o $@

$(BUILD_DIR)/ozaki_mxp_native.o: src/ozaki_mxp.c $(MXP_HEADERS) $(PROFILE_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_AMX) -DOZAKI_MXP_ENABLE_MKL=0 -c $< -o $@

$(BUILD_DIR)/ozaki_bf16_amx.o: src/ozaki_bf16_amx.c src/ozaki_bf16_amx.h src/ozaki_amx.h src/ozaki_util.h $(PROFILE_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_AMX) -mamx-bf16 $(OMP_COMPILE_FLAGS) -c $< -o $@

# This entry can run before either hardware support or Linux tile access is known.
$(BUILD_DIR)/libozaki_preload.o: src/libozaki_preload.c src/ozaki_blas_internal.h src/ozaki_x86_baseline.h \
        src/ozaki_zgemm.h src/ozaki_blas.h src/ozaki_amx.h $(PROFILE_DEPS) | $(BUILD_DIR)
	$(CC) -std=gnu11 -O3 -fno-finite-math-only -fno-reciprocal-math $(ICX_FP_FLAGS) -fPIC -march=x86-64 -Wall -Wextra -pthread $(EXTRA_CFLAGS) -c $< -o $@

# The preload entry and native solver have no external BLAS dependency.
$(BUILD_DIR)/libozaki_dgemm.so: $(BUILD_DIR)/libozaki_preload.o $(ZGEMM_OBJS) $(BLAS_OBJS) $(CORE_OBJS)
	$(CC) $(CFLAGS_BASE) -shared -Wl,-z,defs $^ -o $@ -lm -pthread -ldl

$(BUILD_DIR)/libozaki_core.so: $(ZGEMM_OBJS) $(BLAS_OBJS) $(CORE_OBJS)
	$(CC) $(CFLAGS_BASE) -shared -Wl,-z,defs $^ -o $@ -lm -pthread

$(BUILD_DIR)/libozaki_mxp.so: $(MXP_OBJS) $(BUILD_DIR)/libozaki_core.so
	$(CC) $(CFLAGS_BASE) $(OMP_COMPILE_FLAGS) -shared $(MXP_OBJS) -o $@ -L$(BUILD_DIR) -lozaki_core -Wl,-rpath,'$$ORIGIN' $(LDLIBS_BASE) -ldl

$(BUILD_DIR)/libozaki_mxp_native.so: $(BUILD_DIR)/ozaki_mxp_native.o $(BUILD_DIR)/libozaki_core.so $(BUILD_DIR)/text_p4k_mxp.o
	$(CC) $(CFLAGS_BASE) -shared -Wl,-z,defs $(BUILD_DIR)/text_p4k_mxp.o $< -o $@ -L$(BUILD_DIR) -lozaki_core -Wl,-rpath,'$$ORIGIN' -lm -pthread

# Correctness checks
SOLVER_CLIENT_HEADERS := src/ozaki_zgemm.h src/ozaki_mxp.h src/ozaki_mxp_internal.h src/ozaki_blas.h src/ozaki_amx.h

$(BUILD_DIR)/test_ozaki_amx.o: $(TEST_DIR)/test_ozaki_amx.c src/ozaki_amx.h $(PROFILE_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_STRICT) $(MKL_CFLAGS) -c $< -o $@

$(BUILD_DIR)/test_full_blas.o: $(TEST_DIR)/test_full_blas.c src/ozaki_blas.h src/ozaki_amx.h $(PROFILE_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_STRICT) $(MKL_CFLAGS) -c $< -o $@

$(BUILD_DIR)/test_zgemm_mxp.o: $(TEST_DIR)/test_zgemm_mxp.c $(SOLVER_CLIENT_HEADERS) $(PROFILE_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_STRICT) $(OMP_COMPILE_FLAGS) $(MKL_CFLAGS) -c $< -o $@

$(BUILD_DIR)/test_ozaki_amx: $(BUILD_DIR)/test_ozaki_amx.o $(CORE_OBJS)
	$(CC) $(CFLAGS_BASE) $^ -o $@ $(LDLIBS_BASE)

$(BUILD_DIR)/test_v2_high_s: $(TEST_DIR)/test_v2_high_s.c $(TEST_DIR)/test_v2_refb.h src/ozaki_scaling.h \
        src/ozaki_blas.h src/ozaki_zgemm.h $(ZGEMM_OBJS) $(BLAS_OBJS) $(CORE_OBJS) $(PROFILE_DEPS)
	$(CC) $(CFLAGS_STRICT) $(filter %.c %.o,$^) -o $@ -lm -pthread

$(BUILD_DIR)/test_full_blas: $(BUILD_DIR)/test_full_blas.o $(BLAS_OBJS) $(CORE_OBJS)
	$(CC) $(CFLAGS_BASE) $^ -o $@ $(LDLIBS_BASE)

$(BUILD_DIR)/test_zgemm_mxp: $(BUILD_DIR)/test_zgemm_mxp.o $(ZGEMM_OBJS) $(MXP_OBJS) $(BLAS_OBJS) $(CORE_OBJS)
	$(CC) $(CFLAGS_BASE) $(OMP_COMPILE_FLAGS) $^ -o $@ $(LDLIBS_BASE) -ldl

$(BUILD_DIR)/test_mxp_native: $(TEST_DIR)/test_zgemm_mxp.c $(SOLVER_CLIENT_HEADERS) $(BUILD_DIR)/libozaki_mxp_native.so $(PROFILE_DEPS)
	$(CC) $(CFLAGS_STRICT) -DTEST_MXP_NATIVE_ONLY $< -o $@ -L$(BUILD_DIR) -lozaki_mxp_native -Wl,-rpath,'$$ORIGIN' -lm -pthread

# Benchmarks
CLIENT_HEADERS := $(BENCH_DIR)/bench_client.h $(BENCH_DIR)/bench_audit_common.h
STANDALONE_HEADERS := $(CLIENT_HEADERS) $(BENCH_DIR)/bench_standalone.h

$(BUILD_DIR)/bench_v2_high_s: $(BENCH_DIR)/bench_v2_high_s.c $(TEST_DIR)/test_v2_refb.h \
        $(BENCH_DIR)/bench_audit_common.h src/ozaki_scaling.h src/ozaki_blas.h src/ozaki_avx512_fp64.h $(BLAS_OBJS) $(CORE_OBJS) $(PROFILE_DEPS)
	$(CC) $(CFLAGS_AMX) $(REFB_CPPFLAGS) -DBENCH_V2_HAVE_ACCU $(filter %.c %.o,$^) -o $@ -lm -pthread

$(BUILD_DIR)/bench_preload_mkl: PRELOAD_MODE := BENCH_PRELOAD_STANDALONE
$(BUILD_DIR)/bench_preload_zgemm: PRELOAD_MODE := BENCH_PRELOAD_ZGEMM_STANDALONE
$(BUILD_DIR)/bench_preload_mkl $(BUILD_DIR)/bench_preload_zgemm: $(BENCH_DIR)/bench_zgemm_mxp.c \
        $(BENCH_DIR)/bench_preload.inc $(CLIENT_HEADERS) $(PROFILE_DEPS) | $(BUILD_DIR)
	$(CC) -std=gnu11 -O3 -march=sapphirerapids -Wall -Wextra -pthread -Isrc $(EXTRA_CFLAGS) -D$(PRELOAD_MODE) $(MKL_CFLAGS) $< -o $@ $(MKL_RT_LDFLAGS) $(OMP_LDFLAGS) -lm -pthread

$(BUILD_DIR)/bench_ozaki_standalone.o: $(BENCH_DIR)/bench_ozaki_standalone.c $(STANDALONE_HEADERS) \
        src/ozaki_blas.h src/ozaki_amx.h $(PROFILE_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_AMX) -c $< -o $@

$(BUILD_DIR)/bench_mkl_standalone: $(BENCH_DIR)/bench_blas_standalone.c $(STANDALONE_HEADERS) $(PROFILE_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_AMX) -DBLAS_ENGINE_MKL $(MKL_CFLAGS) $< -o $@ $(LDLIBS_BASE)

$(BUILD_DIR)/bench_openblas_standalone: $(BENCH_DIR)/bench_blas_standalone.c $(STANDALONE_HEADERS) $(PROFILE_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_AMX) -DBLAS_ENGINE_OPENBLAS $(OPENBLAS_CFLAGS) $< -o $@ $(OPENBLAS_LDFLAGS) -lm -pthread

$(BUILD_DIR)/bench_ozaki_standalone: $(BUILD_DIR)/bench_ozaki_standalone.o $(BLAS_OBJS) $(CORE_OBJS)
	$(CC) $(CFLAGS_BASE) $^ -o $@ -lm -pthread

$(BUILD_DIR)/bench_accuracy_boundary.o: $(BENCH_DIR)/bench_accuracy_boundary.c src/ozaki_amx.h $(PROFILE_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_STRICT) $(MKL_CFLAGS) -c $< -o $@

$(BUILD_DIR)/bench_accuracy_boundary: $(BUILD_DIR)/bench_accuracy_boundary.o $(CORE_OBJS)
	$(CC) $(CFLAGS_BASE) $^ -o $@ $(LDLIBS_BASE)

SOLVER_BENCH_HEADERS := $(SOLVER_CLIENT_HEADERS) src/ozaki_bf16_amx.h $(CLIENT_HEADERS)

$(BUILD_DIR)/bench_zgemm_mxp.o: $(BENCH_DIR)/bench_zgemm_mxp.c $(SOLVER_BENCH_HEADERS) $(PROFILE_DEPS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_AMX) $(MKL_CFLAGS) -c $< -o $@

$(BUILD_DIR)/bench_zgemm_mxp: $(BUILD_DIR)/bench_zgemm_mxp.o $(ZGEMM_OBJS) $(MXP_OBJS) $(BLAS_OBJS) $(CORE_OBJS)
	$(CC) $(CFLAGS_BASE) $(OMP_COMPILE_FLAGS) $^ -o $@ $(LDLIBS_BASE) -ldl

$(BUILD_DIR)/bench_zgemm_mxp_native: $(BENCH_DIR)/bench_zgemm_mxp.c $(SOLVER_BENCH_HEADERS) \
        $(BUILD_DIR)/libozaki_mxp_native.so $(BUILD_DIR)/libozaki_core.so $(PROFILE_DEPS)
	$(CC) $(CFLAGS_AMX) -DBENCH_MXP_NATIVE_ONLY $(MKL_CFLAGS) $< -o $@ -L$(BUILD_DIR) -lozaki_mxp_native -lozaki_core -Wl,-rpath,'$$ORIGIN' $(LDLIBS_BASE) -ldl

# Track private includes without splitting inlined compilation units.
module_objects := $(addprefix $(BUILD_DIR)/ozaki_,amx_kernels.o avx512_fp64.o \
                  numa_blas.o zgemm.o mxp.o mxp_native.o)
$(module_objects): CFLAGS_AMX += -MMD -MP
-include $(module_objects:.o=.d)
