/* ============================================================================
 * 1. Linux NUMA Topology Auto-Detection (sched_getaffinity + sysfs cpulist)
 * ============================================================================ */

/* Snapshot initial process CPU affinity & cache sizes BEFORE main() / libiomp5
 * pins the main thread to a single CPU (zero hot-path syscalls). */
static cpu_set_t g_numa_init_aff;
static int g_numa_init_aff_valid = 0;
static const char *g_ozaki_sysfs_root = "/sys";
static size_t g_ozaki_l2_bytes = 2u << 20;
static size_t g_ozaki_l3_bytes = 60u << 20;

static OZAKI_X86_BASELINE int parse_int_file(const char *path, int *out_val) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    char buf[64];
    int ok = (fgets(buf, (int)sizeof(buf), fp) != NULL);
    fclose(fp);
    if (!ok) return -1;
    char *end = NULL;
    long v = strtol(buf, &end, 10);
    if (end == buf) return -1;
    *out_val = (int)v;
    return 0;
}

static OZAKI_X86_BASELINE int try_parse_cache_size_file(const char *path,
                                                        size_t min_bytes, size_t max_bytes,
                                                        size_t *out_bytes) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    char buf[64];
    int ok = (fgets(buf, (int)sizeof(buf), fp) != NULL);
    fclose(fp);
    if (!ok) return -1;
    char *end = NULL;
    unsigned long long val = strtoull(buf, &end, 10);
    if (end == buf || val == 0ULL) return -1;
    size_t shift = 0u;
    if (*end == 'K' || *end == 'k') shift = 10u;
    else if (*end == 'M' || *end == 'm') shift = 20u;
    else if (*end == 'G' || *end == 'g') shift = 30u;
    else if (*end != '\0' && !isspace((unsigned char)*end)) return -1;
    if (shift && val > (unsigned long long)(SIZE_MAX >> shift)) {
        *out_bytes = max_bytes;
        return 0;
    }
    size_t bytes = (size_t)(val << shift);
    if (bytes < min_bytes) bytes = min_bytes;
    if (bytes > max_bytes) bytes = max_bytes;
    *out_bytes = bytes;
    return 0;
}

static OZAKI_X86_BASELINE size_t probe_cache_level_sysfs(const char *sysfs_root,
                                                         const cpu_set_t *aff,
                                                         int cache_idx,
                                                         size_t min_bytes, size_t max_bytes,
                                                         size_t fallback) {
    char path[256];
    size_t bytes = fallback;
    int n = snprintf(path, sizeof(path), "%s/devices/system/cpu/cpu0/cache/index%d/size",
                     sysfs_root, cache_idx);
    if (n > 0 && (size_t)n < sizeof(path) &&
        try_parse_cache_size_file(path, min_bytes, max_bytes, &bytes) == 0) return bytes;

    if (aff) {
        const int max_cpu_scan = (CPU_SETSIZE < 1024) ? CPU_SETSIZE : 1024;
        for (int c = 1; c < max_cpu_scan; ++c) {
            if (!CPU_ISSET(c, aff)) continue;
            n = snprintf(path, sizeof(path), "%s/devices/system/cpu/cpu%d/cache/index%d/size",
                         sysfs_root, c, cache_idx);
            if (n > 0 && (size_t)n < sizeof(path) &&
                try_parse_cache_size_file(path, min_bytes, max_bytes, &bytes) == 0) return bytes;
        }
    } else {
        for (int c = 1; c < 64; ++c) {
            n = snprintf(path, sizeof(path), "%s/devices/system/cpu/cpu%d/cache/index%d/size",
                         sysfs_root, c, cache_idx);
            if (n > 0 && (size_t)n < sizeof(path) &&
                try_parse_cache_size_file(path, min_bytes, max_bytes, &bytes) == 0) return bytes;
        }
    }
    return fallback;
}

static OZAKI_X86_BASELINE void detect_cache_sizes_sysfs(const char *sysfs_root,
                                                        const cpu_set_t *aff,
                                                        size_t *out_l2, size_t *out_l3) {
    *out_l2 = probe_cache_level_sysfs(sysfs_root, aff, 2, 256u << 10, 16u << 20, 2u << 20);
    *out_l3 = probe_cache_level_sysfs(sysfs_root, aff, 3, 8u << 20, 2048u << 20, 60u << 20);
}

__attribute__((constructor)) OZAKI_X86_BASELINE
static void ozaki_numa_snapshot_init_affinity(void) {
    CPU_ZERO(&g_numa_init_aff);
    if (sched_getaffinity(0, sizeof(g_numa_init_aff), &g_numa_init_aff) == 0 &&
        CPU_COUNT(&g_numa_init_aff) > 0) {
        g_numa_init_aff_valid = 1;
    }
    detect_cache_sizes_sysfs(g_ozaki_sysfs_root,
                             g_numa_init_aff_valid ? &g_numa_init_aff : NULL,
                             &g_ozaki_l2_bytes, &g_ozaki_l3_bytes);
}

static OZAKI_X86_BASELINE int parse_cpulist_file(const char *path, cpu_set_t *out_set) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    char buf[1024];
    if (!fgets(buf, (int)sizeof(buf), fp)) {
        fclose(fp);
        return -1;
    }
    fclose(fp);

    CPU_ZERO(out_set);
    int found = 0;
    const char *p = buf;
    while (*p) {
        while (*p && (isspace((unsigned char)*p) || *p == ',')) ++p;
        if (!*p) break;
        char *end = NULL;
        long lo = strtol(p, &end, 10);
        if (end == p) break;
        long hi = lo;
        p = end;
        if (*p == '-') {
            ++p;
            hi = strtol(p, &end, 10);
            if (end == p) break;
            p = end;
        }
        if (lo < 0) lo = 0;
        if (hi >= CPU_SETSIZE) hi = CPU_SETSIZE - 1;
        for (long c = lo; c <= hi; ++c) {
            CPU_SET((int)c, out_set);
            found++;
        }
    }
    return (found > 0) ? 0 : -1;
}

static OZAKI_X86_BASELINE int topo_assign_cpu(ozaki_numa_topo_ex_t *out, int sock_pkg[2],
                                              int cpu, int pkg) {
    int slot = -1;
    if (sock_pkg[0] == -1 || sock_pkg[0] == pkg) { sock_pkg[0] = pkg; slot = 0; }
    else if (sock_pkg[1] == -1 || sock_pkg[1] == pkg) { sock_pkg[1] = pkg; slot = 1; }
    if (slot == 0 && out->n_sock0 < OZAKI_MAX_CPUS_PER_SOCK) {
        out->cpus_sock0[out->n_sock0++] = cpu;
        return 1;
    }
    if (slot == 1 && out->n_sock1 < OZAKI_MAX_CPUS_PER_SOCK) {
        out->cpus_sock1[out->n_sock1++] = cpu;
        return 1;
    }
    return 0;
}

static OZAKI_X86_BASELINE int cpu_read_pkg_id(const char *sysfs_root, int cpu) {
    char ppath[256];
    int pkg = -1;
    int n = snprintf(ppath, sizeof(ppath), "%s/devices/system/cpu/cpu%d/topology/physical_package_id",
                     sysfs_root, cpu);
    if (n <= 0 || (size_t)n >= sizeof(ppath)) return -1;
    return (parse_int_file(ppath, &pkg) == 0 && pkg >= 0) ? pkg : -1;
}

static OZAKI_X86_BASELINE int topo_place_known_pkgs(ozaki_numa_topo_ex_t *out,
                                                    const cpu_set_t *aff,
                                                    cpu_set_t *placed,
                                                    int max_cpu_scan,
                                                    const char *sysfs_root,
                                                    int sock_pkg[2]) {
    int any_pkg = 0;
    for (int c = 0; c < max_cpu_scan; ++c) {
        if (!CPU_ISSET(c, aff) || CPU_ISSET(c, placed)) continue;
        int pkg = cpu_read_pkg_id(sysfs_root, c);
        if (pkg >= 0) {
            any_pkg = 1;
            if (topo_assign_cpu(out, sock_pkg, c, pkg)) CPU_SET(c, placed);
        }
    }
    return any_pkg;
}

static OZAKI_X86_BASELINE void topo_collect_unplaced(ozaki_numa_topo_ex_t *out,
                                                     const cpu_set_t *aff,
                                                     cpu_set_t *placed,
                                                     int max_cpu_scan,
                                                     const char *sysfs_root,
                                                     int sock_pkg[2]) {
    (void)topo_place_known_pkgs(out, aff, placed, max_cpu_scan, sysfs_root, sock_pkg);
    for (int c = 0; c < max_cpu_scan; ++c) {
        if (!CPU_ISSET(c, aff) || CPU_ISSET(c, placed)) continue;
        int prefer_s1 = (out->n_sock1 > 0 &&
                         (out->n_sock1 < out->n_sock0 || (out->n_sock1 == out->n_sock0 && c >= 32)));
        if (prefer_s1) {
            if (out->n_sock1 < OZAKI_MAX_CPUS_PER_SOCK) {
                out->cpus_sock1[out->n_sock1++] = c;
                CPU_SET(c, placed);
            } else if (out->n_sock0 < OZAKI_MAX_CPUS_PER_SOCK) {
                out->cpus_sock0[out->n_sock0++] = c;
                CPU_SET(c, placed);
            }
        } else {
            if (out->n_sock0 < OZAKI_MAX_CPUS_PER_SOCK) {
                out->cpus_sock0[out->n_sock0++] = c;
                CPU_SET(c, placed);
            } else if (out->n_sock1 < OZAKI_MAX_CPUS_PER_SOCK) {
                out->cpus_sock1[out->n_sock1++] = c;
                CPU_SET(c, placed);
            }
        }
    }
}

static OZAKI_X86_BASELINE int detect_topology_from_sysfs(const char *sysfs_root,
                                                         const cpu_set_t *aff,
                                                         ozaki_numa_topo_ex_t *out) {
    memset(out, 0, sizeof(*out));
    detect_cache_sizes_sysfs(sysfs_root, aff, &out->l2_bytes, &out->l3_bytes);

    const int max_cpu_scan = (CPU_SETSIZE < 1024) ? CPU_SETSIZE : 1024;
    int sock_pkg[2] = {-1, -1};
    cpu_set_t placed;
    CPU_ZERO(&placed);

    /* Aggregate SNC-2/SNC-4 NUMA nodes belonging to the same physical socket via
     * physical_package_id while preserving NUMA-node CPU order within each socket.
     * Prefer any known package ID on the same NUMA node before falling back, and
     * sweep any remaining unclassified CPUs at the end so none are dropped. */
    int found_nodes = 0;
    int unplaced_nodes[64];
    int n_unplaced_nodes = 0;
    for (int node = 0; node < 64; ++node) {
        char npath[256];
        cpu_set_t node_set;
        int nn = snprintf(npath, sizeof(npath), "%s/devices/system/node/node%d/cpulist", sysfs_root, node);
        if (nn <= 0 || (size_t)nn >= sizeof(npath) || parse_cpulist_file(npath, &node_set) != 0) continue;
        found_nodes++;

        int node_pkg = -1;
        for (int c = 0; c < max_cpu_scan; ++c) {
            if (!CPU_ISSET(c, aff) || !CPU_ISSET(c, &node_set)) continue;
            node_pkg = cpu_read_pkg_id(sysfs_root, c);
            if (node_pkg >= 0) break;
        }
        if (node_pkg < 0) {
            for (int c = 0; c < max_cpu_scan; ++c) {
                if (!CPU_ISSET(c, &node_set)) continue;
                node_pkg = cpu_read_pkg_id(sysfs_root, c);
                if (node_pkg >= 0) break;
            }
        }
        if (node_pkg < 0) {
            unplaced_nodes[n_unplaced_nodes++] = node;
            continue;
        }
        for (int c = 0; c < max_cpu_scan; ++c) {
            if (!CPU_ISSET(c, aff) || !CPU_ISSET(c, &node_set) || CPU_ISSET(c, &placed)) continue;
            int pkg = cpu_read_pkg_id(sysfs_root, c);
            if (pkg < 0) pkg = node_pkg;
            if (topo_assign_cpu(out, sock_pkg, c, pkg)) CPU_SET(c, &placed);
        }
    }
    if (found_nodes > 0) {
        /* Place any unplaced CPUs with real physical_package_id before assigning
         * synthetic virtual packages to unlabeled NUMA nodes (prevents splitting a real socket). */
        (void)topo_place_known_pkgs(out, aff, &placed, max_cpu_scan, sysfs_root, sock_pkg);
        for (int idx = 0; idx < n_unplaced_nodes; ++idx) {
            int node = unplaced_nodes[idx];
            char npath[256];
            cpu_set_t node_set;
            int nn = snprintf(npath, sizeof(npath), "%s/devices/system/node/node%d/cpulist", sysfs_root, node);
            if (nn <= 0 || (size_t)nn >= sizeof(npath) || parse_cpulist_file(npath, &node_set) != 0) continue;
            int fallback_pkg = (sock_pkg[0] == -1 || sock_pkg[1] == -1)
                ? (-1000 - node)
                : ((out->n_sock1 < out->n_sock0) ? sock_pkg[1] : sock_pkg[0]);
            for (int c = 0; c < max_cpu_scan; ++c) {
                if (!CPU_ISSET(c, aff) || !CPU_ISSET(c, &node_set) || CPU_ISSET(c, &placed)) continue;
                if (topo_assign_cpu(out, sock_pkg, c, fallback_pkg)) CPU_SET(c, &placed);
            }
        }
        topo_collect_unplaced(out, aff, &placed, max_cpu_scan, sysfs_root, sock_pkg);
    }
    out->num_numa_nodes = found_nodes;

    if (found_nodes == 0) {
        /* Fallback when sysfs node cpulists are unavailable: try physical_package_id,
         * else split 0..31 -> S0 and 32.. -> S1 (preserving legacy container fallback). */
        if (topo_place_known_pkgs(out, aff, &placed, max_cpu_scan, sysfs_root, sock_pkg)) {
            topo_collect_unplaced(out, aff, &placed, max_cpu_scan, sysfs_root, sock_pkg);
        } else {
            for (int c = 0; c < max_cpu_scan; ++c) {
                if (!CPU_ISSET(c, aff)) continue;
                if (c < 32 && out->n_sock0 < OZAKI_MAX_CPUS_PER_SOCK) {
                    out->cpus_sock0[out->n_sock0++] = c;
                    CPU_SET(c, &placed);
                } else if (c >= 32 && out->n_sock1 < OZAKI_MAX_CPUS_PER_SOCK) {
                    out->cpus_sock1[out->n_sock1++] = c;
                    CPU_SET(c, &placed);
                }
            }
            topo_collect_unplaced(out, aff, &placed, max_cpu_scan, sysfs_root, sock_pkg);
        }
    }

    if (out->n_sock0 == 0 && out->n_sock1 > 0) {
        out->n_sock0 = out->n_sock1;
        memcpy(out->cpus_sock0, out->cpus_sock1, (size_t)out->n_sock0 * sizeof(int));
        out->n_sock1 = 0;
    }
    if (out->n_sock0 == 0) {
        for (int c = 0; c < max_cpu_scan && out->n_sock0 < OZAKI_MAX_CPUS_PER_SOCK; ++c) {
            if (CPU_ISSET(c, aff)) out->cpus_sock0[out->n_sock0++] = c;
        }
    }
    if (out->n_sock0 == 0) {
        out->n_sock0 = 1;
        out->cpus_sock0[0] = 0;
    }

    out->num_sockets = (out->n_sock1 > 0) ? 2 : 1;
    if (out->num_numa_nodes < out->num_sockets) out->num_numa_nodes = out->num_sockets;
    out->total_cpus = out->n_sock0 + out->n_sock1;
    return 0;
}

OZAKI_X86_BASELINE
int ozaki_numa_detect_topology_ex_internal(ozaki_numa_topo_ex_t *out_topo) {
    if (!out_topo) return -1;

    cpu_set_t aff;
    CPU_ZERO(&aff);
    if (sched_getaffinity(0, sizeof(aff), &aff) != 0) {
        if (g_numa_init_aff_valid) {
            aff = g_numa_init_aff;
        } else {
            long nproc = sysconf(_SC_NPROCESSORS_ONLN);
            if (nproc < 1) nproc = 1;
            if (nproc > OZAKI_MAX_TOTAL_CPUS) nproc = OZAKI_MAX_TOTAL_CPUS;
            if (nproc > CPU_SETSIZE) nproc = CPU_SETSIZE;
            for (int c = 0; c < (int)nproc; ++c) CPU_SET(c, &aff);
        }
    } else if (CPU_COUNT(&aff) == 1 && g_numa_init_aff_valid &&
               CPU_COUNT(&g_numa_init_aff) > 1) {
        aff = g_numa_init_aff;
    }

    return detect_topology_from_sysfs(g_ozaki_sysfs_root, &aff, out_topo);
}

OZAKI_X86_BASELINE
int ozaki_numa_detect_topology(ozaki_numa_topo_t *out_topo) {
    if (!out_topo) return -1;
    ozaki_numa_topo_ex_t ex;
    if (ozaki_numa_detect_topology_ex_internal(&ex) != 0) return -1;
    memset(out_topo, 0, sizeof(*out_topo));
    out_topo->n_sock0 = ex.n_sock0 > 32 ? 32 : ex.n_sock0;
    out_topo->n_sock1 = ex.n_sock1 > 32 ? 32 : ex.n_sock1;
    memcpy(out_topo->cpus_sock0, ex.cpus_sock0, (size_t)out_topo->n_sock0 * sizeof(int));
    memcpy(out_topo->cpus_sock1, ex.cpus_sock1, (size_t)out_topo->n_sock1 * sizeof(int));
    out_topo->num_sockets = (out_topo->n_sock1 > 0) ? 2 : 1;
    out_topo->total_cpus = out_topo->n_sock0 + out_topo->n_sock1;
    return 0;
}

/* ============================================================================
 * 2. Shape Routing Heuristic & Per-(nthreads, N) Optimal Tuning Selection
 * ============================================================================ */

int ozaki_blas_should_use_amx(int M, int N, int K, int nthreads) {
    (void)nthreads;
    if (M <= 0 || N <= 0 || K <= 0) return 0;

    int has_env = 0;
    int min_dim = ozaki_parse_env_int("OZAKI_MIN_DIM", 1536, &has_env);
    if (min_dim < 0) min_dim = 0;

    if (M < min_dim || N < min_dim || K < min_dim) return 0;

    double vol = (double)M * (double)N * (double)K;
    double min_vol = has_env
        ? ((double)min_dim * (double)min_dim * (double)min_dim)
        : (2048.0 * 2048.0 * 2048.0);
    if (vol < min_vol) return 0;

    return 1;
}

static void env_switch(int *flags, const char *name, int bit, bool invert) {
    int present;
    int on = ozaki_parse_env_int(name, 0, &present) != 0;
    if (present) *flags = (on != invert) ? (*flags | bit) : (*flags & ~bit);
}

static void env_field(int *flags, const char *name, int shift, int mask) {
    int v = ozaki_parse_env_int(name, -1, NULL);
    if (v >= 0 && v <= mask) *flags = (*flags & ~(mask << shift)) | (v << shift);
}

static int env_block(const char *name, int fallback, int unit, int limit) {
    int v = ozaki_parse_env_int(name, 0, NULL);
    if (v < unit) return fallback;
    return limit && v > limit ? limit : v / unit * unit;
}

static int superblock_tiles(int size) {
    if (size <= 32) return 1;
    return size >= 32767 * 32 ? 32767 : (size + 31) / 32;
}

static void apply_env_tuning_overrides(ozaki_amx_config_t *cfg, int *ml3, int *flags,
                                       int ctx_extra_flags, int allow_cfg_override) {
    if (allow_cfg_override && cfg) {
        cfg->mc = env_block("OZAKI_MC", cfg->mc, 32, 1024);
        cfg->nc = env_block("OZAKI_NC", cfg->nc, 32, 512);
        cfg->kc = env_block("OZAKI_KC", cfg->kc, 64, 0);
        int present;
        int stream = ozaki_parse_env_int("OZAKI_STREAM_B", 0, &present);
        if (present) cfg->stream_b = stream != 0;
    }
    int orig = ml3 ? *ml3 : -1, explicit_ml3 = 0;
    if (ml3) *ml3 = ozaki_parse_env_int("OZAKI_ML3", orig, &explicit_ml3);
    if (!flags) return;

    /* A full mask wins over context extra flags, then per-field settings apply. */
    int was_l3 = *flags & 1024, full;
    *flags = ozaki_parse_env_int("OZAKI_FLAGS", *flags, &full);
    if (!full) {
        int extra = ctx_extra_flags, present = extra >= 0;
        if (!present) extra = ozaki_parse_env_int("OZAKI_EXTRA_FLAGS", 0, &present);
        if (present) *flags |= extra;
        else env_switch(flags, "OZAKI_MACRO_ROW", 512, false);
    }
    env_field(flags, "OZAKI_PM_CAP", 4, 15);
    int explicit_l3;
    int l3 = ozaki_parse_env_int("OZAKI_L3_KB", 0, &explicit_l3);
    if (explicit_l3) {
        if (l3) {
            *flags |= 1024;
            if (!full && ozaki_parse_env_int("OZAKI_MACRO_ROW", 1, NULL)) *flags |= 512;
        } else *flags &= ~1024;
    }
    env_switch(flags, "OZAKI_T_BAR", 256, true);
    env_field(flags, "OZAKI_KB_BAR", 11, 3);
    env_switch(flags, "OZAKI_NO_KB_ZIGZAG", 8192, false);
    env_switch(flags, "OZAKI_SB_ORDER", 16384, false);
    env_field(flags, "OZAKI_L3_PF2", 15, 3);

    *flags &= ~OZAKI_BYTE_PARTIALS; /* private, never an environment knob */
    if (!ml3) return;
    if (*flags & 1024) {
        /* Only an existing L3 superblock encodes two tile counts in ml3. */
        int packed = was_l3 && orig > 0 ? orig : 0;
        int m = (packed & 0xffff) * 32, n = (packed >> 16) * 32;
        int has_m, has_n;
        m = ozaki_parse_env_int("OZAKI_ML3_SB", m ? m : 4096, &has_m);
        n = ozaki_parse_env_int("OZAKI_NL3_SB", n ? n : 4096, &has_n);
        if (!was_l3 || has_m || has_n || *ml3 <= 0)
            *ml3 = superblock_tiles(m) | (superblock_tiles(n) << 16);
    } else if (was_l3 && !explicit_ml3) {
        *ml3 = -1;
    }
}

static int resolve_env_crt_pipe(double alpha, double beta) {
    if (alpha != 1.0 || beta != 0.0) return 0;
    int v = ozaki_parse_env_int("OZAKI_CRT_PIPE", 0, NULL);
    return v >= 0 && v <= 3 ? v : 0;
}

static int resolve_env_scaleb_dual(void) {
    return ozaki_parse_env_int("OZAKI_SCALEB_DUAL", 1, NULL) != 0;
}

static int resolve_env_encb_split(int plan_nt) {
    int has = 0;
    int v = ozaki_parse_env_int("OZAKI_ENCB_SPLIT", 0, &has);
    if (has) {
        if (v <= 0 || plan_nt <= 1) return 0;
        return (v >= plan_nt) ? (plan_nt - 1) : v;
    }
    if (plan_nt < 4) return 0;
    int kb = (plan_nt * 5 + 4) / 8; /* ~62.5% -> 20 of 32 workers */
    if (kb < 1) kb = 1;
    if (kb >= plan_nt) kb = plan_nt - 1;
    return kb;
}

static int resolve_env_copy_threads(int max_avail) {
    int def_t = (max_avail < 16) ? max_avail : 16;
    if (def_t < 1) def_t = 1;
    int has = 0;
    int v = ozaki_parse_env_int("OZAKI_COPY_THREADS", def_t, &has);
    if (!has) return def_t;
    if (v < 1) v = 1;
    if (v > OZAKI_MAX_COPY_WORKERS) v = OZAKI_MAX_COPY_WORKERS;
    if (v > max_avail) v = max_avail;
    return v;
}

static ozaki_amx_config_t resolve_b_pack_cfg(int plan_threads, int num_sockets,
                                             int M_plan, int N_plan, int K,
                                             const ozaki_amx_config_t *cfg_override) {
    if (cfg_override) return ozaki_normalize_cfg(cfg_override);
    ozaki_amx_config_t cfg_b = ozaki_amx_default_config();
    ozaki_blas_select_tuning(plan_threads, num_sockets, M_plan, N_plan, K, &cfg_b, NULL, NULL);
    cfg_b.kc = env_block("OZAKI_KC", cfg_b.kc, 64, 0);
    return cfg_b;
}

static const char *dual_b_desc_str(ozaki_dual_b_mode_t mode, int split_variant) {
    if (mode == OZAKI_DUAL_B_DUP) return "dup";
    if (split_variant == 2) return "split_fused";
    if (split_variant == 1) return "split_push";
    return "split";
}

void ozaki_select_concurrency(ozaki_op_kind_t op,
                              int M, int N, int K, int s,
                              int max_nt0, int max_nt1,
                              int *out_nt0, int *out_nt1) {
    if (max_nt0 < 1) max_nt0 = 1;
    if (max_nt1 < 0) max_nt1 = 0;
    int nt0 = max_nt0;
    int nt1 = max_nt1;

    if (ozaki_parse_env_int("OZAKI_ADAPTIVE_CONCURRENCY", 1, NULL) && M > 0 && N > 0 && K > 0) {
        double work = (double)M * (double)N * (double)K;
        double s_scale = (s >= 2) ? ((double)s / 16.0) : 1.0;
        double eff_work = work * s_scale;

        /* Preserve the calibrated single-socket cutoffs. Between them and
         * the full-work threshold, two sockets use up to 16 workers each. */
        int cap = 0;
        if (op == OZAKI_OP_DSYRK) {
            double tri = 0.5 * eff_work;
            if (N < 512 || tri < 1.5e8) {
                cap = 8;
                nt1 = 0;
            } else if (tri < 2.3e9) {
                cap = (nt1 || tri < 1.2e9) ? 16 : 24;
            }
        } else if (op == OZAKI_OP_DGEMM || op == OZAKI_OP_ZGEMM_2M || op == OZAKI_OP_ZGEMM_4M) {
            bool real = op == OZAKI_OP_DGEMM, two = op == OZAKI_OP_ZGEMM_2M;
            double tiny = real ? 3.5e8 : two ? 3.0e8 : 5.0e7;
            double full = real ? (s >= 2 && s <= 10 ? 9.0e9 : 3.5e9) : 3.0e9;
            double one_socket = real ? 1.2e9 : two ? 3.0e9 : 4.0e8;
            if (eff_work < tiny) {
                cap = two ? 16 : 8;
                nt1 = 0;
            } else if (M < 128) {
                nt1 = 0;
            } else if (eff_work < full && (nt1 || eff_work < one_socket)) {
                cap = 16;
            }
        }
        if (cap && nt0 > cap) nt0 = cap;
        if (cap && nt1 > cap) nt1 = cap;
    }

    if (out_nt0) *out_nt0 = nt0;
    if (out_nt1) *out_nt1 = nt1;
}

static int pick_balanced_pm(int plan_threads, int m_units, int n_units, int max_pm) {
    if (plan_threads <= 1) return 1;
    if (max_pm <= 0 || max_pm > 15) max_pm = 15;
    if (max_pm > plan_threads) max_pm = plan_threads;
    int best_pm = 1;
    int best_busy = -1;
    __uint128_t best_score = ~(__uint128_t)0;
    int64_t best_max_load = -1;
    int64_t best_perim = -1;
    for (int d = 1; d <= max_pm; ++d) {
        if ((plan_threads % d) != 0) continue;
        int pn = plan_threads / d;
        int busy_m = (d < m_units) ? d : m_units;
        int busy_n = (pn < n_units) ? pn : n_units;
        int busy = busy_m * busy_n;
        int64_t cm = (m_units + d - 1) / d;
        int64_t cn = (n_units + pn - 1) / pn;
        int64_t max_load = cm * cn;
        int64_t perim = cm + cn;
        __uint128_t score = (__uint128_t)max_load * (size_t)perim;
        if (busy > best_busy ||
            (busy == best_busy &&
             (best_max_load < 0 || score < best_score ||
              (score == best_score &&
               (max_load < best_max_load ||
                (max_load == best_max_load && perim < best_perim)))))) {
            best_busy = busy;
            best_score = score;
            best_max_load = max_load;
            best_perim = perim;
            best_pm = d;
        }
    }
    return best_pm;
}

void ozaki_blas_select_tuning(int plan_threads, int num_sockets, int M_plan, int N_plan, int K,
                              ozaki_amx_config_t *out_cfg,
                              int *out_ml3, int *out_flags) {
    ozaki_amx_config_t cfg = {512, 512, 1024, 1};
    int ml3 = -1;
    int flags = 11; /* NT_U8(1) | AMX_PF(2) | NO_NN_BAR(8) */

    int Mp = round_up_i(M_plan > 0 ? M_plan : 32, 32);
    int Np = round_up_i(N_plan > 0 ? N_plan : 32, 32);
    int Kp = round_up_i(K > 0 ? K : 64, 64);

    /* The calibrated 8192 grid is shared by a full socket and each
     * half-matrix in a dual-socket run. Keep the 16-worker grid distinct. */
    bool n8k = N_plan >= 6144 && N_plan <= 10240 && K >= 2048;
    bool single8k = num_sockets == 1 && M_plan >= 6144 && M_plan <= 10240 && plan_threads >= 24;
    bool dual8k = num_sockets >= 2 && M_plan >= 3072 && M_plan <= 5120 && plan_threads >= 12;
    if (n8k && (single8k || dual8k)) {
        cfg.nc = 256;
        int pm = plan_threads >= 24 ? 8 : 4;
        ml3 = pm == 8 ? 4096 : -1;
        flags |= (pm << 4) | 256 | 512;
    } else if (N_plan >= 12288 && plan_threads >= 24 && M_plan >= 2048 && K >= 2048) {
        /* For deep products with complete blocks on >=32c sockets (multiple of 16),
         * share packed A across 16 column-group workers (pm = plan_threads / 16) so
         * every worker keeps 16x16 tiles (1 MiB int32); exact pm=2, 1024x8192 on 32c. */
        int wide_pm = (plan_threads >= 32 && (plan_threads % 16) == 0) ? (plan_threads / 16) : 0;
        if (wide_pm > 8) wide_pm = 0;
        int wide_m_sb = wide_pm * 512;
        bool wide = num_sockets == 2 && wide_pm > 0 && K >= 16384 &&
                    M_plan % wide_m_sb == 0 && N_plan % 8192 == 0;
        /* KC=768 avoids a 128-wide tail at K=2048. */
        cfg.kc = K >= 4096 ? 640 : 768;
        ml3 = wide ? ((wide_m_sb / 32) | ((8192 / 32) << 16))
                   : ((2048 / 32) | ((4096 / 32) << 16));
        flags = OZAKI_L3_GRID_FLAGS(wide ? wide_pm : 4);
    } else if (N_plan >= 12288 && plan_threads >= 12 && plan_threads < 24 && K >= 2048) {
        if (M_plan >= 8192) {
            cfg.mc = 1024;
            flags = 1 | 2 | 256 | 512;
        } else {
            cfg.nc = 256;
            flags |= (4 << 4) | 256 | 512;
        }
    } else if (M_plan >= 512 && N_plan >= 512 && plan_threads >= 4) {
        /* Single-pass ping-pong for short K, balanced L3 grids for split K. */
        if (Kp <= 1024) {
            cfg.kc = Kp;
            cfg.mc = (Mp >= 1024) ? 512 : 256;
            cfg.nc = (Np >= 1024) ? 512 : 256;
            while (((Mp + cfg.mc - 1) / cfg.mc) * ((Np + cfg.nc - 1) / cfg.nc) < plan_threads) {
                if (cfg.mc >= cfg.nc && cfg.mc > 64) cfg.mc /= 2;
                else if (cfg.nc > 64) cfg.nc /= 2;
                else break;
            }
            int n_mb = (Mp + cfg.mc - 1) / cfg.mc;
            int n_nb = (Np + cfg.nc - 1) / cfg.nc;
            int pm = pick_balanced_pm(plan_threads, n_mb, n_nb, 15);
            if (cfg.nc == 512 && pm < plan_threads) {
                int pn = plan_threads / pm;
                int n_nb2 = (Np + 255) / 256;
                int load512 = ((n_nb + pn - 1) / pn) * 512;
                int load256 = ((n_nb2 + pn - 1) / pn) * 256;
                if (load256 < load512) {
                    cfg.nc = 256;
                    pm = pick_balanced_pm(plan_threads, n_mb, n_nb2, 15);
                }
            }
            flags |= ((pm & 0xF) << 4) | 256 | 512;
        } else {
            cfg.kc = (K >= 3072) ? 1024 : (K >= 1536) ? 768 : 640;
            if (cfg.kc >= Kp) {
                cfg.kc = ((Kp / 2) / 64) * 64;
                if (cfg.kc < 64) cfg.kc = 64;
            }
            cfg.mc = (Mp >= 2048) ? 256 : 128;
            cfg.nc = (Np >= 2048) ? 256 : 128;

            int m_tiles = Mp / 32;
            int n_tiles = Np / 32;
            int pm = pick_balanced_pm(plan_threads, m_tiles, n_tiles, 15);
            int pn = (plan_threads > 0) ? (plan_threads / pm) : 1;

            flags |= ((pm & 0xF) << 4) | 256 | 512;

            if (Kp > cfg.kc && m_tiles >= 16 && n_tiles >= 16) {
                int sb_mt = (m_tiles < 64) ? m_tiles : 64;
                int sb_nt = (n_tiles < 128) ? n_tiles : 128;
                while ((((sb_mt + pm - 1) / pm) * ((sb_nt + pn - 1) / pn)) > 256) {
                    if (sb_nt >= sb_mt && sb_nt > pn) sb_nt = (sb_nt + 1) / 2;
                    else if (sb_mt > pm) sb_mt = (sb_mt + 1) / 2;
                    else break;
                }
                ml3 = (int)(((unsigned)sb_mt & 0xFFFFu) | (((unsigned)sb_nt & 0x7FFFu) << 16));
                flags |= 1024; /* L3_KB 32x32 tile-exact partitioning + L2-fit C */
            }
        }
    } else if (N_plan >= 12288 || M_plan >= 12288) {
        flags |= 256;
    } else if (Mp < 3072) {
        /* Small shapes: ensure enough macro-tiles across plan_threads */
        while (plan_threads > 1 && (Mp / cfg.mc) < plan_threads && cfg.mc > 128) {
            cfg.mc /= 2;
        }
        if (Np <= 2048 && cfg.nc > 256) {
            cfg.nc = 256;
        }
    }

#if OZAKI_ASM_PROFILE != OZAKI_ASM_A
    /* Keep the row path for one worker when the per-tile ASM is unavailable. */
    if (plan_threads == 1 && num_sockets == 1) {
        flags |= 512;
        /* Limit a single worker's A sweep to about 8 MiB per slice. */
        if (Kp >= 4096) ml3 = (8u << 20) / Kp;
    }
#endif

    if (out_cfg) *out_cfg = cfg;
    if (out_ml3) *out_ml3 = ml3;
    if (out_flags) *out_flags = flags;
}
