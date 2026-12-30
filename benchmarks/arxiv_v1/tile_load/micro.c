/* Profile B tile-load experiment. One process per observation. */
#define _GNU_SOURCE
#include "bench_audit_common.h"
#include "ozaki_amx.h"
#include "amx_hetero_kernels.h"
#include <inttypes.h>
#include <sys/resource.h>

enum { ROWS=86, COLS=16, KT=16, S=16, PANEL=KT*2048, STRIPE=COLS*PANEL,
       RES=ROWS*COLS*1024, NCPU=64 };
/* CPU events in a pinned group per worker. */
enum { CYC, REF, OCR, BUSY, NC };
enum mode { FUSED, LOAD_T1, LOAD_PLAIN, DOT };
extern void loads_t1(const void *, size_t, int);
extern void loads_plain(const void *, size_t, int);
extern void dot_stream(const void *, const void *, size_t, int);

static const struct {
    uint8_t palette, pad[15];
    uint16_t cols[16];
    uint8_t rows[16];
} cfg __attribute__((aligned(64))) = {
    .palette=1, .cols={[0 ... 7]=64}, .rows={[0 ... 7]=16}
};
static ozaki_amx_moduli_t tbl;
static enum mode mode;
static int nt, slots;
static size_t span;
static int8_t *pool[2];
static pthread_barrier_t barrier;
static double begin, end, outside;

typedef struct {
    int id;
    int8_t *a, *b;
    int32_t *ping;
    uint8_t *rem;
    uint64_t units, count[NC];
    double elapsed;
} worker_t;
static worker_t workers[NCPU] __attribute__((aligned(64)));

static _Noreturn void fail(const char *s) {
    perror(s);
    exit(4);
}
static void pin(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu,&set);
    if (sched_setaffinity(0,sizeof(set),&set) || sched_getcpu()!=cpu) fail("affinity");
}
static void *local(size_t size,int node) {
    unsigned long mask=1ul<<node;
    void *p=mmap(NULL,size,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if (p==MAP_FAILED || syscall(SYS_mbind,p,size,AUDIT_MPOL_BIND,&mask,64ul,0))
        fail("NUMA allocation");
    if (size >= (2u<<20)) madvise(p,size,MADV_HUGEPAGE);
    return p;
}
static void fill(void *p,size_t bytes,uint64_t seed) {
    uint64_t *q=p;
    for (size_t i=0;i<bytes/8;i++) {
        seed ^= seed<<13; seed ^= seed>>7; seed ^= seed<<17;
        q[i]=seed;
    }
}
static void setup(worker_t *w) {
    pin(w->id);
    int node=w->id/32;
    if (syscall(SYS_arch_prctl,0x1023,18)) fail("AMX permission");
    if (mode==FUSED) {
        w->rem=local(RES,node);
        memset(w->rem,0,RES);
        w->ping=local(4096,node);
        memset(w->ping,0,4096);
    }
    if (mode==FUSED || mode==DOT) {
        if (slots) w->b=pool[node];
        else {
            w->b=local(STRIPE,node);
            fill(w->b,STRIPE,0x2020+w->id);
        }
    }
    w->a=local(span,node);
    fill(w->a,span,0x1010+w->id);
    _tile_loadconfig(&cfg);
}

/* Mirror residue_block in src/amx/schedule.inc. Keep the same hot 32 KiB
 * A panel for all rows, including the A prefetch target. Traverse 86x16
 * private byte tiles, with one 4 KiB ping tile and cross-row carry.
 * Each modulus starts fresh, then merges 15 times into cached residues.
 * Only G1 includes the last global streaming write and the CRT. */
static void block(worker_t *w,uint64_t pass) {
    int t=(pass/16)%S, merge=(pass%16)!=0;
    amx_row_kc_args_t a={
        .row={.ap=w->a,.c_inout=w->ping,.k_tiles=KT,.c_stride_bytes=64,
              .stream_b=1,.n_sub=COLS,.u8_row_stride=32,
              .mod_m=tbl.m[t],.mod_magic=tbl.magic_i32[t],
              .pf_l2=w->a,.pf_l2_stride=128,.pf_l2_steps=PANEL/128},
        .ping_alt=w->ping
    };
    for (int i=0;i<ROWS;i++) {
        int row=(pass&1) ? i : ROWS-1-i;
        int dir=(i&1) ? -1 : 1;
        int first=(i&1) ? COLS-1 : 0;
        uint8_t *r=w->rem+row*COLS*1024;
        /* Phase 40 E1b rotates B by one whole row per row-kernel call. */
        size_t slot=slots ? (w->id*131u+pass*ROWS+i)%slots : 0;
        a.row.bp=w->b+slot*STRIPE+first*PANEL;
        a.row.bp_step=dir*PANEL;
        a.row.u8_out=r+first*1024;
        a.row.u8_step=a.old_step=dir*1024;
        a.old=merge ? a.row.u8_out : NULL;
        a.row.reduce_last=(i==ROWS-1);
        amx_2x2_row_kc_asm(&a);
        a.row.prev_c_in=w->ping;
        a.row.prev_u8_in=r+(COLS-1-first)*1024;
        a.prev_old=merge ? a.row.prev_u8_in : NULL;
    }
}
static void reference(const char *file) {
    worker_t *w=&workers[0];
    setup(w);
    FILE *f=fopen(file,"wbx");
    if (!f) fail("reference");
    for (int i=0;i<16*S;i++) {
        block(w,i);
        if ((i%16==0 || i%16==15) && fwrite(w->rem,1,RES,f)!=RES) fail("write");
    }
    if (fclose(f)) fail("close");
    _tile_release();
    printf("BLOCK_CHECK moduli=16 passes=16 snapshots=32 bytes=%d\n",32*RES);
}

/* Exact user-space elapsed cycles. Reject the entire measurement on any
 * enabled/running time mismatch instead of scaling multiplexed counts. */
static void pmu_open(int *fds) {
    const unsigned config[NC]={PERF_COUNT_HW_CPU_CYCLES,PERF_COUNT_HW_REF_CPU_CYCLES,
                                0x012a,0x02b7};
    for (int j=0;j<NC;j++) {
        struct perf_event_attr p={
            .size=sizeof(p), .type=j<OCR ? PERF_TYPE_HARDWARE : PERF_TYPE_RAW,
            .config=config[j], .config1=j==OCR ? 0x73c004477ULL : 0,
            .disabled=j==0, .pinned=j==0, .exclude_kernel=1, .exclude_hv=1,
            .read_format=PERF_FORMAT_GROUP|PERF_FORMAT_TOTAL_TIME_ENABLED|
                         PERF_FORMAT_TOTAL_TIME_RUNNING
        };
        fds[j]=syscall(SYS_perf_event_open,&p,0,-1,j ? fds[0] : -1,0);
        if (fds[j]<0) fail("perf_event_open");
    }
}
static double outside_seconds(void) {
    FILE *f=fopen("/proc/stat","r");
    double u,n;
    struct rusage ru;
    if (!f || fscanf(f,"cpu %lf %lf",&u,&n)!=2 || getrusage(RUSAGE_SELF,&ru))
        fail("outside");
    fclose(f);
    return (u+n)/sysconf(_SC_CLK_TCK)-ru.ru_utime.tv_sec-ru.ru_utime.tv_usec*1e-6;
}
static uint64_t batch(worker_t *w,uint64_t i) {
    if (mode==FUSED) {
        block(w,i);
        return ROWS*COLS*KT;
    }
    if (mode==DOT) {
        dot_stream(w->a,w->b,span-1,16);
        return 16*COLS*KT;
    }
    int reps=(32*1024*1024)/span;
    if (mode==LOAD_T1) loads_t1(w->a,span,reps);
    else loads_plain(w->a,span,reps);
    return 32768;
}
static void *worker(void *arg) {
    worker_t *w=arg;
    int fds[NC];
    setup(w);
    pmu_open(fds);
    pthread_barrier_wait(&barrier);
    double t=audit_now_sec();
    uint64_t i=0;
    do { batch(w,i++); } while (audit_now_sec()-t<1.5);
    pthread_barrier_wait(&barrier);
    if (!w->id) {
        outside=outside_seconds();
        begin=audit_now_sec();
    }
    pthread_barrier_wait(&barrier);
    if (ioctl(fds[0],PERF_EVENT_IOC_ENABLE,PERF_IOC_FLAG_GROUP)) fail("enable");
    t=audit_now_sec();
    uint64_t units=0;
    i=0;
    do { units+=batch(w,i++); } while (audit_now_sec()-t < 5.5);
    w->elapsed=audit_now_sec()-t;
    if (ioctl(fds[0],PERF_EVENT_IOC_DISABLE,PERF_IOC_FLAG_GROUP)) fail("disable");
    pthread_barrier_wait(&barrier);
    if (!w->id) {
        end=audit_now_sec();
        outside=(outside_seconds()-outside)/(end-begin);
    }
    pthread_barrier_wait(&barrier);
    uint64_t vals[NC+3]={0};
    if (read(fds[0],vals,sizeof(vals))!=(ssize_t)sizeof(vals) || vals[0]!=NC ||
        !vals[1] || vals[1]!=vals[2] || !vals[3] || !vals[4] || sched_getcpu()!=w->id) {
        fprintf(stderr,"BAD_PMU cpu=%d enabled=%lu running=%lu\n",w->id,vals[1],vals[2]);
        exit(5);
    }
    w->units=units;
    for (int j=0;j<NC;j++) {
        w->count[j]=vals[j+3];
        close(fds[j]);
    }
    _tile_release();
    return NULL;
}
int main(int argc,char **argv) {
    if (argc!=3 || ozaki_amx_init_moduli(S,&tbl)) return 2;
    setbuf(stdout,NULL);
    span=PANEL;
    if (!strcmp(argv[1],"check")) { reference(argv[2]); return 0; }
    if (!strcmp(argv[1],"fused")) {
        if (!strcmp(argv[2],"L3")) slots=(16u<<20)/STRIPE;
        else if (!strcmp(argv[2],"DRAM")) slots=(512u<<20)/STRIPE;
        else if (strcmp(argv[2],"L2")) return 2;
    } else {
        if (!strcmp(argv[1],"load_t1")) mode=LOAD_T1;
        else if (!strcmp(argv[1],"load_plain")) mode=LOAD_PLAIN;
        else if (!strcmp(argv[1],"dot")) mode=DOT;
        else return 2;
        if (!strcmp(argv[2],"L2")) span=STRIPE;
        else if (strcmp(argv[2],"L1")) return 2;
    }
    nt=mode==FUSED ? NCPU : 1;
    if (slots) for (int node=0;node<2;node++) {
        size_t bytes=(size_t)slots*STRIPE;
        pool[node]=local(bytes,node);
        fill(pool[node],bytes,0xBEEF0001u+node);
    }
    printf("INPUT mode=%s target=%s cores=%d span=%zu B_slots_per_socket=%d "
           "kc=1024 s=16 warm_s=1.5 target_s=5.5\n",argv[1],argv[2],nt,span,slots);
    double tsc=audit_calibrate_tsc_ghz();
    pthread_t th[NCPU];
    if (pthread_barrier_init(&barrier,NULL,nt)) fail("barrier");
    for (int i=1;i<nt;i++) {
        workers[i].id=i;
        if (pthread_create(&th[i],NULL,worker,&workers[i])) fail("pthread_create");
    }
    worker(&workers[0]);
    uint64_t ev[NC]={0},units=0;
    double lo=1e20,hi=0;
    for (int i=0;i<nt;i++) {
        if (i && pthread_join(th[i],NULL)) fail("pthread_join");
        worker_t *w=&workers[i];
        if (!w->units || w->elapsed<5.5) return 5;
        double c=(double)w->count[0]/w->units;
        lo=fmin(lo,c); hi=fmax(hi,c);
        units+=w->units;
        for (int j=0;j<NC;j++) ev[j]+=w->count[j];
    }
    printf("EVENTS cycles=%lu ref=%lu ocr=%lu amx=%lu tsc=%.9f units=%lu\n",
           ev[CYC],ev[REF],ev[OCR],ev[BUSY],tsc,units);
    printf("MICRO mode=%s target=%s cores=%d mux=1 wall=%.6f outside=%.8f GHz=%.6f "
           "unit=%s cyc=%.8f core_min=%.4f core_max=%.4f ocr_bytes_unit=%.5f\n",
           argv[1],argv[2],nt,end-begin,outside,tsc*ev[CYC]/ev[REF],
           mode==LOAD_T1 || mode==LOAD_PLAIN ? "tile" : "step",
           (double)ev[CYC]/units,lo,hi,64.0*ev[OCR]/units);
    if (fabs(outside)>.5) {
        printf("VETO outside=%.8f max_out=0.5\n",outside);
        return 13;
    }
    return 0;
}
