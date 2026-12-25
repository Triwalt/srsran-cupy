#define _GNU_SOURCE

#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <getopt.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>

enum {
    HEADER_BYTES = 64, TAIL_BYTES = 64, PAGE_ALIGN = 4096, SAMPLE_ALIGN = 2048,
    MAX_POOL_BLOCKS = 64, MAX_POOL_BYTES = 64 * 1024 * 1024,
    MAX_TX_PRELOAD_BYTES = 64 * 1024 * 1024,
    MAX_TX_PREFILL_BLOCKS = 64, DEFAULT_POOL_FACTOR = 2, DEFAULT_MIN_POOL_BLOCKS = 16,
    MAX_PREALLOC_BYTES = 256 * 1024 * 1024, TMPFS_MAGIC = 0x01021994
};

enum bhsdr_interface_type { PCIE = 0, USB = 1, GIGABIT = 2 };

#define ISM_MIN_HZ 2400000000ULL
#define ISM_MAX_HZ 2483500000ULL

static const double max_hardware_rx_gain_db = 27.0;

/* The vendor status functions can return nonnegative values on success. */
#define BHSDR_API(X) \
    X(void *, module_open, (enum bhsdr_interface_type)) \
    X(int32_t, module_close, (void *)) \
    X(int32_t, get_rf_chip_num, (void *, uint8_t *)) \
    X(int32_t, get_rf_chan_num, (void *, uint8_t *)) \
    X(int32_t, set_tx_buffer_clear, (void *, uint32_t)) \
    X(int32_t, get_tx_timeout, (void *, uint8_t, uint32_t, uint32_t *)) \
    X(int32_t, set_tx_cyclic_enable, (void *, uint32_t)) \
    X(int32_t, set_rx_lo_freq, (void *, uint8_t, uint64_t)) \
    X(int32_t, set_tx_lo_freq, (void *, uint8_t, uint64_t)) \
    X(int32_t, set_rx_sampling_freq, (void *, uint8_t, uint64_t)) \
    X(int32_t, get_rx_sampling_freq, (void *, uint8_t, uint64_t *)) \
    X(int32_t, set_tx_sampling_freq, (void *, uint8_t, uint64_t)) \
    X(int32_t, set_rf_phase_sync, (void *, uint8_t)) \
    X(int32_t, set_rx_gain_control_mode, (void *, uint8_t, uint8_t, uint8_t)) \
    X(int32_t, set_rx_rf_gain, (void *, uint8_t, uint8_t, float)) \
    X(int32_t, get_rx_rf_gain, (void *, uint8_t, uint8_t, float *)) \
    X(int32_t, set_tx_attenuation, (void *, uint8_t, uint8_t, float)) \
    X(int32_t, get_tx_attenuation, (void *, uint8_t, uint8_t, float *)) \
    X(int32_t, set_tx_data_mode, (void *, uint32_t)) \
    X(int32_t, set_rx_channel_enable, (void *, uint32_t)) \
    X(int32_t, set_rx_buffer_clear, (void *, uint32_t)) \
    X(int32_t, recv_config, (void *, uint32_t, uint32_t, uint64_t)) \
    X(int32_t, recv_data_zerocopy, (void *, uint32_t, uint8_t *, uint32_t, uint64_t *)) \
    X(int32_t, send_data_zerocopy, (void *, uint32_t, uint8_t *, uint32_t, uint64_t)) \
    X(int32_t, set_rx_start, (void *, uint32_t))

struct bhsdr_api {
#define DECLARE(result, name, args) result (*name) args;
    BHSDR_API(DECLARE)
#undef DECLARE
};

/* The host and Orin build targets are little-endian. */
struct rx_header {
    uint16_t magic;
    uint8_t type;
    uint8_t chan;
    uint32_t samples;
    uint64_t frame_num;
    uint8_t reserved[40];
    uint64_t timestamp;
};
_Static_assert(sizeof(struct rx_header) == HEADER_BYTES, "RX frame header size");
_Static_assert(offsetof(struct rx_header, timestamp) == 56, "RX timestamp offset");

struct agc_config {
    double target_rms_dbfs, max_peak_dbfs, max_gain_db, probe_ms;
    uint32_t settle_blocks, max_iters;
};

struct signal_level {
    double rms_norm, rms_dbfs, peak_dbfs;
    uint64_t clipped_components;
};

struct agc_decision {
    double next_gain_db;
    bool stop, converged;
    const char *rail;
};

struct agc_result {
    double readback_gain_db;
    struct signal_level level;
    uint32_t iterations;
    bool converged;
    const char *rail;
};

struct agc_probe {
    uint64_t total_blocks;
    uint32_t settle_blocks;
    double sum_sq;
    int32_t peak_abs;
    uint64_t clipped_components;
};

struct config {
    const char *lib_path, *tx_path, *rx_path, *json_path, *proc_root;
    uint64_t num_blocks, send_delay, rate_hz, rf_hz, tx_bandwidth_hz;
    uint32_t tx_channel, rx_channel;
    bool tx_channel_set, rx_channel_set, confirm_ota_ism;
    uint32_t samples, warmup_blocks, rx_prime_blocks, tx_prefill_blocks, pool_blocks, peak;
    int rx_cpu, tx_cpu, save_cpu, rt_prio;
    double tone_hz, tx_atten_db, rx_gain_db;
    bool stub_mode, confirm_coax, allow_low_atten, raw_rx, rx_prime_set;
    bool time_buffer, mlock_pool, pretouch_rx, allow_early_stop;
    bool agc;
    struct agc_config agc_cfg;
    size_t iq_bytes, block_bytes;
};

struct slot {
    uint8_t *data;
    uint64_t rx_ts;
    bool save;
};

struct tx_source {
    double step, phase;
    uint32_t period, sample_idx_mod_period;
    off_t remaining;
    size_t preload_index;
};

#include <time.h>
struct observation {
    uint64_t wait, ready, submit, sent, received, save, write, written, released;
    uint64_t ts, frame, clipped;
    size_t before, acquired, queued, draining, after;
};
static uint64_t now_ns(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) abort();
    return (uint64_t)t.tv_sec * 1000000000ULL + t.tv_nsec;
}

struct loopback {
    struct observation *obs;
    uint64_t rate_rb;
    float gain_rb;
    bool gain_valid, timeout_valid;
    uint32_t timeout0,timeout1;
    struct config cfg;
    struct bhsdr_api api;
    void *device;
    uint8_t tx_chip, tx_local_chan, rx_chip, rx_local_chan;
    uint32_t tx_mask, rx_mask;
    bool tx_atten_configured;
    double tx_atten_readback_db;
    FILE *tx_file, *rx_file;
    off_t tx_size;
    struct tx_source tx_src;
    uint8_t *tx_preload, *tx_buf;
    size_t tx_preload_blocks, tx_preload_bytes;
    bool tx_preload_locked, tx_buf_locked;
    struct agc_probe *probe;
    struct agc_result agc_result;
    struct slot slots[MAX_POOL_BLOCKS];
    size_t pool_total_bytes;
    uint32_t mlock_locked_count;
    int mlock_errno;
    bool mlock_denied, rx_pretouched, rx_needs_truncate;
    pthread_mutex_t lock;
    pthread_cond_t not_empty, not_full, save_ready;
    size_t head, save_head, tail, count, save_count;
    unsigned workers_done;
    bool stop_flag, rt_denied, early_stopped;
    char error[256];
    uint64_t rx_blocks, tx_blocks, dropped_blocks, clipped_components;
    uint64_t rx_bytes_written;
    uint32_t tx_timeout_delta;
};

enum cli_option {
    LIB_PATH = 256, STUB_MODE, CONFIRM_COAX, ALLOW_LOW_ATTEN, SAMPLES, NUM_BLOCKS,
    CONFIRM_OTA_ISM, TX_CHANNEL, RX_CHANNEL, TX_BANDWIDTH,
    WARMUP_BLOCKS, RX_PRIME_BLOCKS, TX_PREFILL_BLOCKS, POOL_BLOCKS, SEND_DELAY, RX_CPU, TX_CPU,
    RT_PRIO, TX_ATTEN, RX_GAIN, PEAK, TONE, RATE, RF, TX_FILE, SAVE_RX, RAW_RX, OUT_JSON, PROC_ROOT,
    AUTO_BUFFER, BLOCK_MS, TX_PREFILL_MS, CAPTURE_MS, POOL_FACTOR, MLOCK_POOL, NO_MLOCK_POOL,
    PRETOUCH_RX, SAVE_CPU, AGC, AGC_TARGET_RMS, AGC_MAX_PEAK, AGC_MAX_GAIN, AGC_PROBE_MS,
    AGC_SETTLE_BLOCKS, AGC_MAX_ITERS, ALLOW_EARLY_STOP, OPTION_COUNT
};

static const struct option options[] = {
    {"lib-path", required_argument, NULL, LIB_PATH},
    {"stub-mode", no_argument, NULL, STUB_MODE},
    {"confirm-coax", no_argument, NULL, CONFIRM_COAX},
    {"confirm-ota-ism", no_argument, NULL, CONFIRM_OTA_ISM},
    {"tx-channel", required_argument, NULL, TX_CHANNEL},
    {"rx-channel", required_argument, NULL, RX_CHANNEL},
    {"tx-bandwidth-hz", required_argument, NULL, TX_BANDWIDTH},
    {"allow-low-atten", no_argument, NULL, ALLOW_LOW_ATTEN},
    {"samples-per-block", required_argument, NULL, SAMPLES},
    {"num-blocks", required_argument, NULL, NUM_BLOCKS},
    {"warmup-blocks", required_argument, NULL, WARMUP_BLOCKS},
    {"rx-prime-blocks", required_argument, NULL, RX_PRIME_BLOCKS},
    {"tx-prefill-blocks", required_argument, NULL, TX_PREFILL_BLOCKS},
    {"pool-blocks", required_argument, NULL, POOL_BLOCKS},
    {"send-delay", required_argument, NULL, SEND_DELAY},
    {"rx-cpu", required_argument, NULL, RX_CPU},
    {"tx-cpu", required_argument, NULL, TX_CPU},
    {"rt-prio", required_argument, NULL, RT_PRIO},
    {"tx-atten-db", required_argument, NULL, TX_ATTEN},
    {"rx-gain-db", required_argument, NULL, RX_GAIN},
    {"peak", required_argument, NULL, PEAK},
    {"tone-hz", required_argument, NULL, TONE},
    {"sample-rate-hz", required_argument, NULL, RATE},
    {"rf-hz", required_argument, NULL, RF},
    {"tx-file", required_argument, NULL, TX_FILE},
    {"save-rx-bin", required_argument, NULL, SAVE_RX},
    {"raw-rx", no_argument, NULL, RAW_RX},
    {"out-json", required_argument, NULL, OUT_JSON},
    {"proc-root", required_argument, NULL, PROC_ROOT},
    {"auto-buffer", no_argument, NULL, AUTO_BUFFER},
    {"block-ms", required_argument, NULL, BLOCK_MS},
    {"tx-prefill-ms", required_argument, NULL, TX_PREFILL_MS},
    {"capture-ms", required_argument, NULL, CAPTURE_MS},
    {"pool-factor", required_argument, NULL, POOL_FACTOR},
    {"mlock-pool", no_argument, NULL, MLOCK_POOL},
    {"no-mlock-pool", no_argument, NULL, NO_MLOCK_POOL},
    {"pretouch-rx", no_argument, NULL, PRETOUCH_RX},
    {"allow-early-stop", no_argument, NULL, ALLOW_EARLY_STOP},
    {"save-cpu", required_argument, NULL, SAVE_CPU},
    {"agc", no_argument, NULL, AGC},
    {"agc-target-rms-dbfs", required_argument, NULL, AGC_TARGET_RMS},
    {"agc-max-peak-dbfs", required_argument, NULL, AGC_MAX_PEAK},
    {"agc-max-gain-db", required_argument, NULL, AGC_MAX_GAIN},
    {"agc-probe-ms", required_argument, NULL, AGC_PROBE_MS},
    {"agc-settle-blocks", required_argument, NULL, AGC_SETTLE_BLOCKS},
    {"agc-max-iters", required_argument, NULL, AGC_MAX_ITERS},
    {"help", no_argument, NULL, 'h'},
    {NULL, 0, NULL, 0},
};

static bool parse_uint(const char *text, uint64_t min, uint64_t max, uint64_t *value)
{
    char *end;
    errno = 0;
    uintmax_t n = strtoumax(text, &end, 10);
    if (*text < '0' || *text > '9' || *end != '\0' || errno != 0 || n < min || n > max) {
        return false;
    }
    *value = n;
    return true;
}

static bool parse_cpu(const char *text, int *cpu)
{
    if (strcmp(text, "-1") == 0) {
        *cpu = -1;
        return true;
    }
    uint64_t n;
    if (!parse_uint(text, 0, INT_MAX, &n)) {
        return false;
    }
    *cpu = (int)n;
    return true;
}

static bool parse_double(const char *text, double min, double max, bool allow_underflow,
                         double *value)
{
    char *end;
    errno = 0;
    double n = strtod(text, &end);
    if (end == text || *end != '\0' || (errno != 0 && !(allow_underflow && errno == ERANGE)) ||
        !isfinite(n) || n < min || n > max) {
        return false;
    }
    *value = n;
    return true;
}

static int option_error(const char *message)
{
    fprintf(stderr, "%s\n", message);
    return 2;
}

static int usage(void)
{
    puts("Usage: rfai_loopback (--confirm-coax | --confirm-ota-ism | --stub-mode --lib-path PATH) [OPTIONS]\n"
         "  --tx-channel N    --rx-channel N    (default 0, coax 0-1, OTA 2-3)\n"
         "  --tx-bandwidth-hz HZ    Required for 2.45 GHz ISM OTA transmission\n"
         "  --lib-path PATH    Vendor library or test stub\n"
         "  --proc-root PATH   XDMA ownership scan on live hardware (default: /proc)\n"
         "  --samples-per-block N   --num-blocks N      --warmup-blocks N\n"
         "  --rx-prime-blocks N     --tx-prefill-blocks N     --pool-blocks N     --send-delay N\n"
         "  --sample-rate-hz HZ     --rf-hz HZ                --rx-gain-db DB     --tx-atten-db DB\n"
         "  --allow-low-atten       --rx-cpu N         --tx-cpu N   --rt-prio N\n"
         "  --tone-hz HZ            --peak N           --tx-file PATH (cyclic CI16)\n"
         "  --save-rx-bin PATH (framed by default)     --raw-rx    --out-json PATH\n"
         "  --auto-buffer (0.5 ms blocks, 8 ms prefill, factor 2, locks DMA slots)\n"
         "  --block-ms MS           --tx-prefill-ms MS    --capture-ms MS    --pool-factor N\n"
         "  --mlock-pool | --no-mlock-pool    --pretouch-rx (requires --save-rx-bin)    --save-cpu N\n"
         "  --allow-early-stop     Gracefully stop on SIGUSR1 (incompatible with --pretouch-rx)\n"
         "  --agc   --agc-target-rms-dbfs DB   --agc-max-peak-dbfs DB   --agc-max-gain-db DB\n"
         "  --agc-probe-ms MS       --agc-settle-blocks N    --agc-max-iters N");
    return fflush(stdout) == 0 && !ferror(stdout) ? 0 : 1;
}

static double samples_for_ms(double ms, uint64_t rate_hz)
{
    return ms * (double)rate_hz / 1000.0;
}

static uint64_t blocks_for_ms(double ms, uint64_t rate_hz, uint32_t samples)
{
    double target = fmax(1.0, ceil(samples_for_ms(ms, rate_hz) - 1e-9));
    /* The capture budget can exceed UINT64_MAX samples, while its block count fits.
       Divide in base 2^32 to preserve the exact integer quotient and remainder. */
    uint64_t high = (uint64_t)(target / 0x1p32);
    uint64_t low = (uint64_t)fmod(target, 0x1p32);
    uint64_t tail = ((high % samples) << 32) | low;
    return ((high / samples) << 32) + tail / samples + (tail % samples != 0);
}

/* Return -1 when a run is requested, or its exit status for help/invalid options. */
static int parse_options(int argc, char **argv, struct config *cfg)
{
    bool specified[OPTION_COUNT] = {false};
    double block_ms = 0.5, tx_prefill_ms = 8.0, capture_ms = 0.0;
    uint64_t pool_factor = DEFAULT_POOL_FACTOR;
    opterr = 0;
    for (;;) {
        int name_index = optind;
        int long_index = -1;
        int option = getopt_long(argc, argv, "+h", options, &long_index);
        if (option == -1) {
            break;
        }
        const char *arg = argv[name_index];
        if (option == '?' || (long_index >= 0 &&
            strcspn(arg + 2, "=") != strlen(options[long_index].name))) {
            fprintf(stderr, "Unknown or incomplete option: %s\n", arg);
            return 2;
        }

        uint64_t n;
        specified[option] = true;
        switch (option) {
        case 'h': return usage();
        case LIB_PATH: cfg->lib_path = optarg; continue;
        case STUB_MODE: cfg->stub_mode = true; continue;
        case CONFIRM_COAX: cfg->confirm_coax = true; continue;
        case CONFIRM_OTA_ISM: cfg->confirm_ota_ism = true; continue;
        case TX_CHANNEL:
        case RX_CHANNEL:
            if (parse_uint(optarg, 0, 31, &n)) {
                if (option == TX_CHANNEL) {
                    cfg->tx_channel = (uint32_t)n;
                } else {
                    cfg->rx_channel = (uint32_t)n;
                }
                continue;
            }
            break;
        case TX_BANDWIDTH:
            if (parse_uint(optarg, 1, UINT64_MAX, &cfg->tx_bandwidth_hz)) continue;
            break;
        case ALLOW_LOW_ATTEN: cfg->allow_low_atten = true; continue;
        case RAW_RX: cfg->raw_rx = true; continue;
        case ALLOW_EARLY_STOP: cfg->allow_early_stop = true; continue;
        case TX_FILE: cfg->tx_path = optarg; continue;
        case SAVE_RX: cfg->rx_path = optarg; continue;
        case OUT_JSON: cfg->json_path = optarg; continue;
        case PROC_ROOT: cfg->proc_root = optarg; continue;
        case RX_CPU: if (parse_cpu(optarg, &cfg->rx_cpu)) continue; break;
        case TX_CPU: if (parse_cpu(optarg, &cfg->tx_cpu)) continue; break;
        case SAVE_CPU: if (parse_cpu(optarg, &cfg->save_cpu)) continue; break;
        case AUTO_BUFFER:
        case MLOCK_POOL:
        case NO_MLOCK_POOL:
        case PRETOUCH_RX: continue;
        case AGC: cfg->agc = true; continue;
        case AGC_TARGET_RMS:
            if (parse_double(optarg, -60.0, -3.0, false, &cfg->agc_cfg.target_rms_dbfs)) continue;
            break;
        case AGC_MAX_PEAK:
            if (parse_double(optarg, -20.0, -0.1, false, &cfg->agc_cfg.max_peak_dbfs)) continue;
            break;
        case AGC_MAX_GAIN:
            if (parse_double(optarg, 0.0, max_hardware_rx_gain_db, false,
                             &cfg->agc_cfg.max_gain_db)) continue;
            break;
        case AGC_PROBE_MS:
            if (parse_double(optarg, 1.0, 50.0, false, &cfg->agc_cfg.probe_ms)) continue;
            break;
        case AGC_SETTLE_BLOCKS:
            if (parse_uint(optarg, 1, 64, &n)) {
                cfg->agc_cfg.settle_blocks = (uint32_t)n;
                continue;
            }
            break;
        case AGC_MAX_ITERS:
            if (parse_uint(optarg, 1, 20, &n)) {
                cfg->agc_cfg.max_iters = (uint32_t)n;
                continue;
            }
            break;
        case BLOCK_MS:
            if (parse_double(optarg, DBL_TRUE_MIN, 100.0, true, &block_ms)) continue;
            break;
        case TX_PREFILL_MS:
            if (parse_double(optarg, 0.0, 200.0, true, &tx_prefill_ms)) continue;
            break;
        case CAPTURE_MS:
            if (parse_double(optarg, DBL_TRUE_MIN, 600000.0, true, &capture_ms)) continue;
            break;
        case POOL_FACTOR:
            if (parse_uint(optarg, 2, MAX_POOL_BLOCKS, &pool_factor)) continue;
            break;
        case NUM_BLOCKS: if (parse_uint(optarg, 1, UINT64_MAX, &cfg->num_blocks)) continue; break;
        case SEND_DELAY: if (parse_uint(optarg, 0, UINT64_MAX, &cfg->send_delay)) continue; break;
        case RATE: if (parse_uint(optarg, 1, UINT64_MAX, &cfg->rate_hz)) continue; break;
        case RF: if (parse_uint(optarg, 1, UINT64_MAX, &cfg->rf_hz)) continue; break;
        case SAMPLES:
            if (parse_uint(optarg, 1, UINT32_MAX, &n) && n % SAMPLE_ALIGN == 0) {
                cfg->samples = (uint32_t)n;
                continue;
            }
            break;
        case WARMUP_BLOCKS:
            if (parse_uint(optarg, 0, 1024, &n)) {
                cfg->warmup_blocks = (uint32_t)n;
                continue;
            }
            break;
        case RX_PRIME_BLOCKS:
            if (parse_uint(optarg, 0, 64, &n)) {
                cfg->rx_prime_blocks = (uint32_t)n;
                cfg->rx_prime_set = true;
                continue;
            }
            break;
        case TX_PREFILL_BLOCKS:
            if (parse_uint(optarg, 0, MAX_TX_PREFILL_BLOCKS, &n)) {
                cfg->tx_prefill_blocks = (uint32_t)n;
                continue;
            }
            break;
        case POOL_BLOCKS:
            if (parse_uint(optarg, 2, MAX_POOL_BLOCKS, &n)) {
                cfg->pool_blocks = (uint32_t)n;
                continue;
            }
            break;
        case PEAK:
            if (parse_uint(optarg, 0, INT16_MAX, &n)) {
                cfg->peak = (uint32_t)n;
                continue;
            }
            break;
        case RT_PRIO:
            if (parse_uint(optarg, 0, INT_MAX, &n)) {
                cfg->rt_prio = (int)n;
                continue;
            }
            break;
        case TX_ATTEN: if (parse_double(optarg, 0, FLT_MAX, false, &cfg->tx_atten_db)) continue; break;
        case RX_GAIN: if (parse_double(optarg, -FLT_MAX, FLT_MAX, false, &cfg->rx_gain_db)) continue; break;
        case TONE: if (parse_double(optarg, -DBL_MAX, DBL_MAX, false, &cfg->tone_hz)) continue; break;
        }
        fprintf(stderr, "Invalid value for --%s: %s\n", options[long_index].name, optarg);
        return 2;
    }

    if (optind != argc) {
        return option_error("Unexpected positional argument");
    }
    cfg->tx_channel_set = specified[TX_CHANNEL];
    cfg->rx_channel_set = specified[RX_CHANNEL];
    if (cfg->confirm_coax + cfg->confirm_ota_ism + cfg->stub_mode != 1) {
        return option_error("Specify exactly one of --confirm-coax, --confirm-ota-ism, or --stub-mode");
    }
    if (cfg->confirm_coax && cfg->tx_atten_db != 25.0) {
        return option_error("coax adapter requires 25 dB TX attenuation");
    }
    if (cfg->confirm_coax && (cfg->tx_channel > 1 || cfg->rx_channel > 1)) {
        return option_error("--confirm-coax requires TX and RX channels 0 or 1");
    }
    if (cfg->confirm_ota_ism) {
        if (cfg->tx_channel < 2 || cfg->tx_channel > 3 ||
            cfg->rx_channel < 2 || cfg->rx_channel > 3) {
            return option_error("--confirm-ota-ism requires TX and RX channels 2 or 3");
        }
        if (cfg->tx_channel == cfg->rx_channel) {
            return option_error("--confirm-ota-ism requires distinct cross-antenna TX and RX ports (2/3 or 3/2)");
        }
        uint64_t bw = cfg->tx_bandwidth_hz;
        if (bw == 0 || bw > ISM_MAX_HZ - ISM_MIN_HZ) {
            return option_error("--confirm-ota-ism requires --tx-bandwidth-hz in [1, 83500000]");
        }
        if (cfg->rf_hz < ISM_MIN_HZ || cfg->rf_hz > ISM_MAX_HZ ||
            2 * (cfg->rf_hz - ISM_MIN_HZ) < bw || 2 * (ISM_MAX_HZ - cfg->rf_hz) < bw) {
            return option_error("--rf-hz and --tx-bandwidth-hz must fit within the ISM band");
        }
        if (cfg->tx_path == NULL && fabs(cfg->tone_hz) > (double)bw * 0.5) {
            return option_error("--tone-hz exceeds half of --tx-bandwidth-hz");
        }
        if (cfg->rx_gain_db < 0.0 || cfg->rx_gain_db > max_hardware_rx_gain_db) {
            return option_error("--rx-gain-db must be in [0, 27] for OTA");
        }
    }
    bool live_hw = cfg->confirm_coax || cfg->confirm_ota_ism;
    if (!cfg->rx_prime_set) {
        cfg->rx_prime_blocks = live_hw ? 1 : 0;
    }
    if (cfg->stub_mode && cfg->lib_path == NULL) {
        return option_error("--stub-mode requires an explicit --lib-path");
    }
    if (cfg->lib_path == NULL) {
        return option_error("explicit --lib-path is required");
    }
    if (!cfg->allow_low_atten && cfg->tx_atten_db < (cfg->confirm_ota_ism ? 10.0 : 25.0)) {
        if (cfg->confirm_ota_ism) {
            return option_error("--tx-atten-db below 10.0 requires --allow-low-atten");
        }
        return option_error("--tx-atten-db below 25.0 requires --allow-low-atten");
    }
    if (cfg->agc_cfg.max_peak_dbfs <= cfg->agc_cfg.target_rms_dbfs) {
        return option_error("--agc-max-peak-dbfs must be greater than --agc-target-rms-dbfs");
    }
    if (cfg->agc) {
        if (!specified[RX_GAIN]) {
            cfg->rx_gain_db = fmin(10.0, cfg->agc_cfg.max_gain_db);
        } else if (cfg->rx_gain_db < 0.0 || cfg->rx_gain_db > cfg->agc_cfg.max_gain_db) {
            return option_error("--rx-gain-db must be in [0, --agc-max-gain-db] with --agc");
        }
    }
    if (specified[BLOCK_MS] && specified[SAMPLES]) {
        return option_error("--block-ms and --samples-per-block are mutually exclusive");
    }
    if (specified[TX_PREFILL_MS] && specified[TX_PREFILL_BLOCKS]) {
        return option_error("--tx-prefill-ms and --tx-prefill-blocks are mutually exclusive");
    }
    if (specified[CAPTURE_MS] && specified[NUM_BLOCKS]) {
        return option_error("--capture-ms and --num-blocks are mutually exclusive");
    }
    if (specified[POOL_FACTOR] && specified[POOL_BLOCKS]) {
        return option_error("--pool-factor and --pool-blocks are mutually exclusive");
    }
    if (specified[MLOCK_POOL] && specified[NO_MLOCK_POOL]) {
        return option_error("--mlock-pool and --no-mlock-pool are mutually exclusive");
    }
    bool auto_buffer = specified[AUTO_BUFFER];
    if (specified[POOL_FACTOR] && !auto_buffer && !specified[TX_PREFILL_MS]) {
        return option_error("--pool-factor requires --auto-buffer or --tx-prefill-ms");
    }
    cfg->time_buffer = auto_buffer || specified[BLOCK_MS] || specified[TX_PREFILL_MS] ||
                       specified[CAPTURE_MS];
    cfg->mlock_pool = !specified[NO_MLOCK_POOL] && (auto_buffer || specified[MLOCK_POOL]);
    cfg->pretouch_rx = specified[PRETOUCH_RX];
    if (cfg->pretouch_rx && cfg->allow_early_stop) {
        return option_error("--allow-early-stop and --pretouch-rx are mutually exclusive");
    }
    if (cfg->pretouch_rx && cfg->rx_path == NULL) {
        return option_error("--pretouch-rx requires --save-rx-bin");
    }

    if (specified[BLOCK_MS] || (auto_buffer && !specified[SAMPLES])) {
        double requested = samples_for_ms(block_ms, cfg->rate_hz);
        double whole_samples = floor(requested);
        if (whole_samples > UINT32_MAX) {
            return option_error("--block-ms exceeds the XDMA frame size limit");
        }
        uint64_t raw_samples = (uint64_t)whole_samples;
        double fraction = requested - whole_samples;
        /* Python round() uses ties to even. */
        raw_samples += fraction > 0.5 || (fraction == 0.5 && raw_samples % 2 != 0);
        if (raw_samples == 0) {
            return option_error("--block-ms rounds to fewer than one sample");
        }
        uint64_t aligned = (raw_samples + SAMPLE_ALIGN - 1) / SAMPLE_ALIGN * SAMPLE_ALIGN;
        if (aligned > UINT32_MAX || HEADER_BYTES + aligned * 4 > INT32_MAX) {
            return option_error("--block-ms exceeds the XDMA frame size limit");
        }
        cfg->samples = (uint32_t)aligned;
    }
    bool time_prefill = specified[TX_PREFILL_MS] || (auto_buffer && !specified[TX_PREFILL_BLOCKS]);
    bool has_prefill = time_prefill ? tx_prefill_ms > 0.0 : cfg->tx_prefill_blocks > 0;
    if (!specified[SEND_DELAY] && (auto_buffer || (time_prefill && has_prefill))) {
        cfg->send_delay = 0;
    }
    if (has_prefill && cfg->send_delay > 0) {
        return option_error(time_prefill ? "--tx-prefill-ms requires --send-delay 0" :
                                           "--tx-prefill-blocks requires --send-delay 0");
    }
    if (time_prefill) {
        uint64_t blocks = has_prefill ?
                          blocks_for_ms(tx_prefill_ms, cfg->rate_hz, cfg->samples) : 0;
        if (blocks > MAX_TX_PREFILL_BLOCKS) {
            return option_error("--tx-prefill-ms requires more than 64 TX prefill blocks");
        }
        cfg->tx_prefill_blocks = (uint32_t)blocks;
    }
    if (!specified[POOL_BLOCKS] && (auto_buffer || specified[TX_PREFILL_MS])) {
        uint64_t blocks = pool_factor * cfg->tx_prefill_blocks;
        if (blocks > MAX_POOL_BLOCKS) {
            return option_error("DMA buffer pool exceeds 64 MiB or the 64-slot limit");
        }
        cfg->pool_blocks = blocks < DEFAULT_MIN_POOL_BLOCKS ?
                           DEFAULT_MIN_POOL_BLOCKS : (uint32_t)blocks;
    }
    if (cfg->tx_prefill_blocks > 0 && cfg->pool_blocks < cfg->tx_prefill_blocks) {
        return option_error("--pool-blocks must be at least the TX prefill block count");
    }
    if (specified[CAPTURE_MS]) {
        cfg->num_blocks = blocks_for_ms(capture_ms, cfg->rate_hz, cfg->samples);
    }
    uint64_t dma_bytes = HEADER_BYTES + (uint64_t)cfg->samples * 4 + TAIL_BYTES;
    uint64_t block_bytes = (dma_bytes + PAGE_ALIGN - 1) / PAGE_ALIGN * PAGE_ALIGN;
    if (block_bytes * cfg->pool_blocks > MAX_POOL_BYTES) {
        return option_error("DMA buffer pool exceeds 64 MiB");
    }
    cfg->iq_bytes = (size_t)cfg->samples * 4;
    cfg->block_bytes = (size_t)block_bytes;
    if (cfg->num_blocks > UINT64_MAX - cfg->warmup_blocks ||
        cfg->send_delay > UINT64_MAX - cfg->samples) {
        return option_error("--num-blocks plus warmup or --send-delay plus samples overflows");
    }
    if (cfg->raw_rx && cfg->rx_path == NULL) {
        return option_error("--raw-rx requires --save-rx-bin");
    }

    long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
    if (nprocs < 1) {
        fputs("sysconf(_SC_NPROCESSORS_ONLN) failed\n", stderr);
        return 1;
    }
    if (cfg->rx_cpu >= nprocs || cfg->tx_cpu >= nprocs ||
        cfg->rx_cpu >= CPU_SETSIZE || cfg->tx_cpu >= CPU_SETSIZE) {
        return option_error("--rx-cpu or --tx-cpu is outside the online CPU range");
    }
    if (cfg->save_cpu >= nprocs || cfg->save_cpu >= CPU_SETSIZE) {
        return option_error("--save-cpu is outside the online CPU range");
    }
    if (cfg->rt_prio > 0) {
        int max = sched_get_priority_max(SCHED_FIFO);
        if (max < 0) {
            perror("sched_get_priority_max");
            return 1;
        }
        if (cfg->rt_prio > max) {
            return option_error("--rt-prio is outside the SCHED_FIFO priority range");
        }
    }
    return -1;
}

/* Failure of an initialized synchronization primitive makes its state unusable. */
static void sync_check(int status, const char *operation)
{
    if (status != 0) {
        fprintf(stderr, "%s failed (%d)\n", operation, status);
        _Exit(1);
    }
}

static void stop_locked(struct loopback *run, const char *error)
{
    if (error != NULL && run->error[0] == '\0') {
        snprintf(run->error, sizeof(run->error), "%s", error);
    }
    run->stop_flag = true;
    sync_check(pthread_cond_broadcast(&run->not_empty), "pthread_cond_broadcast(not_empty)");
    sync_check(pthread_cond_broadcast(&run->not_full), "pthread_cond_broadcast(not_full)");
    sync_check(pthread_cond_broadcast(&run->save_ready), "pthread_cond_broadcast(save_ready)");
}

static void fail_message(struct loopback *run, const char *error)
{
    fprintf(stderr, "%s\n", error);
    sync_check(pthread_mutex_lock(&run->lock), "pthread_mutex_lock");
    stop_locked(run, error);
    sync_check(pthread_mutex_unlock(&run->lock), "pthread_mutex_unlock");
}

static void fail(struct loopback *run, const char *operation, intmax_t status)
{
    char error[256];
    snprintf(error, sizeof(error), "%s (%" PRIdMAX ")", operation, status);
    fail_message(run, error);
}

static bool proc_entry_unavailable(int code)
{
    return code == ENOENT || code == ESRCH || code == EACCES;
}

static struct dirent *next_proc_entry(struct loopback *run, DIR *dir, bool per_pid)
{
    errno = 0;
    struct dirent *entry = readdir(dir);
    if (entry == NULL && errno != 0 && !(per_pid && proc_entry_unavailable(errno))) {
        fail(run, per_pid ? "readdir process fd directory" : "readdir proc root", errno);
    }
    return entry;
}

static void report_xdma_holder(struct loopback *run, const char *path, const char *pid)
{
    char name[96];
    ssize_t count = -1;
    int code = 0, close_code = 0;
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
        code = errno;
    } else {
        count = read(fd, name, sizeof(name) - 1);
        if (count < 0) {
            code = errno;
        }
        if (close(fd) != 0) {
            close_code = errno;
        }
    }
    if (count >= 0) {
        if (count > 0 && name[count - 1] == '\n') {
            --count;
        }
        name[count] = '\0';
    }
    char error[sizeof(run->error)];
    snprintf(error, sizeof(error), "XDMA is busy: PID %.64s (%s)", pid,
             count > 0 ? name : "<unknown>");
    fail_message(run, error);
    if (code != 0 && !proc_entry_unavailable(code)) {
        fail(run, "read process comm", code);
    }
    if (close_code != 0) {
        fail(run, "close process comm", close_code);
    }
}

static void scan_xdma_fds(struct loopback *run, const char *pid)
{
    char path[PATH_MAX];
    int prefix_len = snprintf(path, sizeof(path), "%s/%s/", run->cfg.proc_root, pid);
    if (prefix_len < 0 || (size_t)prefix_len + sizeof("comm") > sizeof(path)) {
        fail(run, "proc PID path", ENAMETOOLONG);
        return;
    }
    char *suffix = path + prefix_len;
    size_t suffix_size = sizeof(path) - (size_t)prefix_len;
    memcpy(suffix, "fd", sizeof("fd"));
    DIR *fds = opendir(path);
    if (fds == NULL) {
        if (!proc_entry_unavailable(errno)) {
            fail(run, "opendir process fd directory", errno);
        }
        return;
    }

    static const char device_prefix[] = "/dev/xdma";
    struct dirent *entry;
    while ((entry = next_proc_entry(run, fds, true)) != NULL) {
        if (entry->d_name[strspn(entry->d_name, "0123456789")] != '\0') {
            continue;
        }
        int length = snprintf(suffix, suffix_size, "fd/%s", entry->d_name);
        if (length < 0 || (size_t)length >= suffix_size) {
            fail(run, "proc fd path", ENAMETOOLONG);
            break;
        }
        char target[sizeof(device_prefix) - 1];
        ssize_t count = readlink(path, target, sizeof(target));
        if (count < 0) {
            if (proc_entry_unavailable(errno)) {
                continue;
            }
            fail(run, "readlink process fd", errno);
            break;
        }
        if (count == sizeof(target) && memcmp(target, device_prefix, sizeof(target)) == 0) {
            memcpy(suffix, "comm", sizeof("comm"));
            report_xdma_holder(run, path, pid);
            break;
        }
    }
    if (closedir(fds) != 0) {
        fail(run, "closedir process fd directory", errno);
    }
}

static bool check_xdma_free(struct loopback *run)
{
    DIR *proc = opendir(run->cfg.proc_root);
    if (proc == NULL) {
        fail(run, "opendir proc root", errno);
        return false;
    }
    struct dirent *entry;
    while (run->error[0] == '\0' && (entry = next_proc_entry(run, proc, false)) != NULL) {
        if (entry->d_name[strspn(entry->d_name, "0123456789")] == '\0') {
            scan_xdma_fds(run, entry->d_name);
        }
    }
    if (closedir(proc) != 0) {
        fail(run, "closedir proc root", errno);
    }
    return run->error[0] == '\0';
}

static bool api_status(struct loopback *run, const char *name, int32_t status)
{
    if (status < 0) {
        fail(run, name, status);
        return false;
    }
    return true;
}

#define CALL(run, name, ...) api_status(run, "bhsdr_" #name, (run)->api.name((run)->device, __VA_ARGS__))

static int bind_api(struct loopback *run, void *library)
{
    if (!run->cfg.stub_mode && dlsym(library, "rfai_stub_loopback_abi") != NULL) {
        return option_error("reject stub library for hardware acquisition");
    }
    if (run->cfg.stub_mode) {
        const uint32_t *stub_abi = dlsym(library, "rfai_stub_loopback_abi");
        void *open_symbol = dlsym(library, "bhsdr_module_open");
        Dl_info stub_owner, api_owner;
        if (stub_abi == NULL || open_symbol == NULL ||
            dladdr(stub_abi, &stub_owner) == 0 || dladdr(open_symbol, &api_owner) == 0 ||
            stub_owner.dli_fbase != api_owner.dli_fbase || *stub_abi != 1) {
            return option_error("--stub-mode requires the P3 loopback stub library");
        }
    }
#define BIND(result, name, args) \
    if ((run->api.name = (result (*) args)dlsym(library, "bhsdr_" #name)) == NULL) { \
        fail(run, "missing symbol bhsdr_" #name, 0); \
        return 1; \
    }
    BHSDR_API(BIND)
#undef BIND
    return 0;
}

static bool configure_rx_stream(struct loopback *run)
{
    uint32_t samples = run->cfg.samples;
    if (!CALL(run, set_rx_buffer_clear, run->rx_mask)) {
        return false;
    }
    int32_t count = run->api.recv_config(run->device, samples, run->rx_mask, 0);
    if (count < 0 || (count != 0 && count != (int32_t)samples)) {
        fail(run, "bhsdr_recv_config returned unexpected sample count", count);
        return false;
    }
    return true;
}

static bool configure(struct loopback *run, uint32_t *baseline)
{
    const struct config *cfg = &run->cfg;
    uint8_t chip_num, chan_num;
    if (!CALL(run, get_rf_chip_num, &chip_num) || !CALL(run, get_rf_chan_num, &chan_num)) {
        return false;
    }
    uint32_t total = (uint32_t)chip_num * chan_num;
    if (total == 0 || total > 32 || cfg->tx_channel >= total || cfg->rx_channel >= total) {
        fail_message(run, "Invalid RF topology or channel selection");
        return false;
    }
    run->tx_chip = cfg->tx_channel / chan_num;
    run->tx_local_chan = cfg->tx_channel % chan_num;
    run->tx_mask = UINT32_C(1) << cfg->tx_channel;
    run->rx_chip = cfg->rx_channel / chan_num;
    run->rx_local_chan = cfg->rx_channel % chan_num;
    run->rx_mask = UINT32_C(1) << cfg->rx_channel;
    if (!CALL(run, set_tx_buffer_clear, 1) ||
        !CALL(run, get_tx_timeout, run->tx_chip, run->tx_local_chan, baseline) ||
        !CALL(run, set_tx_cyclic_enable, 0) ||
        !CALL(run, set_rx_lo_freq, run->rx_chip, cfg->rf_hz) ||
        !CALL(run, set_tx_lo_freq, run->tx_chip, cfg->rf_hz)) {
        return false;
    }
    for (uint8_t chip = 0; chip < chip_num; ++chip) {
        if (!CALL(run, set_rx_sampling_freq, chip, cfg->rate_hz) ||
            !CALL(run, set_tx_sampling_freq, chip, cfg->rate_hz)) {
            return false;
        }
    }
    uint64_t actual_rate_hz;
    if (!CALL(run, set_rf_phase_sync, 1) ||
        !CALL(run, get_rx_sampling_freq, run->rx_chip, &actual_rate_hz)) {
        return false;
    }
    run->rate_rb = actual_rate_hz;
    if (actual_rate_hz != cfg->rate_hz) {
        fail_message(run, "RX sample rate readback mismatch");
        return false;
    }
    if (!CALL(run, set_rx_gain_control_mode, run->rx_chip, run->rx_local_chan, 0) ||
        !CALL(run, set_rx_rf_gain, run->rx_chip, run->rx_local_chan, (float)cfg->rx_gain_db) ||
        !CALL(run, set_tx_attenuation, run->tx_chip, run->tx_local_chan, (float)cfg->tx_atten_db)) {
        return false;
    }
    if (!cfg->agc) {
        if (!CALL(run, get_rx_rf_gain, run->rx_chip, run->rx_local_chan, &run->gain_rb)) return false;
        run->gain_valid = isfinite(run->gain_rb);
    }
    run->tx_atten_configured = true;
    float atten_rb;
    if (!CALL(run, get_tx_attenuation, run->tx_chip, run->tx_local_chan, &atten_rb)) {
        return false;
    }
    run->tx_atten_readback_db = atten_rb;
    if (!isfinite(atten_rb) || atten_rb < 0.0f || fabs((double)atten_rb - cfg->tx_atten_db) > 1.0) {
        fail_message(run, "TX attenuation readback mismatch");
        return false;
    }
    if (!CALL(run, set_tx_data_mode, 0) || !CALL(run, set_rx_channel_enable, run->rx_mask)) {
        return false;
    }
    return configure_rx_stream(run);
}

static bool configure_worker(struct loopback *run, int cpu)
{
    if (cpu >= 0) {
        cpu_set_t cpus;
        CPU_ZERO(&cpus);
        CPU_SET(cpu, &cpus);
        int status = pthread_setaffinity_np(pthread_self(), sizeof(cpus), &cpus);
        if (status != 0) {
            fail(run, "pthread_setaffinity_np", status);
            return false;
        }
    }
    if (run->cfg.rt_prio > 0) {
        struct sched_param param = {.sched_priority = run->cfg.rt_prio};
        int status = pthread_setschedparam(pthread_self(), SCHED_FIFO, &param);
        if (status == EPERM) {
            sync_check(pthread_mutex_lock(&run->lock), "pthread_mutex_lock");
            run->rt_denied = true;
            sync_check(pthread_mutex_unlock(&run->lock), "pthread_mutex_unlock");
        } else if (status != 0) {
            fail(run, "pthread_setschedparam", status);
            return false;
        }
    }
    return true;
}

enum slot_stage { STAGE_RX, STAGE_SAVE, STAGE_TX };

static bool stage_blocked(const struct loopback *run, enum slot_stage stage)
{
    switch (stage) {
    case STAGE_RX: return run->count == run->cfg.pool_blocks;
    case STAGE_SAVE: return run->save_count == 0;
    case STAGE_TX: return run->count == run->save_count;
    }
    return false;
}

static struct slot *wait_for_slot(struct loopback *run, enum slot_stage stage, struct observation *o)
{
    pthread_cond_t *ready = stage == STAGE_RX ? &run->not_full :
                            (stage == STAGE_SAVE ? &run->save_ready : &run->not_empty);
    sync_check(pthread_mutex_lock(&run->lock), "pthread_mutex_lock");
    if (o && stage == STAGE_RX) o->before=run->count;
    while (!run->stop_flag && stage_blocked(run, stage)) {
        int status = pthread_cond_wait(ready, &run->lock);
        if (status != 0) {
            char error[64];
            snprintf(error, sizeof(error), "pthread_cond_wait failed (%d)", status);
            stop_locked(run, error);
        }
    }
    size_t index = stage == STAGE_RX ? run->tail :
                   (stage == STAGE_SAVE ? run->save_head : run->head);
    if (o && stage==STAGE_RX) o->acquired=run->count;
    if (o && stage==STAGE_SAVE) o->draining=run->count;
    struct slot *slot = run->stop_flag ? NULL : &run->slots[index];
    sync_check(pthread_mutex_unlock(&run->lock), "pthread_mutex_unlock");
    return slot;
}

/* The last stage using the RX slot releases it at head. */
static void complete_slot(struct loopback *run, enum slot_stage stage, struct observation *o)
{
    sync_check(pthread_mutex_lock(&run->lock), "pthread_mutex_lock");
    if (stage == STAGE_RX) {
        run->tail = (run->tail + 1) % run->cfg.pool_blocks;
        ++run->count;
        if (o) o->queued=run->count;
    } else if (stage == STAGE_SAVE) {
        run->save_head = (run->save_head + 1) % run->cfg.pool_blocks;
        --run->save_count;
    }
    if (stage == STAGE_RX && run->probe == NULL && run->rx_file != NULL) {
        ++run->save_count;
        sync_check(pthread_cond_signal(&run->save_ready), "pthread_cond_signal(save_ready)");
    } else if (stage != STAGE_TX && run->cfg.send_delay > 0) {
        sync_check(pthread_cond_signal(&run->not_empty), "pthread_cond_signal(not_empty)");
    } else {
        run->head = (run->head + 1) % run->cfg.pool_blocks;
        --run->count;
        if (o) { o->after=run->count; o->released=now_ns(); }
        sync_check(pthread_cond_signal(&run->not_full), "pthread_cond_signal(not_full)");
    }
    sync_check(pthread_mutex_unlock(&run->lock), "pthread_mutex_unlock");
}

static uint64_t count_clipped(const uint8_t *data, size_t bytes)
{
    uint64_t count = 0;
    for (size_t i = 0; i < bytes; i += sizeof(int16_t)) {
        int16_t value;
        memcpy(&value, data + i, sizeof(value));
        count += value == INT16_MIN || value == INT16_MAX;
    }
    return count;
}

static bool validate_rx_frame(struct loopback *run, const uint8_t *data, uint64_t timestamp)
{
    struct rx_header header;
    memcpy(&header, data, sizeof(header));
    if (header.magic != 0x5a5a) {
        fail(run, "Invalid RX frame header magic", header.magic);
        return false;
    }
    if (header.type != 1) {
        fail(run, "Invalid RX frame header type", header.type);
        return false;
    }
    if (header.chan != run->cfg.rx_channel) {
        fail(run, "Invalid RX frame header chan", header.chan);
        return false;
    }
    if (header.samples != run->cfg.samples) {
        fail(run, "Invalid RX frame header samples", header.samples);
        return false;
    }
    if (header.timestamp != timestamp) {
        char error[128];
        snprintf(error, sizeof(error), "Invalid RX frame header timestamp (%" PRIu64 ")",
                 header.timestamp);
        fail_message(run, error);
        return false;
    }
    return true;
}

static bool receive_validated_frame(struct loopback *run, uint8_t *data, size_t frame_bytes,
                                    uint64_t *timestamp)
{
    int32_t count = run->api.recv_data_zerocopy(run->device, run->rx_mask, data,
                                               run->cfg.samples, timestamp);
    if (count != (int32_t)frame_bytes) {
        fail(run, "bhsdr_recv_data_zerocopy returned unexpected byte count", count);
        return false;
    }
    return validate_rx_frame(run, data, *timestamp);
}

static void measure_probe_block(struct agc_probe *probe, const uint8_t *iq, size_t bytes)
{
    for (size_t i = 0; i < bytes; i += sizeof(int16_t)) {
        int16_t sample;
        memcpy(&sample, iq + i, sizeof(sample));
        int32_t component = sample;
        int32_t magnitude = component < 0 ? -component : component;
        if (magnitude > probe->peak_abs) {
            probe->peak_abs = magnitude;
        }
        probe->sum_sq += (double)component * component;
        probe->clipped_components += sample == INT16_MIN || sample == INT16_MAX;
    }
}

static bool is_stopped(struct loopback *run)
{
    sync_check(pthread_mutex_lock(&run->lock), "pthread_mutex_lock");
    bool stopped = run->stop_flag;
    sync_check(pthread_mutex_unlock(&run->lock), "pthread_mutex_unlock");
    return stopped;
}

static bool send_immediate_tx_block(struct loopback *run, uint64_t block_index);

static void receive_blocks(struct loopback *run)
{
    const struct config *cfg = &run->cfg;
    struct agc_probe *probe = run->probe;
    uint64_t total_blocks = probe ? probe->total_blocks : cfg->num_blocks + cfg->warmup_blocks;
    size_t frame_bytes = HEADER_BYTES + cfg->iq_bytes;
    uint64_t previous_ts = 0;
    for (uint64_t i = 0; i < total_blocks; ++i) {
        struct observation *o = run->obs ? &run->obs[cfg->rx_prime_blocks+cfg->tx_prefill_blocks+i] : NULL;
        if (o) o->wait=now_ns();
        struct slot *slot = wait_for_slot(run, STAGE_RX, o);
        if (slot == NULL) {
            return;
        }
        if (o) o->ready=now_ns();
        if (cfg->send_delay == 0 && (!send_immediate_tx_block(run, i) || is_stopped(run))) {
            return;
        }
        uint64_t timestamp;
        if (!receive_validated_frame(run, slot->data, frame_bytes, &timestamp)) {
            return;
        }
        if (o) {
            o->received=now_ns();
            o->ts=timestamp;
            memcpy(&o->frame,slot->data+8,8);
        }
        slot->rx_ts = timestamp;
        if (probe != NULL) {
            if (i >= probe->settle_blocks) {
                measure_probe_block(probe, slot->data + HEADER_BYTES, cfg->iq_bytes);
            }
            complete_slot(run, STAGE_RX, o);
            continue;
        }
        if (i != 0 && timestamp - previous_ts != cfg->samples) {
            uint64_t delta = timestamp - previous_ts;
            uint64_t missed = timestamp > previous_ts && delta > cfg->samples ?
                              delta / cfg->samples - 1 : 0;
            run->dropped_blocks += missed > 0 ? missed : 1;
        }
        previous_ts = timestamp;
        slot->save = i >= cfg->warmup_blocks;
        if (run->rx_file == NULL && slot->save) {
            run->clipped_components += count_clipped(slot->data + HEADER_BYTES, cfg->iq_bytes);
            ++run->rx_blocks;
        }
        complete_slot(run, STAGE_RX, o);
    }
}

static void save_blocks(struct loopback *run)
{
    const struct config *cfg = &run->cfg;
    size_t offset = cfg->raw_rx ? HEADER_BYTES : 0;
    size_t write_bytes = HEADER_BYTES + cfg->iq_bytes - offset;
    for (uint64_t i = 0; i < cfg->num_blocks + cfg->warmup_blocks; ++i) {
        struct observation *o = run->obs ? &run->obs[cfg->rx_prime_blocks+cfg->tx_prefill_blocks+i] : NULL;
        struct slot *slot = wait_for_slot(run, STAGE_SAVE, o);
        if (slot == NULL) {
            return;
        }
        if (o) o->save=now_ns();
        uint64_t clipped=(slot->save || o) ? count_clipped(slot->data + HEADER_BYTES, cfg->iq_bytes) : 0;
        if (o) o->clipped=clipped;
        if (slot->save) {
            run->clipped_components += clipped;
            if (o) o->write=now_ns();
            /* RX output is unbuffered. Count only frames fully visible to a tail reader. */
            if (fwrite(slot->data + offset, 1, write_bytes, run->rx_file) != write_bytes) {
                fail(run, "write RX capture", errno);
                return;
            }
            if (o) o->written=now_ns();
            run->rx_bytes_written += write_bytes;
            ++run->rx_blocks;
        }
        complete_slot(run, STAGE_SAVE, o);
    }
}

static uint32_t short_tone_period(const struct config *cfg)
{
    double hz = fabs(cfg->tone_hz);
    if (hz >= 0x1p53 || hz != floor(hz) || cfg->rate_hz > (UINT64_C(1) << 53)) {
        return 0;
    }
    uint64_t a = cfg->rate_hz;
    uint64_t b = (uint64_t)hz;
    while (b != 0) {
        uint64_t rest = a % b;
        a = b;
        b = rest;
    }
    uint64_t period = cfg->rate_hz / a;
    return period <= cfg->samples ? (uint32_t)period : 0;
}

static void fill_tone(uint8_t *iq, uint32_t samples, uint32_t peak,
                      uint32_t period, double phase, double step)
{
    const size_t sample_bytes = sizeof(int16_t[2]);
    uint32_t generated = period == 0 ? samples : period;
    for (uint32_t i = 0; i < generated; ++i) {
        double angle = phase + i * step;
        int16_t sample[2] = {
            (int16_t)lround(peak * cos(angle)),
            (int16_t)lround(peak * sin(angle)),
        };
        memcpy(iq + i * sample_bytes, sample, sizeof(sample));
    }
    /* An integer period can be repeated directly from the DMA payload. */
    while (generated < samples) {
        uint32_t remaining = samples - generated;
        uint32_t copy = remaining < generated ? remaining : generated;
        memcpy(iq + generated * sample_bytes, iq, copy * sample_bytes);
        generated += copy;
    }
}

static void init_tx_source(struct loopback *run)
{
    const struct config *cfg = &run->cfg;
    const double two_pi = 6.2831853071795864769;
    double rate = (double)cfg->rate_hz;
    run->tx_src = (struct tx_source){
        .step = two_pi * (remainder(cfg->tone_hz, rate) / rate),
        .period = short_tone_period(cfg),
        .remaining = run->tx_size,
    };
}

static bool fill_tx_payload(struct loopback *run, uint8_t *iq)
{
    const struct config *cfg = &run->cfg;
    struct tx_source *src = &run->tx_src;
    if (run->tx_file != NULL) {
        if (src->remaining == 0) {
            if (fseeko(run->tx_file, 0, SEEK_SET) != 0) {
                fail(run, "rewind TX file", errno);
                return false;
            }
            src->remaining = run->tx_size;
        }
        if (fread(iq, 1, cfg->iq_bytes, run->tx_file) != cfg->iq_bytes) {
            fail(run, "short read from TX file", ferror(run->tx_file) ? errno : 0);
            return false;
        }
        src->remaining -= (off_t)cfg->iq_bytes;
        return true;
    }

    const double two_pi = 6.2831853071795864769;
    /* Phase at the global block-start sample index, reduced to preserve precision. */
    fill_tone(iq, cfg->samples, cfg->peak, src->period, src->phase, src->step);
    if (src->period == 0) {
        src->phase = remainder(src->phase + cfg->samples * src->step, two_pi);
    } else {
        src->sample_idx_mod_period =
            (uint32_t)(((uint64_t)src->sample_idx_mod_period + cfg->samples) % src->period);
        src->phase = remainder(src->sample_idx_mod_period * src->step, two_pi);
    }
    return true;
}

static bool send_tx_frame(struct loopback *run, uint8_t *data, size_t frame_bytes, uint64_t tx_ts)
{
    /* RX left a header in shared slots. Clear fields the vendor TX may leave alone. */
    memset(data, 0, HEADER_BYTES);
    int32_t count = run->api.send_data_zerocopy(run->device, run->tx_mask, data,
                                               run->cfg.samples, tx_ts);
    if (count != (int32_t)frame_bytes) {
        fail(run, "bhsdr_send_data_zerocopy returned unexpected byte count", count);
        return false;
    }
    return true;
}

static uint8_t *prepare_immediate_tx_frame(struct loopback *run)
{
    if (run->tx_preload != NULL) {
        uint8_t *frame = run->tx_preload + run->tx_src.preload_index * run->cfg.block_bytes;
        run->tx_src.preload_index = (run->tx_src.preload_index + 1) % run->tx_preload_blocks;
        return frame;
    }
    return fill_tx_payload(run, run->tx_buf + HEADER_BYTES) ? run->tx_buf : NULL;
}

static bool send_immediate_tx_block(struct loopback *run, uint64_t block_index)
{
    size_t frame_bytes = HEADER_BYTES + run->cfg.iq_bytes + TAIL_BYTES;
    if (is_stopped(run)) {
        return false;
    }
    uint8_t *frame = prepare_immediate_tx_frame(run);
    struct observation *o=run->obs ? &run->obs[run->cfg.rx_prime_blocks+run->cfg.tx_prefill_blocks+block_index] : NULL;
    if (o) o->submit=now_ns();
    if (frame == NULL || !send_tx_frame(run, frame, frame_bytes, 0)) return false;
    if (o) o->sent=now_ns();
    if (run->probe == NULL && block_index >= run->cfg.warmup_blocks) {
        ++run->tx_blocks;
    }
    return true;
}

static void send_blocks(struct loopback *run)
{
    const struct config *cfg = &run->cfg;
    uint64_t offset = cfg->samples + cfg->send_delay;
    size_t frame_bytes = HEADER_BYTES + cfg->iq_bytes + TAIL_BYTES;
    uint64_t total_blocks = run->probe ? run->probe->total_blocks :
                            cfg->num_blocks + cfg->warmup_blocks;

    for (uint64_t i = 0; i < total_blocks; ++i) {
        struct slot *slot = wait_for_slot(run, STAGE_TX, NULL);
        if (slot == NULL) {
            return;
        }
        if (!fill_tx_payload(run, slot->data + HEADER_BYTES)) {
            return;
        }
        uint64_t tx_ts = 0;
        if (cfg->send_delay > 0) {
            if (slot->rx_ts > UINT64_MAX - offset) {
                fail(run, "TX timestamp overflow", 0);
                return;
            }
            tx_ts = slot->rx_ts + offset;
        }
        if (is_stopped(run) || !send_tx_frame(run, slot->data, frame_bytes, tx_ts)) {
            return;
        }
        if (run->probe == NULL && i >= cfg->warmup_blocks) {
            ++run->tx_blocks;
        }
        complete_slot(run, STAGE_TX, NULL);
    }
}

static void worker_done(struct loopback *run)
{
    sync_check(pthread_mutex_lock(&run->lock), "pthread_mutex_lock");
    ++run->workers_done;
    sync_check(pthread_mutex_unlock(&run->lock), "pthread_mutex_unlock");
}

static void *rx_worker(void *arg)
{
    struct loopback *run = arg;
    int cpu = run->cfg.rx_cpu;
    if (run->cfg.send_delay == 0 && cpu < 0) {
        cpu = run->cfg.tx_cpu;
    }
    if (configure_worker(run, cpu)) {
        receive_blocks(run);
    }
    worker_done(run);
    return NULL;
}

static void *save_worker(void *arg)
{
    struct loopback *run = arg;
    if (configure_worker(run, run->cfg.save_cpu)) {
        save_blocks(run);
    }
    worker_done(run);
    return NULL;
}

static void *tx_worker(void *arg)
{
    struct loopback *run = arg;
    if (configure_worker(run, run->cfg.tx_cpu)) {
        send_blocks(run);
    }
    worker_done(run);
    return NULL;
}

/* The workers inherit the blocked signal set. Only the main thread consumes it. */
static bool check_signal(struct loopback *run, const sigset_t *signals, long wait_ns)
{
    struct timespec timeout = {.tv_nsec = wait_ns};
    int signo;
    do {
        signo = sigtimedwait(signals, NULL, &timeout);
    } while (signo < 0 && errno == EINTR && wait_ns == 0);
    if (signo == SIGUSR1) {
        if (run->cfg.allow_early_stop) {
            sync_check(pthread_mutex_lock(&run->lock), "pthread_mutex_lock");
            run->early_stopped = true;
            stop_locked(run, NULL);
            sync_check(pthread_mutex_unlock(&run->lock), "pthread_mutex_unlock");
        } else {
            fail(run, "Interrupted by SIGUSR1", signo);
        }
        return false;
    }
    if (signo == SIGINT || signo == SIGTERM) {
        fail(run, signo == SIGINT ? "Interrupted by SIGINT" : "Interrupted by SIGTERM", signo);
        return false;
    }
    if (errno != EAGAIN && errno != EINTR) {
        fail(run, "sigtimedwait", errno);
        return false;
    }
    return true;
}

static bool pretouch_capture(struct loopback *run, const sigset_t *signals, off_t bytes,
                             bool preallocated)
{
    int fd = fileno(run->rx_file);
    struct statfs fs;
    if (fstatfs(fd, &fs) != 0) {
        fail(run, "fstatfs RX capture", errno);
        return false;
    }
    if (fs.f_type == TMPFS_MAGIC) {
        run->rx_pretouched = preallocated;
        return true;
    }

    /* Mark the file for truncation before the first write, including partial writes. */
    run->rx_needs_truncate = true;
    off_t remaining = bytes;
    while (remaining > 0) {
        if (!check_signal(run, signals, 0)) {
            return false;
        }
        size_t chunk = (size_t)remaining < run->cfg.block_bytes ?
                       (size_t)remaining : run->cfg.block_bytes;
        ssize_t written = write(fd, run->slots[0].data, chunk);
        if (written < 0 && errno == EINTR) {
            continue;
        }
        if (written <= 0) {
            fail(run, "pretouch RX capture", written < 0 ? errno : EIO);
            return false;
        }
        remaining -= written;
    }
    if (lseek(fd, 0, SEEK_SET) < 0 || fseeko(run->rx_file, 0, SEEK_SET) != 0) {
        fail(run, "rewind RX capture", errno);
        return false;
    }
    run->rx_pretouched = true;
    return true;
}

static void truncate_capture(struct loopback *run)
{
    if (fflush(run->rx_file) != 0) {
        fail(run, "flush RX capture", errno);
    }
    int rc;
    do {
        rc = ftruncate(fileno(run->rx_file), (off_t)run->rx_bytes_written);
    } while (rc != 0 && errno == EINTR);
    if (rc != 0) {
        fail(run, "truncate RX capture to bytes written", errno);
    }
}

static void unlock_pool(struct loopback *run)
{
    for (uint32_t i = 0; i < run->mlock_locked_count; ++i) {
        if (munlock(run->slots[i].data, run->cfg.block_bytes) != 0) {
            fail(run, "munlock DMA slot", errno);
        }
    }
}

static bool lock_pool(struct loopback *run)
{
    for (uint32_t i = 0; i < run->cfg.pool_blocks; ++i) {
        if (mlock(run->slots[i].data, run->cfg.block_bytes) != 0) {
            int code = errno;
            if (code == EPERM || code == ENOMEM) {
                unlock_pool(run);
                run->mlock_locked_count = 0;
                run->mlock_denied = true;
                run->mlock_errno = code;
                return run->error[0] == '\0';
            }
            fail(run, "mlock DMA slot", code);
            return false;
        }
        ++run->mlock_locked_count;
    }
    return true;
}

static bool prepare_immediate_tx_buffers(struct loopback *run)
{
    const struct config *cfg = &run->cfg;
    size_t blocks = (size_t)(run->tx_size / (off_t)cfg->iq_bytes);
    bool preload = run->tx_file != NULL && blocks <= MAX_TX_PRELOAD_BYTES / cfg->block_bytes;
    size_t total_bytes = preload ? blocks * cfg->block_bytes : cfg->block_bytes;
    void *data;
    int code = posix_memalign(&data, PAGE_ALIGN, total_bytes);
    if (code != 0) {
        fail(run, "posix_memalign", code);
        return false;
    }
    if (preload) {
        run->tx_preload = data;
        run->tx_preload_blocks = blocks;
        run->tx_preload_bytes = total_bytes;
        for (size_t b = 0; b < blocks; ++b) {
            uint8_t *frame = run->tx_preload + b * cfg->block_bytes;
            memset(frame, 0, cfg->block_bytes);
            if (fread(frame + HEADER_BYTES, 1, cfg->iq_bytes, run->tx_file) != cfg->iq_bytes) {
                fail(run, "preload TX file", ferror(run->tx_file) ? errno : EIO);
                return false;
            }
        }
        if (fseeko(run->tx_file, 0, SEEK_SET) != 0) {
            fail(run, "rewind TX file", errno);
            return false;
        }
    } else {
        run->tx_buf = data;
        memset(run->tx_buf, 0, cfg->block_bytes);
    }
    if (cfg->mlock_pool) {
        if (mlock(data, total_bytes) == 0) {
            run->tx_preload_locked = preload;
            run->tx_buf_locked = !preload;
        } else if (errno != EPERM && errno != ENOMEM) {
            fail(run, preload ? "mlock TX preload" : "mlock TX buffer", errno);
            return false;
        }
    }
    return true;
}

static void cleanup_immediate_tx_buffers(struct loopback *run)
{
    if (run->tx_preload_locked && munlock(run->tx_preload, run->tx_preload_bytes) != 0) {
        fail(run, "munlock TX preload", errno);
    }
    if (run->tx_buf_locked && munlock(run->tx_buf, run->cfg.block_bytes) != 0) {
        fail(run, "munlock TX buffer", errno);
    }
    free(run->tx_preload);
    free(run->tx_buf);
    run->tx_preload = run->tx_buf = NULL;
    run->tx_preload_blocks = run->tx_preload_bytes = 0;
    run->tx_preload_locked = run->tx_buf_locked = false;
}

static bool prime_rx(struct loopback *run, const sigset_t *signals)
{
    const struct config *cfg = &run->cfg;
    size_t frame_bytes = HEADER_BYTES + cfg->iq_bytes;
    for (uint32_t p = 0; p < cfg->rx_prime_blocks; ++p) {
        struct observation *o=run->obs ? &run->obs[p] : NULL;
        if (o) o->wait=now_ns();
        uint64_t timestamp;
        if (!check_signal(run, signals, 0) ||
            !receive_validated_frame(run, run->slots[0].data, frame_bytes, &timestamp)) return false;
        if (o) {
            o->received=now_ns(); o->ts=timestamp;
            memcpy(&o->frame,run->slots[0].data+8,8);
        }
    }
    return true;
}

static bool prefill_tx(struct loopback *run, const sigset_t *signals)
{
    const struct config *cfg = &run->cfg;
    size_t frame_bytes = HEADER_BYTES + cfg->iq_bytes + TAIL_BYTES;
    for (uint32_t p = 0; p < cfg->tx_prefill_blocks; ++p) {
        if (!check_signal(run, signals, 0)) {
            return false;
        }
        uint8_t *frame = prepare_immediate_tx_frame(run);
        struct observation *o=run->obs ? &run->obs[cfg->rx_prime_blocks+p] : NULL;
        if (o) o->submit=now_ns();
        if (frame == NULL || !send_tx_frame(run, frame, frame_bytes, 0)) return false;
        if (o) o->sent=now_ns();
    }
    return true;
}

static void run_workers(struct loopback *run, const sigset_t *signals)
{
    struct {
        const char *label;
        void *(*fn)(void *);
        bool enabled;
        pthread_t tid;
        bool started;
    } workers[] = {
        {.label = "RX", .fn = rx_worker, .enabled = true},
        {.label = "SAVE", .fn = save_worker, .enabled = run->probe == NULL && run->rx_file != NULL},
        {.label = "TX", .fn = tx_worker, .enabled = run->cfg.send_delay > 0},
    };
    unsigned expected = 0;
    bool created_all = true;
    for (size_t i = 0; i < sizeof(workers) / sizeof(workers[0]); ++i) {
        if (!workers[i].enabled) {
            continue;
        }
        int status = pthread_create(&workers[i].tid, NULL, workers[i].fn, run);
        if (status != 0) {
            char op[32];
            snprintf(op, sizeof(op), "pthread_create(%s)", workers[i].label);
            fail(run, op, status);
            created_all = false;
            break;
        }
        workers[i].started = true;
        ++expected;
    }
    if (created_all) {
        for (;;) {
            sync_check(pthread_mutex_lock(&run->lock), "pthread_mutex_lock");
            bool done = run->workers_done == expected;
            sync_check(pthread_mutex_unlock(&run->lock), "pthread_mutex_unlock");
            if (done || !check_signal(run, signals, 20000000)) {
                break;
            }
        }
    }
    for (size_t i = sizeof(workers) / sizeof(workers[0]); i-- > 0;) {
        if (workers[i].started) {
            char op[32];
            snprintf(op, sizeof(op), "pthread_join(%s)", workers[i].label);
            sync_check(pthread_join(workers[i].tid, NULL), op);
        }
    }
}

static struct agc_decision compute_agc_step(double current_gain_db, struct signal_level level,
                                           const struct agc_config *cfg)
{
    const double eps = 1e-6, min_gain_db = 0.0;
    const double tolerance_db = 1.5, max_step_db = 12.0, clip_backoff_db = 6.0, min_delta_db = 0.25;
    double max_gain_db = cfg->max_gain_db;
    if (level.clipped_components > 0) {
        if (current_gain_db <= min_gain_db + eps) {
            return (struct agc_decision){min_gain_db, true, false, "min_clipped"};
        }
        double next_gain = fmax(min_gain_db, current_gain_db - clip_backoff_db);
        return (struct agc_decision){next_gain, false, false, "none"};
    }

    if (level.peak_dbfs > cfg->max_peak_dbfs) {
        if (current_gain_db <= min_gain_db + eps) {
            return (struct agc_decision){min_gain_db, true, true, "min"};
        }
        double delta = fmax(-max_step_db, cfg->max_peak_dbfs - level.peak_dbfs);
        double next_gain = fmin(max_gain_db, fmax(min_gain_db, current_gain_db + delta));
        return (struct agc_decision){next_gain, false, false, "none"};
    }

    if (level.rms_norm == 0.0) {
        if (current_gain_db >= max_gain_db - eps) {
            return (struct agc_decision){max_gain_db, true, true, "max"};
        }
        double next_gain = fmin(max_gain_db, current_gain_db + max_step_db);
        return (struct agc_decision){next_gain, false, false, "none"};
    }

    double delta_rms = cfg->target_rms_dbfs - level.rms_dbfs;
    double headroom_db = cfg->max_peak_dbfs - level.peak_dbfs;
    double desired_delta = fmin(delta_rms, headroom_db);
    if (fabs(delta_rms) <= tolerance_db) {
        return (struct agc_decision){current_gain_db, true, true, "none"};
    }
    if (delta_rms > 0.0 && headroom_db <= tolerance_db) {
        return (struct agc_decision){current_gain_db, true, true, "peak_limited"};
    }
    if (desired_delta > 0.0 && current_gain_db >= max_gain_db - eps) {
        return (struct agc_decision){current_gain_db, true, true, "max"};
    }
    if (desired_delta < 0.0 && current_gain_db <= min_gain_db + eps) {
        return (struct agc_decision){current_gain_db, true, true, "min"};
    }

    double delta = fmin(max_step_db, fmax(-max_step_db, desired_delta));
    double next_gain = fmin(max_gain_db, fmax(min_gain_db, current_gain_db + delta));
    if (fabs(next_gain - current_gain_db) < min_delta_db) {
        return (struct agc_decision){current_gain_db, true, true, "quantized"};
    }
    return (struct agc_decision){next_gain, false, false, "none"};
}

static bool reset_coax_stream(struct loopback *run)
{
    if (run->tx_file != NULL && fseeko(run->tx_file, 0, SEEK_SET) != 0) {
        fail(run, "rewind TX file", errno);
        return false;
    }
    init_tx_source(run);
    run->head = run->save_head = run->tail = run->count = run->save_count = 0;
    run->workers_done = 0;
    return CALL(run, set_tx_buffer_clear, 1) && configure_rx_stream(run);
}

static bool run_coax_agc(struct loopback *run, const sigset_t *signals)
{
    const struct config *cfg = &run->cfg;
    const struct agc_config *agc = &cfg->agc_cfg;
    struct agc_result *result = &run->agc_result;
    uint64_t probe_blocks = blocks_for_ms(agc->probe_ms, cfg->rate_hz, cfg->samples);
    uint32_t settle_blocks = agc->settle_blocks > 0 ? agc->settle_blocks :
                             cfg->warmup_blocks < 8 ? 8 :
                             cfg->warmup_blocks > 64 ? 64 : cfg->warmup_blocks;
    uint32_t baseline_timeout;
    if (!CALL(run, get_tx_timeout, run->tx_chip, run->tx_local_chan, &baseline_timeout)) {
        return false;
    }
    double gain = cfg->rx_gain_db;
    for (uint32_t it = 0; it < agc->max_iters; ++it) {
        float readback = NAN;
        if (!check_signal(run, signals, 0) ||
            !CALL(run, set_rx_rf_gain, run->rx_chip, run->rx_local_chan, (float)gain) ||
            !CALL(run, get_rx_rf_gain, run->rx_chip, run->rx_local_chan, &readback)) {
            return false;
        }
        if (!(readback >= 0.0 && readback <= max_hardware_rx_gain_db)) {
            fail_message(run, "AGC RX gain readback outside [0, 27] dB");
            return false;
        }
        if (it > 0 && fabs(readback - result->readback_gain_db) < 1e-3 &&
            result->level.clipped_components == 0 && result->level.peak_dbfs <= agc->max_peak_dbfs) {
            result->readback_gain_db = readback;
            result->iterations = it + 1;
            result->converged = true;
            result->rail = "hw_quantized";
            break;
        }

        if (!reset_coax_stream(run) || !prime_rx(run, signals) || !prefill_tx(run, signals)) {
            return false;
        }
        struct agc_probe probe = {
            .total_blocks = settle_blocks + probe_blocks,
            .settle_blocks = settle_blocks,
        };
        run->probe = &probe;
        run_workers(run, signals);
        run->probe = NULL;
        uint32_t end_timeout;
        if (run->stop_flag || !check_signal(run, signals, 0) ||
            !CALL(run, get_tx_timeout, run->tx_chip, run->tx_local_chan, &end_timeout)) {
            return false;
        }
        if (end_timeout != baseline_timeout) {
            fail_message(run, "AGC probe encountered a TX timeout");
            return false;
        }

        double rms_norm = sqrt(probe.sum_sq / ((double)probe_blocks * cfg->samples)) / 32768.0;
        struct signal_level level = {
            .rms_norm = rms_norm,
            .rms_dbfs = rms_norm > 0.0 ? 20.0 * log10(rms_norm) : -INFINITY,
            .peak_dbfs = probe.peak_abs > 0 ? 20.0 * log10(probe.peak_abs / 32768.0) : -INFINITY,
            .clipped_components = probe.clipped_components,
        };
        struct agc_decision decision = compute_agc_step(readback, level, agc);
        *result = (struct agc_result){readback, level, it + 1, decision.converged, decision.rail};
        if (decision.stop) {
            if (!decision.converged) {
                fail_message(run, "AGC failed to eliminate RX clipping at minimum gain");
                return false;
            }
            break;
        }
        if (it == agc->max_iters - 1) {
            result->rail = "max_iters";
            if (level.clipped_components > 0) {
                fail_message(run, "AGC failed to eliminate RX clipping within max_iters");
                return false;
            }
        }
        gain = decision.next_gain_db;
    }
    return reset_coax_stream(run);
}

static FILE *open_output(struct loopback *run, const char *path,
                         const struct stat *input, const struct stat *other, struct stat *output)
{
    int fd = open(path, O_WRONLY | O_CREAT | O_CLOEXEC | O_NONBLOCK, 0666);
    if (fd < 0) {
        fail(run, "open output file", errno);
        return NULL;
    }
    if (fstat(fd, output) != 0) {
        fail(run, "fstat output file", errno);
    } else if ((input != NULL && output->st_dev == input->st_dev && output->st_ino == input->st_ino) ||
               (other != NULL && output->st_dev == other->st_dev && output->st_ino == other->st_ino)) {
        fail(run, "TX input, RX capture and JSON report must use distinct files", 0);
    } else if (S_ISREG(output->st_mode) && ftruncate(fd, 0) != 0) {
        fail(run, "truncate output file", errno);
    } else {
        FILE *stream = fdopen(fd, "wb");
        if (stream != NULL) {
            return stream;
        }
        fail(run, "fdopen output file", errno);
    }
    if (close(fd) != 0) {
        fail(run, "close output descriptor", errno);
    }
    return NULL;
}

static bool passed(const struct loopback *run)
{
    bool captured = run->early_stopped ? run->rx_blocks > 0 :
                    run->rx_blocks >= run->cfg.num_blocks && run->tx_blocks >= run->cfg.num_blocks;
    return captured && run->dropped_blocks == 0 && run->tx_timeout_delta == 0 &&
           run->clipped_components == 0 && run->error[0] == '\0';
}

static size_t utf8_width(const unsigned char *p)
{
    if (*p < 0xc2 || *p > 0xf4) {
        return 0;
    }
    size_t width = *p < 0xe0 ? 2 : (*p < 0xf0 ? 3 : 4);
    for (size_t i = 1; i < width; ++i) {
        if (p[i] < 0x80 || p[i] > 0xbf) {
            return 0;
        }
    }
    if ((*p == 0xe0 && p[1] < 0xa0) || (*p == 0xed && p[1] > 0x9f) ||
        (*p == 0xf0 && p[1] < 0x90) || (*p == 0xf4 && p[1] > 0x8f)) {
        return 0;
    }
    return width;
}

static bool write_json_string(FILE *stream, const char *value)
{
    if (fputc('"', stream) == EOF) {
        return false;
    }
    for (const unsigned char *p = (const unsigned char *)value; *p != '\0'; ++p) {
        unsigned char byte = *p;
        if (byte == '"' || byte == '\\') {
            if (fputc('\\', stream) == EOF || fputc(byte, stream) == EOF) {
                return false;
            }
        } else if (byte < 0x20 || byte >= 0x7f) {
            /* A Linux process name can contain bytes that are not valid UTF-8. */
            size_t width = utf8_width(p);
            if (width > 0) {
                if (fwrite(p, 1, width, stream) != width) {
                    return false;
                }
                p += width - 1;
            } else if (fprintf(stream, "\\u%04x", (unsigned)byte) < 0) {
                return false;
            }
        } else if (fputc(byte, stream) == EOF) {
            return false;
        }
    }
    return fputc('"', stream) != EOF;
}

static bool write_json_number(FILE *stream, double value)
{
    return isfinite(value) ? fprintf(stream, "%.17g", value) >= 0 : fputs("null", stream) >= 0;
}

static bool write_agc_report(FILE *stream, const struct loopback *run)
{
    const struct agc_result *agc = &run->agc_result;
    return fprintf(stream, ",\"agc\":{\"initial_gain_db\":%.17g,\"final_gain_db\":",
                   run->cfg.rx_gain_db) >= 0 &&
           write_json_number(stream, agc->readback_gain_db) &&
           fputs(",\"readback_gain_db\":", stream) >= 0 &&
           write_json_number(stream, agc->readback_gain_db) &&
           fputs(",\"rms_dbfs\":", stream) >= 0 && write_json_number(stream, agc->level.rms_dbfs) &&
           fputs(",\"peak_dbfs\":", stream) >= 0 && write_json_number(stream, agc->level.peak_dbfs) &&
           fprintf(stream, ",\"clipped_components\":%" PRIu64 ",\"iterations\":%" PRIu32
                   ",\"converged\":%s,\"rail\":\"%s\"}", agc->level.clipped_components,
                   agc->iterations, agc->converged ? "true" : "false", agc->rail) >= 0;
}

static bool write_report(FILE *stream, const struct loopback *run)
{
    if (fprintf(stream,
                "{\"samples_per_block\":%" PRIu32 ",\"num_blocks\":%" PRIu64
                ",\"warmup_blocks\":%" PRIu32 ",\"rx_blocks\":%" PRIu64
                ",\"tx_blocks\":%" PRIu64 ",\"dropped_blocks\":%" PRIu64
                ",\"tx_timeout_count\":%" PRIu32 ",\"clipped_components\":%" PRIu64
                ",\"pool_total_bytes\":%zu,\"passed\":%s,\"error\":",
                run->cfg.samples, run->cfg.num_blocks, run->cfg.warmup_blocks,
                run->rx_blocks, run->tx_blocks, run->dropped_blocks, run->tx_timeout_delta,
                run->clipped_components, run->pool_total_bytes, passed(run) ? "true" : "false") < 0) {
        return false;
    }
    if (!(run->error[0] == '\0' ? fputs("null", stream) >= 0 :
          write_json_string(stream, run->error))) {
        return false;
    }
    if (run->rt_denied && fputs(",\"rt_warning\":\"SCHED_FIFO denied (EPERM)\"", stream) < 0) {
        return false;
    }
    const struct config *cfg = &run->cfg;
    if (cfg->allow_early_stop &&
        fprintf(stream, ",\"early_stopped\":%s", run->early_stopped ? "true" : "false") < 0) {
        return false;
    }
    if (run->rate_rb && fprintf(stream,",\"rx_rate_readback_hz\":%" PRIu64,run->rate_rb)<0) return false;
    if (run->gain_valid && fprintf(stream,",\"rx_gain_readback_db\":%.6f",run->gain_rb)<0) return false;
    if (run->timeout_valid && fprintf(stream,",\"timeout_start\":%u,\"timeout_end\":%u",run->timeout0,run->timeout1)<0) return false;
    if (fprintf(stream,",\"rx_prime_blocks\":%u,\"send_delay\":%" PRIu64,cfg->rx_prime_blocks,cfg->send_delay)<0) return false;
    if (fprintf(stream, ",\"tx_prefill_blocks\":%" PRIu32 ",\"pool_blocks\":%" PRIu32
                ",\"block_ms\":%.6f", cfg->tx_prefill_blocks, cfg->pool_blocks,
                cfg->samples * 1000.0 / (double)cfg->rate_hz) < 0) {
        return false;
    }
    if (cfg->mlock_pool &&
        fprintf(stream, ",\"mlock_locked\":%s",
                run->mlock_locked_count == cfg->pool_blocks ? "true" : "false") < 0) {
        return false;
    }
    if (run->mlock_denied &&
        fprintf(stream, ",\"mlock_warning\":\"mlock denied (%s)\"",
                run->mlock_errno == EPERM ? "EPERM" : "ENOMEM") < 0) {
        return false;
    }
    if (cfg->pretouch_rx &&
        fprintf(stream, ",\"rx_pretouched\":%s", run->rx_pretouched ? "true" : "false") < 0) {
        return false;
    }
    if (cfg->agc && !write_agc_report(stream, run)) {
        return false;
    }
    if (cfg->confirm_ota_ism || cfg->tx_channel_set || cfg->rx_channel_set) {
        const char *mode = cfg->confirm_ota_ism ? "ota-ism" : cfg->confirm_coax ? "coax" : "stub";
        if (fprintf(stream, ",\"tx_mode\":\"%s\",\"tx_channel\":%" PRIu32 ",\"rx_channel\":%" PRIu32
                    ",\"tx_atten_readback_db\":", mode, cfg->tx_channel, cfg->rx_channel) < 0 ||
            !write_json_number(stream, run->tx_atten_readback_db)) {
            return false;
        }
        if (cfg->tx_bandwidth_hz > 0 &&
            fprintf(stream, ",\"tx_bandwidth_hz\":%" PRIu64, cfg->tx_bandwidth_hz) < 0) {
            return false;
        }
    }
    return fputs("}\n", stream) >= 0 && fflush(stream) == 0;
}

int main(int argc, char **argv)
{
    struct loopback run = {
        .cfg = {
            .proc_root = "/proc",
            .num_blocks = 200, .send_delay = 30720, .rate_hz = 491520000, .rf_hz = 760850000,
            .samples = 30720, .warmup_blocks = 8, .pool_blocks = DEFAULT_MIN_POOL_BLOCKS,
            .peak = 3276, .rx_cpu = -1, .tx_cpu = -1, .save_cpu = -1,
            .tone_hz = 1536000.0, .tx_atten_db = 25.0,
            .agc_cfg = {.target_rms_dbfs = -18.0, .max_peak_dbfs = -3.0,
                        .max_gain_db = max_hardware_rx_gain_db, .probe_ms = 10.0, .max_iters = 6},
        },
        .tx_atten_readback_db = NAN,
        .agc_result = {
            .readback_gain_db = NAN, .level = {.rms_dbfs = -INFINITY, .peak_dbfs = -INFINITY},
            .rail = "none",
        },
        .lock = PTHREAD_MUTEX_INITIALIZER,
        .not_empty = PTHREAD_COND_INITIALIZER, .not_full = PTHREAD_COND_INITIALIZER,
        .save_ready = PTHREAD_COND_INITIALIZER,
    };
    const struct config *cfg = &run.cfg;
    int status = parse_options(argc, argv, &run.cfg);
    if (status >= 0) {
        return status;
    }

    FILE *json_file = NULL, *report_stdout = stdout;
    void *library = NULL;
    sigset_t signals;
    struct stat tx_stat, rx_stat, json_stat;
    int tx_fd = -1;
    off_t rx_pretouch_bytes = 0;
    bool rx_preallocated = false;

    if (sigemptyset(&signals) != 0 || sigaddset(&signals, SIGINT) != 0 ||
        sigaddset(&signals, SIGTERM) != 0 || sigaddset(&signals, SIGUSR1) != 0) {
        fail(&run, "prepare signal set", errno);
        goto cleanup;
    }
    struct sigaction ignore_pipe = {.sa_handler = SIG_IGN};
    if (sigemptyset(&ignore_pipe.sa_mask) != 0 || sigaction(SIGPIPE, &ignore_pipe, NULL) != 0) {
        fail(&run, "ignore SIGPIPE", errno);
        goto cleanup;
    }
    status = pthread_sigmask(SIG_BLOCK, &signals, NULL);
    if (status != 0) {
        fail(&run, "pthread_sigmask", status);
        goto cleanup;
    }
    bool live_hw = cfg->confirm_coax || cfg->confirm_ota_ism;
    if (live_hw && !check_xdma_free(&run)) {
        goto cleanup;
    }
    if (cfg->tx_path != NULL) {
        tx_fd = open(cfg->tx_path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        if (tx_fd < 0) {
            fail(&run, "open TX file", errno);
            goto cleanup;
        }
        if (fstat(tx_fd, &tx_stat) != 0) {
            fail(&run, "fstat TX file", errno);
            goto cleanup;
        }
        if (!S_ISREG(tx_stat.st_mode) || tx_stat.st_size <= 0 ||
            tx_stat.st_size % (off_t)cfg->iq_bytes != 0) {
            status = option_error("--tx-file must contain a positive whole number of CI16 blocks");
            goto cleanup;
        }
        run.tx_file = fdopen(tx_fd, "rb");
        if (run.tx_file == NULL) {
            fail(&run, "fdopen TX file", errno);
            goto cleanup;
        }
        tx_fd = -1;
        if (setvbuf(run.tx_file, NULL, _IONBF, 0) != 0) {
            fail(&run, "disable TX file buffering", errno);
            goto cleanup;
        }
        run.tx_size = tx_stat.st_size;
    }
    if (live_hw) {
        /* The vendor library prints diagnostics to stdout. Reserve stdout for JSON. */
        int fd = dup(STDOUT_FILENO);
        if (fd < 0) {
            fail(&run, "dup stdout", errno);
            goto cleanup;
        }
        FILE *saved = fdopen(fd, "w");
        if (saved == NULL) {
            fail(&run, "fdopen stdout", errno);
            if (close(fd) != 0) {
                fail(&run, "close saved stdout", errno);
            }
            goto cleanup;
        }
        report_stdout = saved;
        if (dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
            fail(&run, "redirect vendor stdout", errno);
            goto cleanup;
        }
    }
    library = dlopen(cfg->lib_path, RTLD_NOW | RTLD_LOCAL);
    if (library == NULL) {
        fprintf(stderr, "%s\n", dlerror());
        fail(&run, "dlopen", 0);
        goto cleanup;
    }
    status = bind_api(&run, library);
    if (status != 0) {
        goto cleanup;
    }

    const struct stat *input = run.tx_file == NULL ? NULL : &tx_stat;
    if (cfg->rx_path != NULL) {
        run.rx_file = open_output(&run, cfg->rx_path, input, NULL, &rx_stat);
        if (run.rx_file == NULL) {
            goto cleanup;
        }
        if (setvbuf(run.rx_file, NULL, _IONBF, 0) != 0) {
            fail(&run, "disable RX capture buffering", errno);
            goto cleanup;
        }
        if (cfg->allow_early_stop && !S_ISREG(rx_stat.st_mode)) {
            fail_message(&run, "--allow-early-stop requires a regular RX capture file");
            goto cleanup;
        }
        if (S_ISREG(rx_stat.st_mode)) {
            size_t frame_write = (cfg->raw_rx ? 0 : HEADER_BYTES) + cfg->iq_bytes;
            if (cfg->allow_early_stop && cfg->num_blocks > (uint64_t)(INT64_MAX / frame_write)) {
                fail_message(&run, "RX capture size exceeds the file offset limit");
                goto cleanup;
            }
            if (cfg->allow_early_stop || cfg->num_blocks <= (uint64_t)(MAX_PREALLOC_BYTES / frame_write)) {
                int rx_fd = fileno(run.rx_file);
                off_t bytes = (off_t)(cfg->num_blocks * frame_write);
                int rc;
                do {
                    rc = fallocate(rx_fd, FALLOC_FL_KEEP_SIZE, 0, bytes);
                } while (rc != 0 && errno == EINTR);
                if (rc != 0 && (cfg->allow_early_stop ||
                    (errno != EOPNOTSUPP && errno != ENOSYS && errno != EINVAL && errno != ENOSPC))) {
                    fail(&run, "preallocate RX capture", errno);
                    goto cleanup;
                }
                if (cfg->pretouch_rx) {
                    rx_pretouch_bytes = bytes;
                    rx_preallocated = rc == 0;
                }
                /* On a short write, discard the incomplete frame during cleanup. */
                run.rx_needs_truncate = cfg->allow_early_stop;
            }
        }
    }
    if (cfg->json_path != NULL) {
        json_file = open_output(&run, cfg->json_path, input, run.rx_file ? &rx_stat : NULL,
                                &json_stat);
        if (json_file == NULL) {
            goto cleanup;
        }
    }
    for (size_t i = 0; i < cfg->pool_blocks; ++i) {
        void *data;
        int code = posix_memalign(&data, PAGE_ALIGN, cfg->block_bytes);
        if (code != 0) {
            fail(&run, "posix_memalign", code);
            goto cleanup;
        }
        memset(data, 0, cfg->block_bytes);
        run.slots[i].data = data;
        run.pool_total_bytes += cfg->block_bytes;
    }

    if ((cfg->mlock_pool && !lock_pool(&run)) ||
        (rx_pretouch_bytes > 0 && !pretouch_capture(&run, &signals, rx_pretouch_bytes,
                                                   rx_preallocated))) {
        goto cleanup;
    }
    if (cfg->send_delay == 0 && !prepare_immediate_tx_buffers(&run)) {
        goto cleanup;
    }
    if (!check_signal(&run, &signals, 0)) {
        goto cleanup;
    }
    run.device = run.api.module_open(PCIE);
    if (run.device == NULL) {
        fail(&run, "bhsdr_module_open returned NULL", 0);
        goto cleanup;
    }
    if (getenv("BLOCK_LOG")) {
        if (cfg->num_blocks>100000 || cfg->warmup_blocks>100000 || cfg->rx_prime_blocks>100000 ||
            cfg->send_delay || cfg->agc || !run.rx_file) {
            fail_message(&run,"unsupported trace configuration"); goto cleanup;
        }
        size_t count=cfg->num_blocks+cfg->warmup_blocks+cfg->tx_prefill_blocks+cfg->rx_prime_blocks;
        run.obs=calloc(count,sizeof(*run.obs));
        if (!run.obs) { fail_message(&run,"trace allocation"); goto cleanup; }
        for (size_t j=0;j<count;j++) ((volatile struct observation*)run.obs)[j].wait=0;
    }
    uint32_t baseline_timeout;
    if (configure(&run, &baseline_timeout)) {
        init_tx_source(&run);
        if (!cfg->agc || (run_coax_agc(&run, &signals) &&
                         CALL(&run, get_tx_timeout, run.tx_chip, run.tx_local_chan,
                              &baseline_timeout))) {
            if (check_signal(&run, &signals, 0) && prime_rx(&run, &signals) &&
                prefill_tx(&run, &signals)) {
                run_workers(&run, &signals);
            }
            uint32_t end_timeout;
            if (CALL(&run, get_tx_timeout, run.tx_chip, run.tx_local_chan, &end_timeout)) {
                run.timeout0 = baseline_timeout;
                run.timeout1 = end_timeout;
                run.timeout_valid = true;
                run.tx_timeout_delta = end_timeout - baseline_timeout;
            }
        }
    }
    CALL(&run, set_tx_cyclic_enable, 0);
    CALL(&run, set_tx_data_mode, 4);
    if (run.tx_atten_configured && cfg->tx_atten_db < 25.0) {
        CALL(&run, set_tx_attenuation, run.tx_chip, run.tx_local_chan, 25.0f);
    }
    CALL(&run, set_rx_start, 0);
    api_status(&run, "bhsdr_module_close", run.api.module_close(run.device));
    if (!run.early_stopped && run.rx_blocks < cfg->num_blocks && run.error[0] == '\0') {
        check_signal(&run, &signals, 0);
    }

cleanup:
    if (library != NULL && dlclose(library) != 0) {
        fail(&run, "dlclose", 0);
    }
    if (report_stdout != stdout && fflush(stdout) != 0) {
        fail(&run, "flush vendor stdout", errno);
    }
    cleanup_immediate_tx_buffers(&run);
    unlock_pool(&run);
    for (size_t i = 0; i < cfg->pool_blocks; ++i) {
        free(run.slots[i].data);
    }
    if (run.rx_needs_truncate) {
        truncate_capture(&run);
    }
    if (run.rx_file != NULL && fclose(run.rx_file) != 0) {
        fail(&run, "close RX capture", errno);
    }
    if (run.tx_file != NULL && fclose(run.tx_file) != 0) {
        fail(&run, "close TX file", errno);
    }
    if (tx_fd >= 0 && close(tx_fd) != 0) {
        fail(&run, "close TX file descriptor", errno);
    }
    if (run.obs) {
        FILE *f=fopen(getenv("BLOCK_LOG"),"wx");
        if (!f) fail(&run,"create block log",errno);
        else {
            uint64_t pre=cfg->rx_prime_blocks+cfg->tx_prefill_blocks;
            for(uint64_t i=0;i<pre+cfg->num_blocks+cfg->warmup_blocks;i++) {
                const char *phase=i<cfg->rx_prime_blocks?"prime":i<pre?"prefill":i<pre+cfg->warmup_blocks?"warmup":"data";
                struct observation o=run.obs[i];
                if (fprintf(f,"{\"index\":%" PRIu64 ",\"phase\":\"%s\"",i,phase)<0) break;
#define FIELD(k) fprintf(f,",\"" #k "\":%" PRIu64,(uint64_t)o.k)
                FIELD(wait); FIELD(ready); FIELD(submit); FIELD(sent); FIELD(received);
                FIELD(save); FIELD(write); FIELD(written); FIELD(released); FIELD(ts);
                FIELD(frame); FIELD(clipped); FIELD(before); FIELD(acquired);
                FIELD(queued); FIELD(draining); FIELD(after);
#undef FIELD
                fputs("}\n",f);
            }
            if (ferror(f)) fail(&run,"write block log",errno);
            if (fclose(f)) fail(&run,"close block log",errno);
        }
        free(run.obs);
    }
    if (json_file != NULL) {
        if ((status != 2 || run.error[0] != '\0') && !write_report(json_file, &run)) {
            fail(&run, "write JSON report", errno);
        }
        if (fclose(json_file) != 0) {
            fail(&run, "close JSON report", errno);
        }
    }
    if ((status != 2 || run.error[0] != '\0') && !write_report(report_stdout, &run)) {
        fail(&run, "write JSON to stdout", errno);
    }
    if (report_stdout != stdout && fclose(report_stdout) != 0) {
        fail(&run, "close JSON stdout stream", errno);
    }
    sync_check(pthread_cond_destroy(&run.not_empty), "pthread_cond_destroy(not_empty)");
    sync_check(pthread_cond_destroy(&run.not_full), "pthread_cond_destroy(not_full)");
    sync_check(pthread_cond_destroy(&run.save_ready), "pthread_cond_destroy(save_ready)");
    sync_check(pthread_mutex_destroy(&run.lock), "pthread_mutex_destroy");
    if (status == 2 && run.error[0] == '\0') {
        return 2;
    }
    return passed(&run) ? 0 : 1;
}
