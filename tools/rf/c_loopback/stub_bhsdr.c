#define _GNU_SOURCE

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { HEADER_BYTES = 64, TAIL_BYTES = 64, PAGE_ALIGN = 4096, SAMPLE_ALIGN = 2048,
       LOOP_LEAD = 4, LOOP_SLOTS = 64, LOOP_BYTES_MAX = 64 * 1024 * 1024 };
enum bhsdr_interface_type { PCIE = 0, USB = 1, GIGABIT = 2 };
enum rx_state { RX_IDLE, RX_CLEARED, RX_CONFIGURED };

/* The CLI checks the marker before calling any API in stub mode. */
const uint32_t rfai_stub_loopback_abi = 1;

/* The local x86-64 and Orin AArch64 targets both use little-endian integers. */
#pragma pack(push, 1)
struct pcie_frame_head_rx {
    uint16_t frame_head;
    uint8_t frame_type;
    uint8_t chan;
    uint32_t samples;
    uint64_t frame_num;
    uint8_t resv[40];
    uint64_t timestamp;
};

struct pcie_frame_head_tx {
    uint16_t frame_head;
    uint8_t frame_type;
    uint8_t chan;
    uint32_t samples;
    uint64_t timestamp;
    uint32_t frame_num;
    uint8_t ant_mode;
    uint8_t resv[43];
};
#pragma pack(pop)

_Static_assert(sizeof(struct pcie_frame_head_rx) == HEADER_BYTES, "RX header size");
_Static_assert(offsetof(struct pcie_frame_head_rx, timestamp) == 56, "RX timestamp offset");
_Static_assert(sizeof(struct pcie_frame_head_tx) == HEADER_BYTES, "TX header size");
_Static_assert(offsetof(struct pcie_frame_head_tx, timestamp) == 8, "TX timestamp offset");
_Static_assert(offsetof(struct pcie_frame_head_tx, frame_num) == 16, "TX frame number offset");
_Static_assert(offsetof(struct pcie_frame_head_tx, ant_mode) == 20, "TX antenna mode offset");

struct stub_module {
    pthread_mutex_t dma_lock;
    pthread_cond_t iq_ready;
    uint64_t sampling_freq[2];
    uint64_t rx_sampling_readback_override;
    uint64_t lo_freq[2];
    uint64_t tx_sampling_freq[2];
    uint64_t tx_lo_freq[2];
    uint64_t timestamp;
    uint64_t frame_num;
    uint64_t blocks_emitted;
    uint64_t drop_at;
    uint64_t bad_magic_at;
    uint64_t bad_timestamp_at;
    uint64_t clear_jump;
    double tone_hz;
    double phase[4];
    double path_loss_db, gain_step_db;
    float gain_db[2][2];
    uint32_t noise_seed[4];
    uint32_t active_rx_mask;
    uint32_t samples;
    uint32_t tx_timeout_count[2][2];
    float tx_atten_db[2][2];
    uint8_t tx_atten_set[2][2];
    double tx_atten_readback_override;
    int has_tx_atten_readback_override, check_safe_exit_atten;
    uint32_t tx_mode;
    int apply_atten;
    double ref_atten, cyclic_noise_std;
    uint32_t cyclic_mask, period;
    int32_t skew;
    double matrix[8];
    int16_t *cyclic_iq;
    uint8_t *loop_iq;
    size_t loop_head, loop_count, loop_depth, loop_lead;
    uint64_t loop_start_block, next_tx_block, next_tx_rx_ts, send_delay;
    int32_t tx_delay_ms;
    int loopback, inject_timeout, tx_immediate, require_tx_immediate;
    int apply_rx_gain;
    enum rx_state rx_state;
    uint8_t phase_synced, rf_chip_num, rf_chan_num, active_rx_chan;
};

static int read_u64_setting(const char *name, uint64_t default_value, uint64_t *value)
{
    const char *text = getenv(name);
    *value = default_value;
    if (text == NULL) {
        return 0;
    }
    char *end;
    errno = 0;
    unsigned long long parsed = strtoull(text, &end, 10);
    if (*text < '0' || *text > '9' || *end != '\0' || errno != 0) {
        return -1;
    }
    *value = parsed;
    return 0;
}

static int read_block_index(const char *name, uint64_t *value)
{
    return read_u64_setting(name, UINT64_MAX, value);
}

static int read_int_setting(const char *name, int32_t min, int32_t max, int32_t *value)
{
    const char *text = getenv(name);
    if (text == NULL) {
        return 0;
    }
    char *end;
    errno = 0;
    long result = strtol(text, &end, 10);
    if (end == text || *end != '\0' || errno != 0 || result < min || result > max) {
        return -EINVAL;
    }
    *value = (int32_t)result;
    return 0;
}

static int read_double_setting(const char *name, double min, double *value)
{
    const char *text = getenv(name);
    if (text == NULL) {
        return 0;
    }
    char *end;
    double result = strtod(text, &end);
    if (end == text || *end != '\0' || !isfinite(result) || result < min) {
        return -EINVAL;
    }
    *value = result;
    return 0;
}

void *bhsdr_module_open(enum bhsdr_interface_type interface_type)
{
    const char *fail = getenv("RFAI_STUB_FAIL_OPEN");
    if (interface_type != PCIE || (fail != NULL && strcmp(fail, "1") == 0)) {
        return NULL;
    }
    struct stub_module *module = calloc(1, sizeof(*module));
    if (module == NULL) {
        return NULL;
    }
    module->rf_chip_num = 2;
    module->rf_chan_num = 2;
    module->sampling_freq[0] = module->sampling_freq[1] = 491520000;
    module->lo_freq[0] = module->lo_freq[1] = 760850000;
    module->active_rx_mask = 0xF;
    for (uint32_t ch = 0; ch < 4; ++ch) {
        module->noise_seed[ch] = UINT32_C(0x13579bdf) + ch * UINT32_C(0x1020304);
    }
    int32_t active_mask = 0xF;
    if (read_int_setting("RFAI_STUB_ACTIVE_RX_MASK", 0, 15, &active_mask) != 0) {
        free(module);
        return NULL;
    }
    module->active_rx_mask = (uint32_t)active_mask;
    module->phase_synced = 1;
    module->tone_hz = 1536000.0;
    for (uint8_t chip = 0; chip < module->rf_chip_num; ++chip) {
        for (uint8_t chan = 0; chan < module->rf_chan_num; ++chan) {
            module->tx_timeout_count[chip][chan] = 17;
        }
    }
    const char *check = getenv("RFAI_STUB_CHECK_SAFE_EXIT_ATTEN");
    module->check_safe_exit_atten = check != NULL && strcmp(check, "1") == 0;
    module->has_tx_atten_readback_override = getenv("RFAI_STUB_TX_ATTEN_READBACK") != NULL;
    module->tx_mode = 4;
    const char *inject_timeout = getenv("RFAI_STUB_INJECT_TX_TIMEOUT");
    module->inject_timeout = inject_timeout != NULL && strcmp(inject_timeout, "1") == 0;
    module->require_tx_immediate = getenv("RFAI_STUB_REQUIRE_TX_IMMEDIATE") != NULL;
    module->ref_atten = 25.0;
    const char *atten = getenv("RFAI_STUB_CYCLIC_APPLY_ATTEN");
    module->apply_atten = atten && strcmp(atten, "1") == 0;
    if (read_double_setting("RFAI_STUB_CYCLIC_REF_ATTEN_DB", -INFINITY, &module->ref_atten) ||
        read_double_setting("RFAI_STUB_CYCLIC_NOISE_STD", 0, &module->cyclic_noise_std)) {
        free(module);
        return NULL;
    }
    const char *apply_rx_gain = getenv("RFAI_STUB_APPLY_RX_GAIN");
    module->apply_rx_gain = apply_rx_gain != NULL && strcmp(apply_rx_gain, "1") == 0;
    if (module->apply_rx_gain &&
        (read_double_setting("RFAI_STUB_PATH_LOSS_DB", -INFINITY, &module->path_loss_db) != 0 ||
         read_double_setting("RFAI_STUB_GAIN_STEP_DB", 0.0, &module->gain_step_db) != 0)) {
        free(module);
        return NULL;
    }
    const char *tone = getenv("RFAI_STUB_TONE_HZ");
    if (tone != NULL) {
        char *end;
        module->tone_hz = strtod(tone, &end);
        if (end == tone || *end != '\0' || !isfinite(module->tone_hz)) {
            free(module);
            return NULL;
        }
    }
    if (read_double_setting("RFAI_STUB_TX_ATTEN_READBACK", -INFINITY,
                            &module->tx_atten_readback_override) != 0
        || read_u64_setting("RFAI_STUB_RX_SAMPLE_RATE_READBACK", 0,
                            &module->rx_sampling_readback_override) != 0
        || read_block_index("RFAI_STUB_INJECT_DROP_AT_BLOCK", &module->drop_at) != 0
        || read_block_index("RFAI_STUB_INJECT_BAD_MAGIC_AT_BLOCK", &module->bad_magic_at) != 0
        || read_block_index("RFAI_STUB_INJECT_BAD_TIMESTAMP_AT_BLOCK",
                            &module->bad_timestamp_at) != 0
        || read_u64_setting("RFAI_STUB_INJECT_CLEAR_JUMP", 0, &module->clear_jump) != 0) {
        free(module);
        return NULL;
    }
    if (pthread_mutex_init(&module->dma_lock, NULL) != 0) {
        free(module);
        return NULL;
    }
    if (pthread_cond_init(&module->iq_ready, NULL) != 0) {
        pthread_mutex_destroy(&module->dma_lock);
        free(module);
        return NULL;
    }
    return module;
}

int32_t bhsdr_module_close(void *handle)
{
    if (handle == NULL) {
        return 0;
    }
    struct stub_module *module = handle;
    int unsafe = 0;
    if (module->check_safe_exit_atten) {
        for (uint8_t chip = 0; chip < module->rf_chip_num; ++chip) {
            for (uint8_t chan = 0; chan < module->rf_chan_num; ++chan) {
                if (module->tx_atten_set[chip][chan] && module->tx_atten_db[chip][chan] < 25.0f) {
                    unsafe = 1;
                }
            }
        }
    }
    int status = pthread_cond_destroy(&module->iq_ready);
    int mutex_status = pthread_mutex_destroy(&module->dma_lock);
    free(module->cyclic_iq);
    free(module->loop_iq);
    free(module);
    return unsafe ? -2 : status != 0 ? -status : -mutex_status;
}

int32_t bhsdr_get_hardware_info(void *handle, uint32_t *info)
{
    (void)handle;
    *info = 0x9044;
    return 0;
}

int32_t bhsdr_get_firmware_version(void *handle, uint32_t *version)
{
    if (handle == NULL || version == NULL) {
        return -1;
    }
    *version = 4;
    return 0;
}

int32_t bhsdr_get_rf_chip_num(void *handle, uint8_t *num)
{
    const struct stub_module *module = handle;
    if (handle == NULL || num == NULL) {
        return -1;
    }
    *num = module->rf_chip_num;
    return 0;
}

int32_t bhsdr_get_rf_chan_num(void *handle, uint8_t *num)
{
    const struct stub_module *module = handle;
    if (handle == NULL || num == NULL) {
        return -1;
    }
    *num = module->rf_chan_num;
    return 0;
}

int32_t bhsdr_get_rx_sampling_freq(void *handle, uint8_t chip, uint64_t *freq)
{
    const struct stub_module *module = handle;
    if (handle == NULL || freq == NULL || chip >= module->rf_chip_num) {
        return -2;
    }
    *freq = module->rx_sampling_readback_override != 0
        ? module->rx_sampling_readback_override : module->sampling_freq[chip];
    return 0;
}

int32_t bhsdr_set_rx_sampling_freq(void *handle, uint8_t chip, uint64_t freq)
{
    struct stub_module *module = handle;
    if (handle == NULL || chip >= module->rf_chip_num || freq == 0) {
        return -2;
    }
    module->sampling_freq[chip] = freq;
    module->phase_synced = 0;
    return 0;
}

int32_t bhsdr_set_tx_sampling_freq(void *handle, uint8_t chip, uint64_t freq)
{
    struct stub_module *module = handle;
    if (handle == NULL || chip >= module->rf_chip_num || freq == 0) {
        return -2;
    }
    module->tx_sampling_freq[chip] = freq;
    module->phase_synced = 0;
    return 0;
}

int32_t bhsdr_get_rx_lo_freq(void *handle, uint8_t chip, uint64_t *freq)
{
    const struct stub_module *module = handle;
    if (handle == NULL || freq == NULL || chip >= module->rf_chip_num) {
        return -2;
    }
    *freq = module->lo_freq[chip];
    return 0;
}

int32_t bhsdr_set_rx_lo_freq(void *handle, uint8_t chip, uint64_t freq)
{
    struct stub_module *module = handle;
    if (handle == NULL || chip >= module->rf_chip_num || freq == 0) {
        return -2;
    }
    module->lo_freq[chip] = freq;
    return 0;
}

int32_t bhsdr_set_tx_lo_freq(void *handle, uint8_t chip, uint64_t freq)
{
    struct stub_module *module = handle;
    if (handle == NULL || chip >= module->rf_chip_num || freq == 0) {
        return -2;
    }
    module->tx_lo_freq[chip] = freq;
    return 0;
}

int32_t bhsdr_set_rx_gain_control_mode(void *handle, uint8_t chip, uint8_t chan, uint8_t gc_mode)
{
    const struct stub_module *module = handle;
    if (handle == NULL || chip >= module->rf_chip_num || chan >= module->rf_chan_num ||
        gc_mode > 2) {
        return -2;
    }
    return 0;
}

int32_t bhsdr_set_rx_rf_gain(void *handle, uint8_t chip, uint8_t chan, float gain_db)
{
    struct stub_module *module = handle;
    if (handle == NULL || chip >= module->rf_chip_num || chan >= module->rf_chan_num ||
        !module->phase_synced) {
        return -2;
    }
    if (module->apply_rx_gain) {
        if (!isfinite(gain_db)) {
            return -EINVAL;
        }
        double step = module->gain_step_db;
        if (step > 0.0) {
            double gain = fmin(27.0, fmax(0.0, gain_db));
            double lower = fmod(gain, step);
            double upper = step - lower;
            gain_db = (float)fmin(27.0, lower >= upper ? gain + upper : gain - lower);
        }
    }
    module->gain_db[chip][chan] = gain_db;
    return 0;
}

int32_t bhsdr_get_rx_rf_gain(void *handle, uint8_t chip, uint8_t chan, float *gain_db)
{
    const struct stub_module *module = handle;
    if (handle == NULL || gain_db == NULL || chip >= module->rf_chip_num ||
        chan >= module->rf_chan_num) {
        return -2;
    }
    *gain_db = module->gain_db[chip][chan];
    return 0;
}

int32_t bhsdr_set_tx_attenuation(void *handle, uint8_t chip, uint8_t chan, float attenuation_db)
{
    struct stub_module *module = handle;
    if (handle == NULL || chip >= module->rf_chip_num || chan >= module->rf_chan_num ||
        !isfinite(attenuation_db) || !module->phase_synced) {
        return -2;
    }
    module->tx_atten_db[chip][chan] = attenuation_db;
    module->tx_atten_set[chip][chan] = 1;
    return 0;
}

int32_t bhsdr_get_tx_attenuation(void *handle, uint8_t chip, uint8_t chan, float *attenuation_db)
{
    const struct stub_module *module = handle;
    if (handle == NULL || chip >= module->rf_chip_num || chan >= module->rf_chan_num ||
        attenuation_db == NULL) {
        return -2;
    }
    *attenuation_db = module->has_tx_atten_readback_override
        ? (float)module->tx_atten_readback_override : module->tx_atten_db[chip][chan];
    return 0;
}

int32_t bhsdr_set_rf_phase_sync(void *handle, uint8_t enable)
{
    struct stub_module *module = handle;
    module->phase_synced = enable;
    return 0;
}

int32_t bhsdr_set_tx_cyclic_enable(void *handle, uint32_t enable)
{
    struct stub_module *module = handle;
    if (!module || (enable && enable != 3 && enable != 12)) return -2;
    module->cyclic_mask = enable;
    if (!enable) module->period = 0;
    return 0;
}

int32_t bhsdr_set_tx_data_mode(void *handle, uint32_t mode)
{
    struct stub_module *module = handle;
    if (handle == NULL || mode > 5) {
        return -2;
    }
    module->tx_mode = mode;
    return 0;
}

int32_t bhsdr_set_tx_buffer_clear(void *handle, uint32_t enable)
{
    struct stub_module *module = handle;
    if (module && (enable == 3 || enable == 12)) {
        module->period = 0;
        module->loopback = 0;
        return 0;
    }
    if (handle == NULL || enable > 1) {
        return -2;
    }
    if (enable == 1) {
        module->loopback = 1;
        module->loop_head = 0;
        module->loop_count = 0;
    }
    return 0;
}

int32_t bhsdr_get_tx_timeout(void *handle, uint8_t chip, uint32_t chan, uint32_t *timeout)
{
    struct stub_module *module = handle;
    if (handle == NULL || chip >= module->rf_chip_num || chan >= module->rf_chan_num ||
        timeout == NULL) {
        return -2;
    }
    int status = pthread_mutex_lock(&module->dma_lock);
    if (status != 0) {
        return -status;
    }
    *timeout = module->tx_timeout_count[chip][chan];
    return -pthread_mutex_unlock(&module->dma_lock);
}

static int single_channel(
    const struct stub_module *module, uint32_t chan_mask, uint8_t *channel)
{
    uint32_t total = (uint32_t)module->rf_chip_num * module->rf_chan_num;
    if (chan_mask == 0 || (chan_mask & (chan_mask - 1)) != 0) {
        return 0;
    }
    for (uint8_t idx = 0; idx < total; ++idx) {
        if (chan_mask == (UINT32_C(1) << idx)) {
            *channel = idx;
            return 1;
        }
    }
    return 0;
}

int32_t bhsdr_set_rx_channel_enable(void *handle, uint32_t chan_mask)
{
    const struct stub_module *module = handle;
    if (handle == NULL || chan_mask == 0) {
        return -2;
    }
    uint32_t total = (uint32_t)module->rf_chip_num * module->rf_chan_num;
    if (total < 32 && (chan_mask >> total) != 0) {
        return -2;
    }
    return 0;
}

static int rx_channel(const struct stub_module *m, uint32_t mask, uint8_t *ch)
{
    if (!m->cyclic_mask) return single_channel(m, mask, ch);
    *ch = mask == 3 ? 0 : 2;
    return mask == m->cyclic_mask && m->period;
}

int32_t bhsdr_set_rx_buffer_clear(void *handle, uint32_t chan_mask)
{
    struct stub_module *module = handle;
    uint8_t ch = 0;
    if (handle == NULL || !rx_channel(module, chan_mask, &ch)) {
        return -2;
    }
    module->active_rx_chan = ch;
    module->rx_state = RX_CLEARED;
    return 0;
}

int32_t bhsdr_set_rx_start(void *handle, uint32_t enable)
{
    struct stub_module *module = handle;
    if (enable == 0) {
        module->rx_state = RX_IDLE;
    }
    return 0;
}

static int valid_sample_count(uint32_t samples)
{
    return samples > 0 && samples % SAMPLE_ALIGN == 0 && samples <= (INT32_MAX - HEADER_BYTES) / 4;
}

int32_t bhsdr_recv_config(void *handle, uint32_t samples, uint32_t chan_mask, uint64_t start_ts)
{
    struct stub_module *module = handle;
    uint8_t ch = 0;
    if (handle == NULL || !module->phase_synced || !valid_sample_count(samples)
        || !rx_channel(module, chan_mask, &ch)) {
        return -2;
    }
    if (module->cyclic_mask && (start_ts || samples > (INT32_MAX/2 - HEADER_BYTES)/4))
        return -2;
    int32_t result = (int32_t)samples;
    if (module->loopback) {
        if (module->tx_mode != 0 ||
            samples > (32 * 1024 * 1024 - HEADER_BYTES - TAIL_BYTES) / 4) {
            return -2;
        }
        int status = read_int_setting("RFAI_STUB_RECV_CONFIG_RC", INT32_MIN, INT32_MAX, &result);
        if (status != 0) {
            return status;
        }
        status = read_int_setting("RFAI_STUB_TX_DELAY_MS", 0, 100, &module->tx_delay_ms);
        if (status != 0) {
            return status;
        }
        size_t iq_bytes = (size_t)samples * 4;
        size_t depth = LOOP_BYTES_MAX / iq_bytes;
        if (depth > LOOP_SLOTS) {
            depth = LOOP_SLOTS;
        }
        uint8_t *data = realloc(module->loop_iq, depth * iq_bytes);
        if (data == NULL) {
            return -1;
        }
        module->loop_iq = data;
        module->loop_head = 0;
        module->loop_count = 0;
        module->loop_depth = depth;
        module->loop_lead = depth < LOOP_LEAD ? depth : LOOP_LEAD;
        module->loop_start_block = module->blocks_emitted;
        module->next_tx_block = module->blocks_emitted;
        module->tx_immediate = 0;
    } else if (module->rx_state != RX_CLEARED) {
        return -2;
    }
    module->active_rx_chan = ch;
    module->samples = samples;
    module->timestamp = start_ts;
    module->next_tx_rx_ts = module->timestamp;
    module->rx_state = RX_CONFIGURED;
    return result;
}

static void receive_synth(
    struct stub_module *module, uint8_t *iq, uint32_t samples, uint8_t ch, int dropped)
{
    if ((module->active_rx_mask & (UINT32_C(1) << ch)) == 0) {
        uint32_t state = module->noise_seed[ch];
        for (uint32_t i = 0; i < samples; ++i) {
            int16_t sample[2];
            for (int c = 0; c < 2; ++c) {
                state = state * UINT32_C(1664525) + UINT32_C(1013904223);
                sample[c] = (int16_t)(((int32_t)((state >> 16) % 5u)) - 2);
            }
            memcpy(iq + i * sizeof(sample), sample, sizeof(sample));
        }
        module->noise_seed[ch] = state;
        return;
    }
    uint8_t chip = ch / module->rf_chan_num;
    const double two_pi = 6.2831853071795864769;
    double rate = (double)module->sampling_freq[chip];
    double step = two_pi * (remainder(module->tone_hz, rate) / rate);
    if (dropped) {
        module->phase[ch] = remainder(module->phase[ch] + step * samples, two_pi);
    }
    for (uint32_t i = 0; i < samples; ++i) {
        double phase = module->phase[ch] + i * step;
        int16_t sample[2] = {
            (int16_t)lround(3276.0 * cos(phase)),
            (int16_t)lround(3276.0 * sin(phase)),
        };
        memcpy(iq + i * sizeof(sample), sample, sizeof(sample));
    }
    module->phase[ch] = remainder(module->phase[ch] + step * samples, two_pi);
}

static void apply_gain(const struct stub_module *module, uint8_t *iq, size_t bytes, uint8_t ch)
{
    uint8_t chip = ch / module->rf_chan_num;
    uint8_t local_chan = ch % module->rf_chan_num;
    double scale = pow(10.0, ((double)module->gain_db[chip][local_chan] - module->path_loss_db) / 20.0);
    for (size_t i = 0; i < bytes; i += sizeof(int16_t)) {
        int16_t component;
        memcpy(&component, iq + i, sizeof(component));
        if (component != 0) {
            double scaled = component * scale;
            component = (int16_t)lround(fmin(INT16_MAX, fmax(INT16_MIN, scaled)));
            memcpy(iq + i, &component, sizeof(component));
        }
    }
}

static int32_t end_dma(struct stub_module *module, int32_t result)
{
    int status = pthread_mutex_unlock(&module->dma_lock);
    return status != 0 ? -status : result;
}

/* After the initial RX lead, return one FIFO block per receive. TX errors can
 * leave RX here with no producer, so use a single monotonic deadline. */
static int wait_for_iq(struct stub_module *module)
{
    struct timespec deadline;
    if (clock_gettime(CLOCK_MONOTONIC, &deadline) != 0) {
        return errno;
    }
    deadline.tv_nsec += 500000000L;
    deadline.tv_sec += deadline.tv_nsec / 1000000000L;
    deadline.tv_nsec %= 1000000000L;
    while (module->loop_count == 0) {
        int status = pthread_cond_clockwait(&module->iq_ready, &module->dma_lock,
                                            CLOCK_MONOTONIC, &deadline);
        if (status != 0 && (status != ETIMEDOUT || module->loop_count == 0)) {
            return status;
        }
    }
    return 0;
}

static void cyclic_rx(struct stub_module *m, uint8_t *buf, struct pcie_frame_head_rx head)
{
    for (unsigned r = 0; r < 2; ++r) {
        head.timestamp += r * m->skew;
        head.chan += r;
        memcpy(buf, &head, HEADER_BYTES);
        buf += HEADER_BYTES;
        double h[4];
        memcpy(h, m->matrix + 4*r, sizeof(h));
        if (m->apply_atten) {
            for (unsigned t = 0; t < 2; ++t) {
                double db = m->tx_atten_db[m->cyclic_mask == 12][t];
                double scale = db >= 89 ? 0 : pow(10, -(db - m->ref_atten) / 20);
                h[2*t] *= scale;
                h[2*t+1] *= scale;
            }
        }
        uint32_t *state = &m->noise_seed[head.chan];
        for (uint32_t i = 0; i < head.samples; ++i) {
            const int16_t *a = m->cyclic_iq + 2*((head.timestamp+i) % m->period);
            const int16_t *b = a + 2*m->period;
            double re = h[0]*a[0]-h[1]*a[1]+h[2]*b[0]-h[3]*b[1];
            double im = h[1]*a[0]+h[0]*a[1]+h[3]*b[0]+h[2]*b[1];
            if (m->cyclic_noise_std > 0) {
                *state = *state * UINT32_C(1664525) + UINT32_C(1013904223);
                double radius = m->cyclic_noise_std * sqrt(-2 * log((*state + 1.0) / 4294967296.0));
                *state = *state * UINT32_C(1664525) + UINT32_C(1013904223);
                double phase = 6.283185307179586 * *state / 4294967296.0;
                re += radius * cos(phase);
                im += radius * sin(phase);
            }
            int16_t iq[2] = {lround(fmin(INT16_MAX, fmax(INT16_MIN, re))),
                             lround(fmin(INT16_MAX, fmax(INT16_MIN, im)))};
            memcpy(buf + 4*i, iq, sizeof(iq));
        }
        if (m->apply_rx_gain) apply_gain(m, buf, 4*head.samples, head.chan);
        buf += 4*head.samples;
    }
}

int32_t bhsdr_recv_data_zerocopy(
    void *handle, uint32_t chan_mask, uint8_t *buf, uint32_t samples, uint64_t *timestamp)
{
    struct stub_module *module = handle;
    uint8_t ch = 0;
    if (handle == NULL || buf == NULL || timestamp == NULL ||
        !rx_channel(module, chan_mask, &ch) || (uintptr_t)buf % PAGE_ALIGN != 0) {
        return -2;
    }
    int status = pthread_mutex_lock(&module->dma_lock);
    if (status != 0) {
        return -status;
    }
    if (samples != module->samples || module->rx_state != RX_CONFIGURED ||
        !module->phase_synced || ch != module->active_rx_chan) {
        return end_dma(module, -2);
    }
    int priming = module->blocks_emitted - module->loop_start_block < module->loop_lead;
    if (module->loopback && !priming && module->loop_count == 0) {
        status = wait_for_iq(module);
        if (status != 0) {
            return end_dma(module, -status);
        }
    }
    if (module->clear_jump != 0 && module->blocks_emitted == 1) {
        module->timestamp = module->clear_jump;
    }
    int dropped = module->blocks_emitted == module->drop_at;
    if (dropped) {
        module->timestamp += samples;
        ++module->frame_num;
    }
    struct pcie_frame_head_rx header = {
        .frame_head = module->blocks_emitted == module->bad_magic_at ? 0x0000 : 0x5a5a,
        .frame_type = 1,
        .chan = ch,
        .samples = samples,
        .frame_num = module->frame_num,
        .resv = {0},
        .timestamp = module->timestamp,
    };
    if (module->blocks_emitted == module->bad_timestamp_at) {
        header.timestamp ^= UINT64_C(1) << 63;
    }
    memcpy(buf, &header, sizeof(header));
    size_t iq_bytes = samples * (size_t)4;
    if (module->cyclic_mask) {
        cyclic_rx(module, buf, header);
    } else if (!module->loopback) {
        receive_synth(module, buf + HEADER_BYTES, samples, ch, dropped);
    } else if (priming) {
        memset(buf + HEADER_BYTES, 0, iq_bytes);
    } else {
        memcpy(buf + HEADER_BYTES, module->loop_iq + module->loop_head * iq_bytes, iq_bytes);
        module->loop_head = (module->loop_head + 1) % module->loop_depth;
        --module->loop_count;
    }
    if (!module->cyclic_mask && module->apply_rx_gain) {
        apply_gain(module, buf + HEADER_BYTES, iq_bytes, ch);
    }
    *timestamp = module->timestamp;
    module->timestamp += samples;
    ++module->frame_num;
    ++module->blocks_emitted;
    return end_dma(module, (int32_t)(HEADER_BYTES + iq_bytes) * (module->cyclic_mask ? 2 : 1));
}

static int valid_tx_frame(const uint8_t *buf, uint32_t samples, uint64_t timestamp, uint8_t tx_ch)
{
    struct pcie_frame_head_tx head;
    uint32_t tail[16];
    memcpy(&head, buf, sizeof(head));
    memcpy(tail, buf + HEADER_BYTES + (size_t)samples * 4, sizeof(tail));
    const uint8_t reserved[43] = {0};
    if (head.frame_head != 0x5a5a || head.frame_type != 2 || head.chan != tx_ch ||
        head.samples != samples || head.timestamp != timestamp || head.frame_num != 0 ||
        head.ant_mode != 0 || memcmp(head.resv, reserved, sizeof(reserved)) != 0 || tail[15] != 0) {
        return 0;
    }
    for (size_t i = 0; i < 15; ++i) {
        if (tail[i] != UINT32_C(0xdeadbeaf)) {
            return 0;
        }
    }
    return 1;
}

static int32_t cyclic_tx(struct stub_module *m, uint8_t *buf, uint32_t n)
{
    unsigned chip = m->cyclic_mask == 12;
    if (!valid_sample_count(n) || n > 2457600 || m->tx_mode ||
        !m->tx_atten_set[chip][0] || !m->tx_atten_set[chip][1] ||
        m->tx_sampling_freq[chip] != m->sampling_freq[chip] ||
        m->tx_lo_freq[chip] != m->lo_freq[chip]) return -2;
    m->skew = chip ? 144 : 128;
    if (read_int_setting("RFAI_STUB_TS_SKEW_SAMPLES", 0, 4096, &m->skew)) return -2;
    const char *p = getenv("RFAI_STUB_H2X2");
    if (!p) p = "1,0,0,0,0,0,1,0";
    for (unsigned i = 0; i < 8; ++i) {
        char *end;
        m->matrix[i] = strtod(p, &end);
        if (end == p || !isfinite(m->matrix[i]) || *end != (i == 7 ? 0 : ',')) return -2;
        p = end + 1;
    }
    int16_t *iq = realloc(m->cyclic_iq, 8*n);
    if (!iq) return -1;
    m->cyclic_iq = iq;
    m->period = n;
    uint32_t tail[16] = {0};
    for (unsigned i = 0; i < 15; ++i) tail[i] = 0xdeadbeaf;
    size_t stride = HEADER_BYTES + 4*n + TAIL_BYTES;
    for (unsigned r = 0; r < 2; ++r) {
        struct pcie_frame_head_tx head = {.frame_head=0x5a5a, .frame_type=2,
            .chan=2*chip+r, .samples=n, .ant_mode=4};
        memcpy(buf, &head, HEADER_BYTES);
        memcpy(iq + 2*n*r, buf + HEADER_BYTES, 4*n);
        memcpy(buf + HEADER_BYTES + 4*n, tail, TAIL_BYTES);
        buf += stride;
    }
    if (m->inject_timeout) {
        ++m->tx_timeout_count[chip][0];
        ++m->tx_timeout_count[chip][1];
        m->inject_timeout = 0;
    }
    return 2*stride;
}

int32_t bhsdr_send_data_zerocopy(
    void *handle, uint32_t chan_mask, uint8_t *buf, uint32_t samples, uint64_t timestamp)
{
    struct stub_module *module = handle;
    uint8_t tx_ch;
    if (module && module->cyclic_mask) {
        if (!buf || (uintptr_t)buf % PAGE_ALIGN || chan_mask != module->cyclic_mask || timestamp)
            return -2;
        return cyclic_tx(module, buf, samples);
    }
    if (handle == NULL || buf == NULL || !single_channel(module, chan_mask, &tx_ch) ||
        (uintptr_t)buf % PAGE_ALIGN != 0) {
        return -2;
    }
    if (module->tx_delay_ms != 0) {
        /* Delay outside dma_lock so tests can fill the application's RX queue. */
        struct timespec delay = {.tv_nsec = module->tx_delay_ms * 1000000L};
        while (nanosleep(&delay, &delay) != 0) {
            if (errno != EINTR) {
                return -errno;
            }
        }
    }
    int status = pthread_mutex_lock(&module->dma_lock);
    if (status != 0) {
        return -status;
    }
    int32_t result = -2;
    uint8_t tx_chip = tx_ch / module->rf_chan_num;
    uint8_t tx_local = tx_ch % module->rf_chan_num;
    uint8_t rx_chip = module->active_rx_chan / module->rf_chan_num;
    if (!module->tx_atten_set[tx_chip][tx_local] ||
        module->tx_sampling_freq[tx_chip] != module->sampling_freq[rx_chip] ||
        module->tx_lo_freq[tx_chip] != module->lo_freq[rx_chip]) {
        return end_dma(module, -2);
    }
    uint64_t stamp = module->next_tx_rx_ts;
    if (module->next_tx_block == module->drop_at) {
        stamp += samples;
    }
    uint64_t earliest = stamp + samples;
    /* Match the originating RX block even when later RX blocks already exist. */
    int first = module->next_tx_block == module->loop_start_block;
    int rx_ready = timestamp == 0 || module->next_tx_block < module->blocks_emitted;
    int ts_ok = 0;
    if (timestamp == 0) {
        ts_ok = first || module->tx_immediate;
    } else if (!module->require_tx_immediate && earliest >= stamp && timestamp >= earliest) {
        ts_ok = first || (!module->tx_immediate && timestamp - earliest == module->send_delay);
    }
    if (module->loopback && module->rx_state == RX_CONFIGURED && samples == module->samples &&
        module->loop_count < module->loop_depth && rx_ready && ts_ok) {
        size_t iq_bytes = samples * (size_t)4;
        const struct pcie_frame_head_tx head = {
            .frame_head = 0x5a5a, .frame_type = 2, .chan = tx_ch, .samples = samples,
            .timestamp = timestamp, .frame_num = 0, .ant_mode = 0, .resv = {0},
        };
        uint32_t tail[16] = {0};
        for (size_t i = 0; i < 15; ++i) {
            tail[i] = UINT32_C(0xdeadbeaf);
        }
        memcpy(buf, &head, sizeof(head));
        memcpy(buf + HEADER_BYTES + iq_bytes, tail, sizeof(tail));
        if (valid_tx_frame(buf, samples, timestamp, tx_ch)) {
            size_t slot = (module->loop_head + module->loop_count) % module->loop_depth;
            memcpy(module->loop_iq + slot * iq_bytes, buf + HEADER_BYTES, iq_bytes);
            ++module->loop_count;
            module->tx_immediate = (timestamp == 0);
            if (!module->tx_immediate) {
                module->send_delay = timestamp - earliest;
            }
            module->next_tx_rx_ts = earliest;
            ++module->next_tx_block;
            if (module->inject_timeout) {
                ++module->tx_timeout_count[tx_chip][tx_local];
                module->inject_timeout = 0;
            }
            status = pthread_cond_signal(&module->iq_ready);
            result = status != 0 ? -status : (int32_t)(HEADER_BYTES + iq_bytes + TAIL_BYTES);
        }
    }
    return end_dma(module, result);
}

int32_t bhsdr_read_timestamp(void *handle, uint64_t *timestamp)
{
    const struct stub_module *module = handle;
    *timestamp = module->timestamp;
    return 0;
}
