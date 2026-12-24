#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VOCAB_SIZE 384
#define WIDTH      128
#define PERIOD     128
#define HEADS      2
#define LAYERS     2
#define HALF_WIDTH (WIDTH / 2)

/* UTF-8 vocabulary string matching MODEL_METADATA.page */
static const char *MODEL_PAGE =
    "~＊。我你愛\n"
    "來，的也年一了唱月還 ？花兒聽是夢嗎得在知妳春聲呀如不時歌見歲記忘有問誰名說裏字生君明今青又給日候白人都風千去早初相想昨麼天她道衣輕開晚這要那心多好等影何過歸呢音答會！每點回們夜上亦枝到雨真可落長啊再喚就盈著願玉未暖之冬梨為沒起與樣樂前中聞姊間久遠已秋曾葉頭同幾妹吧十個此髮買像喜老女識故絲及水裡雪光娘思寫更留下家很以歡疼只後紅流看新朵似念成兩手盡萬無若少猶小而吹離兮望世雲寸汝啦句親走能尋身空最吾星第從叫燈總處別隨耳戲金哪百三餘亮戀當深信霜學美意穿遲待讓螢夕舟自里朝酒冷山所共二醉次飛原做然太邊微於返貓清怎越色四滿照謝片完寒憶賣甚出許夏入欲塵杯者曲子依笑情詩荷弦桃才經將舊香侯教七淚戴響宵言窗頁蝶華至漢潮寂永藍寄鈴夠期醒珠樹什童告價路煙草他直碎慢方睡重嘛換訴地復怕行分帶和懷刻黃喊姐皆木橋搬盞門把住袖火面終魂昔繡江輪遍逢半覺雙呼滴話敢眼幸季先午琴紙吻債";

typedef struct {
    float descriptors[WIDTH * VOCAB_SIZE];
    float bias[PERIOD * VOCAB_SIZE];
    float position[HEADS + 1][WIDTH * WIDTH];
    float input_word[WIDTH * VOCAB_SIZE];
    float input_meaning[WIDTH * WIDTH];
    float output_word[WIDTH * VOCAB_SIZE];
    float output_meaning[WIDTH * WIDTH];
    struct {
        float first[WIDTH * WIDTH];
        float second[WIDTH * WIDTH];
        struct {
            float q[WIDTH * WIDTH];
            float k[WIDTH * WIDTH];
            float v[WIDTH * WIDTH];
            float o[WIDTH * WIDTH];
        } heads[HEADS];
    } layers[LAYERS];
    float pointer_q[WIDTH * WIDTH];
    float pointer_k[WIDTH * WIDTH];
} __attribute__((packed)) DaughterWeights;

typedef struct {
    int word;
    float head_k[LAYERS][HEADS][WIDTH];
    float head_carry[LAYERS][HEADS][HALF_WIDTH];
    float head_v[LAYERS][HEADS][WIDTH];
    float ptr_k[WIDTH];
    float ptr_carry[HALF_WIDTH];
} MemoryNote;

typedef struct {
    MemoryNote notes[PERIOD];
    int len;
    float last_log_probs[VOCAB_SIZE];
    int has_log_probs;
} Context;

typedef struct {
    uint32_t state;
} SeededRng;

typedef struct {
    DaughterWeights *weights;
    uint32_t vocab_codepoints[VOCAB_SIZE];
    int vocab_count;
    float input_emb[VOCAB_SIZE][WIDTH];
    float output_emb[VOCAB_SIZE][WIDTH];
} DaughterModel;

/* Decode UTF-8 into codepoints (matches JS Array.from(page) for BMP/astral chars). */
static int decode_utf8_vocab(const char *s, uint32_t *out, int max_count) {
    const unsigned char *p = (const unsigned char *)s;
    int count = 0;
    while (*p && count < max_count) {
        uint32_t cp = 0;
        if (p[0] < 0x80) {
            cp = p[0];
            p += 1;
        } else if ((p[0] & 0xE0) == 0xC0 && (p[1] & 0xC0) == 0x80) {
            cp = ((p[0] & 0x1F) << 6) | (p[1] & 0x3F);
            p += 2;
        } else if ((p[0] & 0xF0) == 0xE0 && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80) {
            cp = ((p[0] & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F);
            p += 3;
        } else if ((p[0] & 0xF8) == 0xF0 && (p[1] & 0xC0) == 0x80 &&
                   (p[2] & 0xC0) == 0x80 && (p[3] & 0xC0) == 0x80) {
            cp = ((p[0] & 0x07) << 18) | ((p[1] & 0x3F) << 12) |
                 ((p[2] & 0x3F) << 6) | (p[3] & 0x3F);
            p += 4;
        } else {
            cp = p[0];
            p += 1;
        }
        out[count++] = cp;
    }
    return count;
}

static size_t encode_utf8_cp(uint32_t cp, char out[5]) {
    if (cp < 0x80) {
        out[0] = (char)cp;
        out[1] = '\0';
        return 1;
    }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        out[2] = '\0';
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        out[3] = '\0';
        return 3;
    }
    out[0] = (char)(0xF0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (char)(0x80 | (cp & 0x3F));
    out[4] = '\0';
    return 4;
}

static int find_token_id(const DaughterModel *m, uint32_t cp) {
    for (int i = 0; i < m->vocab_count; i++) {
        if (m->vocab_codepoints[i] == cp) return i;
    }
    return 1; /* unknown token fallback */
}

static double rng_next(SeededRng *rng) {
    rng->state = (rng->state + 0x6d2b79f5u) & 0xFFFFFFFFu;
    uint32_t s = rng->state;
    uint32_t t1 = s ^ (s >> 15);
    uint32_t z = (uint32_t)((uint64_t)t1 * (1u | s));
    uint32_t t2 = z ^ (z >> 7);
    z ^= z + (uint32_t)((uint64_t)t2 * (61u | z));
    return (double)((z ^ (z >> 14)) & 0xFFFFFFFFu) / 4294967296.0;
}

static void mat_vec(const float *mat, const float *vec, float *out, int dim) {
    size_t cursor = 0;
    for (int row = 0; row < dim; row++) {
        double sum = 0.0;
        for (int col = 0; col < dim; col++) {
            sum += (double)vec[col] * (double)mat[cursor++];
        }
        out[row] = (float)sum;
    }
}

static void rms_norm(const float *in, float *out, int dim) {
    double sum_sq = 0.0;
    for (int i = 0; i < dim; i++) sum_sq += (double)in[i] * (double)in[i];
    double inv_norm = 1.0 / sqrt(sum_sq / (double)dim + 1e-6);
    for (int i = 0; i < dim; i++) out[i] = (float)((double)in[i] * inv_norm);
}

static void softmax_inplace(float *scores, int n) {
    float max_s = scores[0];
    for (int i = 1; i < n; i++) {
        if (scores[i] > max_s) max_s = scores[i];
    }
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        scores[i] = expf(scores[i] - max_s);
        sum += (double)scores[i];
    }
    double inv_sum = 1.0 / sum;
    for (int i = 0; i < n; i++) scores[i] = (float)((double)scores[i] * inv_sum);
}

static void extract_col(const float *table, int token_id, float *out) {
    for (int i = 0; i < WIDTH; i++) {
        out[i] = table[(size_t)i * VOCAB_SIZE + (size_t)token_id];
    }
}

static void build_embeddings(const float *word_table, const float *meaning_mat,
                             const float *descriptors, float out[VOCAB_SIZE][WIDTH]) {
    float desc[WIDTH], mapped[WIDTH];
    for (int t = 0; t < VOCAB_SIZE; t++) {
        extract_col(word_table, t, out[t]);
        extract_col(descriptors, t, desc);
        mat_vec(meaning_mat, desc, mapped, WIDTH);
        for (int i = 0; i < WIDTH; i++) out[t][i] += mapped[i];
    }
}

static int load_weights_bin(const char *path, DaughterWeights *out_weights) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        perror("fopen weights.bin");
        return -1;
    }

    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return -1;
    }
    long file_size = ftell(fp);
    rewind(fp);

    size_t expected = sizeof(DaughterWeights);
    if (file_size < 0 || (size_t)file_size < expected) {
        fprintf(stderr, "weights.bin too small: got %ld bytes, need at least %zu bytes\n",
                file_size, expected);
        fclose(fp);
        return -1;
    }

    size_t read_bytes = fread(out_weights, 1, expected, fp);
    fclose(fp);
    if (read_bytes != expected) {
        fprintf(stderr, "short read on weights.bin: %zu / %zu bytes\n", read_bytes, expected);
        return -1;
    }
    return 0;
}

static int model_init(DaughterModel *m, const char *weights_path) {
    memset(m, 0, sizeof(*m));
    m->weights = (DaughterWeights *)calloc(1, sizeof(DaughterWeights));
    if (!m->weights) return -1;

    if (load_weights_bin(weights_path, m->weights) != 0) {
        free(m->weights);
        m->weights = NULL;
        return -1;
    }

    m->vocab_count = decode_utf8_vocab(MODEL_PAGE, m->vocab_codepoints, VOCAB_SIZE);
    build_embeddings(m->weights->input_word, m->weights->input_meaning,
                     m->weights->descriptors, m->input_emb);
    build_embeddings(m->weights->output_word, m->weights->output_meaning,
                     m->weights->descriptors, m->output_emb);
    return 0;
}

static void model_free(DaughterModel *m) {
    free(m->weights);
    m->weights = NULL;
}

static void forward_step(const DaughterModel *m, Context *ctx, int token_id) {
    int now = ctx->len;
    MemoryNote *note = &ctx->notes[now];
    memset(note, 0, sizeof(*note));
    note->word = token_id;
    ctx->len++;

    float x[WIDTH];
    memcpy(x, m->input_emb[token_id], sizeof(x));

    const double inv_sqrt_w = 1.0 / sqrt((double)WIDTH);

    for (int l = 0; l < LAYERS; l++) {
        float attn_in[WIDTH];
        rms_norm(x, attn_in, WIDTH);

        for (int h = 0; h < HEADS; h++) {
            const float *q_mat = m->weights->layers[l].heads[h].q;
            const float *k_mat = m->weights->layers[l].heads[h].k;
            const float *v_mat = m->weights->layers[l].heads[h].v;
            const float *o_mat = m->weights->layers[l].heads[h].o;
            const float *pos_bias = m->weights->position[h];

            float q[WIDTH], k_raw[WIDTH];
            mat_vec(q_mat, attn_in, q, WIDTH);
            mat_vec(k_mat, attn_in, k_raw, WIDTH);

            memcpy(note->head_carry[l][h], k_raw, sizeof(float) * HALF_WIDTH);
            if (now > 0) {
                memcpy(k_raw, ctx->notes[now - 1].head_carry[l][h], sizeof(float) * HALF_WIDTH);
            } else {
                memset(k_raw, 0, sizeof(float) * HALF_WIDTH);
            }
            memcpy(note->head_k[l][h], k_raw, sizeof(float) * WIDTH);

            float scores[PERIOD];
            for (int t = 0; t <= now; t++) {
                double dot = 0.0;
                const float *kt = ctx->notes[t].head_k[l][h];
                for (int i = 0; i < WIDTH; i++) dot += (double)q[i] * (double)kt[i];
                scores[t] = (float)(dot * inv_sqrt_w + (double)pos_bias[now * PERIOD + t]);
            }
            softmax_inplace(scores, now + 1);

            mat_vec(v_mat, attn_in, note->head_v[l][h], WIDTH);

            float agg[WIDTH] = {0};
            for (int t = 0; t <= now; t++) {
                float w = scores[t];
                const float *vt = ctx->notes[t].head_v[l][h];
                for (int i = 0; i < WIDTH; i++) agg[i] += vt[i] * w;
            }

            float head_out[WIDTH];
            mat_vec(o_mat, agg, head_out, WIDTH);
            for (int i = 0; i < WIDTH; i++) x[i] += head_out[i];
        }

        float ff_in[WIDTH], hidden[WIDTH], ff_out[WIDTH];
        rms_norm(x, ff_in, WIDTH);
        mat_vec(m->weights->layers[l].first, ff_in, hidden, WIDTH);
        for (int i = 0; i < WIDTH; i++) {
            if (hidden[i] < 0.0f) hidden[i] = 0.0f;
        }
        mat_vec(m->weights->layers[l].second, hidden, ff_out, WIDTH);
        for (int i = 0; i < WIDTH; i++) x[i] += ff_out[i];
    }

    float normed[WIDTH];
    rms_norm(x, normed, WIDTH);

    float mixture[VOCAB_SIZE + PERIOD];
    size_t bias_off = (size_t)now * VOCAB_SIZE;
    for (int i = 0; i < VOCAB_SIZE; i++) {
        double dot = 0.0;
        const float *row = m->output_emb[i];
        for (int d = 0; d < WIDTH; d++) dot += (double)row[d] * (double)normed[d];
        mixture[i] = (float)(dot + (double)m->weights->bias[bias_off + i]);
    }

    /* Pointer attention head (position index == HEADS) */
    float pq[WIDTH], pk_raw[WIDTH];
    mat_vec(m->weights->pointer_q, normed, pq, WIDTH);
    mat_vec(m->weights->pointer_k, normed, pk_raw, WIDTH);
    memcpy(note->ptr_carry, pk_raw, sizeof(float) * HALF_WIDTH);
    if (now > 0) {
        memcpy(pk_raw, ctx->notes[now - 1].ptr_carry, sizeof(float) * HALF_WIDTH);
    } else {
        memset(pk_raw, 0, sizeof(float) * HALF_WIDTH);
    }
    memcpy(note->ptr_k, pk_raw, sizeof(float) * WIDTH);

    const float *ptr_pos = m->weights->position[HEADS];
    for (int t = 0; t <= now; t++) {
        double dot = 0.0;
        const float *kt = ctx->notes[t].ptr_k;
        for (int d = 0; d < WIDTH; d++) dot += (double)pq[d] * (double)kt[d];
        mixture[VOCAB_SIZE + t] = (float)(dot * inv_sqrt_w + (double)ptr_pos[now * PERIOD + t]);
    }

    softmax_inplace(mixture, VOCAB_SIZE + now + 1);

    float probs[VOCAB_SIZE];
    memcpy(probs, mixture, sizeof(probs));
    for (int t = 0; t <= now; t++) {
        probs[ctx->notes[t].word] += mixture[VOCAB_SIZE + t];
    }
    for (int i = 0; i < VOCAB_SIZE; i++) {
        ctx->last_log_probs[i] = logf(probs[i] > 1e-30f ? probs[i] : 1e-30f);
    }
    ctx->has_log_probs = 1;
}

static void context_write_codepoint(const DaughterModel *m, Context *ctx, uint32_t cp) {
    if (ctx->len == PERIOD) {
        int half = PERIOD / 2;
        int tail_words[PERIOD / 2];
        for (int i = 0; i < half; i++) tail_words[i] = ctx->notes[half + i].word;
        ctx->len = 0;
        for (int i = 0; i < half; i++) forward_step(m, ctx, tail_words[i]);
    }
    int tid = find_token_id(m, cp);
    forward_step(m, ctx, tid);
}

static void context_write_utf8(const DaughterModel *m, Context *ctx, const char *text) {
    uint32_t cps[4096];
    int n = decode_utf8_vocab(text, cps, 4096);
    for (int i = 0; i < n; i++) {
        context_write_codepoint(m, ctx, cps[i]);
    }
}

static int sample_token(const float *log_probs, double temperature, SeededRng *rng) {
    double adjusted[VOCAB_SIZE];
    double max_lp = -INFINITY;
    int max_idx = 0;

    for (int i = 0; i < VOCAB_SIZE; i++) {
        adjusted[i] = (i == 1) ? -INFINITY : (double)log_probs[i];
        if (adjusted[i] > max_lp) {
            max_lp = adjusted[i];
            max_idx = i;
        }
    }

    double weights[VOCAB_SIZE];
    double sum = 0.0;
    for (int i = 0; i < VOCAB_SIZE; i++) {
        if (!isfinite(adjusted[i])) {
            weights[i] = 0.0;
        } else {
            weights[i] = exp((adjusted[i] - max_lp) / temperature);
            sum += weights[i];
        }
    }

    double draw = rng_next(rng) * sum;
    for (int i = 0; i < VOCAB_SIZE; i++) {
        draw -= weights[i];
        if (draw < 0.0) return i;
    }
    return max_idx;
}

int main(int argc, char **argv) {
    const char *weights_path = (argc > 1) ? argv[1] : "weights.bin";
    const char *prompt = (argc > 2) ? argv[2] : "春";
    int length = (argc > 3) ? atoi(argv[3]) : 80;
    double temperature = (argc > 4) ? atof(argv[4]) : 0.85;
    uint32_t seed = (argc > 5) ? (uint32_t)strtoul(argv[5], NULL, 0) : 1u;

    DaughterModel model;
    if (model_init(&model, weights_path) != 0) {
        return 1;
    }

    Context ctx;
    memset(&ctx, 0, sizeof(ctx));
    context_write_utf8(&model, &ctx, prompt);

    SeededRng rng = { seed };
    printf("%s", prompt);

    for (int step = 0; step < length; step++) {
        int tok = sample_token(ctx.last_log_probs, temperature, &rng);
        char utf8[5];
        encode_utf8_cp(model.vocab_codepoints[tok], utf8);
        printf("%s", utf8);
        fflush(stdout);

        if (step + 1 < length) {
            context_write_codepoint(&model, &ctx, model.vocab_codepoints[tok]);
        }
    }
    printf("\n");

    model_free(&model);
    return 0;
}
