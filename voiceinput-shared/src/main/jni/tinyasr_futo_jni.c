// JNI bridge between FUTO Keyboard voiceinput-shared and tinyasr 10.x (C API).
#define _GNU_SOURCE
#include <jni.h>
#include <android/log.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "tinyasr.h"

static double mono_clock(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec + (double) t.tv_nsec / 1e9;
}

typedef struct {
    tinyasr_session *s;
    float gain;
} futo_stream_session;

#define TAG "FutoTinyASR"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

static char g_err[512];

#define MAX_THREADS 4
static cpu_set_t g_pin;
static int g_pin_cores, g_all_cores, g_threads = 1, g_cores_ready = 0;

static void read_cores(void) {
    int cap[CPU_SETSIZE], n = 0, max = 0;
    g_pin_cores = 0;
    CPU_ZERO(&g_pin);
    for (; n < CPU_SETSIZE; n++) {
        char path[64];
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpu_capacity", n);
        FILE *f = fopen(path, "r");
        if (f == NULL) break;
        if (fscanf(f, "%d", &cap[n]) != 1) cap[n] = 0;
        fclose(f);
        if (cap[n] > max) max = cap[n];
    }
    g_all_cores = n;
    if (max <= 0) {
        long online = sysconf(_SC_NPROCESSORS_ONLN);
        if (online > 1) g_threads = online < MAX_THREADS ? (int) online : MAX_THREADS;
        return;
    }
    int big = 0;
    for (int i = 0; i < n; i++) if (cap[i] * 10 >= max * 9) big++;
    const int pct = big >= 2 ? 9 : 6;
    for (int i = 0; i < n; i++) {
        if (cap[i] * 10 >= max * pct) {
            CPU_SET(i, &g_pin);
            g_pin_cores++;
        }
    }
    g_threads = g_pin_cores < MAX_THREADS ? g_pin_cores : MAX_THREADS;
    if (g_threads < 1) g_threads = 1;
}

static void ensure_cores(void) {
    if (!g_cores_ready) { read_cores(); g_cores_ready = 1; }
}

static jstring to_jstring(JNIEnv *env, const char *s) {
    if (s == NULL) return (*env)->NewStringUTF(env, "");
    const size_t slen = strlen(s);
    char *buf = (char *) malloc(slen + 1);
    if (buf == NULL) return (*env)->NewStringUTF(env, "");
    size_t o = 0;
    for (size_t i = 0; i < slen;) {
        const unsigned char c = (unsigned char) s[i];
        if (c < 0x80) { buf[o++] = (char) c; i++; continue; }
        int need = (c >= 0xFC) ? 6 : (c >= 0xF8) ? 5 : (c >= 0xF0) ? 4 : (c >= 0xE0) ? 3 : (c >= 0xC0) ? 2 : 0;
        if (need == 0 || need > 3) { buf[o++] = '?'; i++; continue; }
        int ok = 1;
        if (need + i > slen) ok = 0;
        else for (int j = 1; j < need; j++) if ((s[i + j] & 0xC0) != 0x80) { ok = 0; break; }
        if (!ok) { buf[o++] = '?'; i++; continue; }
        memcpy(buf + o, s + i, (size_t) need);
        o += (size_t) need;
        i += (size_t) need;
    }
    buf[o] = 0;
    jstring out = (*env)->NewStringUTF(env, buf);
    free(buf);
    return out;
}

static const char *utf(JNIEnv *env, jstring s) {
    return s == NULL ? NULL : (*env)->GetStringUTFChars(env, s, NULL);
}
static void unutf(JNIEnv *env, jstring s, const char *p) {
    if (s != NULL && p != NULL) (*env)->ReleaseStringUTFChars(env, s, p);
}

static void collect_text(const char *json, char *buf, size_t cap) {
    const char *p = json;
    while ((p = strstr(p, "\"text\":\"")) != NULL) {
        p += 8;
        size_t len = 0;
        while (p[len] != '"' && p[len] != 0) {
            if (p[len] == '\\' && p[len + 1] != 0) len += 2;
            else len++;
        }
        const size_t used = strlen(buf);
        if (used + len + 2 >= cap) break;
        if (used > 0) buf[used] = ' ';
        size_t dst = used + (used > 0 ? 1 : 0);
        for (size_t i = 0; i < len; i++) {
            if (p[i] == '\\' && i + 1 < len) {
                i++;
                if (p[i] == 'n') buf[dst++] = '\n';
                else buf[dst++] = p[i];
            } else {
                buf[dst++] = p[i];
            }
        }
        buf[dst] = 0;
        p += len;
    }
}

JNIEXPORT jlong JNICALL
Java_org_futo_voiceinput_shared_tinyasr_TinyAsrEngine_nativeLoad(
        JNIEnv *env, jclass c, jstring asr, jstring vad, jstring para) {
    (void) c;
    const char *a = utf(env, asr), *v = utf(env, vad), *p = utf(env, para);
    g_err[0] = 0;
    tinyasr_models *m = tinyasr_load_file(a, v, g_err, sizeof g_err);
    if (m != NULL) {
        ensure_cores();
        tinyasr_set_threads(m, (uint32_t) g_threads);
        if (p != NULL && !tinyasr_set_para_file(m, p, g_err, sizeof g_err)) {
            LOGE("tinyasr_set_para_file: %s", g_err);
            tinyasr_free(m);
            m = NULL;
        }
        if (m != NULL) {
            LOGI("tinyasr %u loaded: %u langs, %d threads on %d/%d cores",
                 (unsigned) tinyasr_version(), (unsigned) tinyasr_lang_count(m),
                 g_threads, g_pin_cores, g_all_cores);
        }
    } else {
        LOGE("tinyasr_load_file: %s", g_err);
    }
    unutf(env, asr, a);
    unutf(env, vad, v);
    unutf(env, para, p);
    return (jlong) (intptr_t) m;
}

JNIEXPORT void JNICALL
Java_org_futo_voiceinput_shared_tinyasr_TinyAsrEngine_nativeFree(JNIEnv *env, jclass c, jlong m) {
    (void) env; (void) c;
    if (m != 0) tinyasr_free((tinyasr_models *) (intptr_t) m);
}

JNIEXPORT jlong JNICALL
Java_org_futo_voiceinput_shared_tinyasr_TinyAsrEngine_nativeNewCancelFlag(JNIEnv *env, jclass c) {
    (void) env; (void) c;
    volatile int *flag = (volatile int *) calloc(1, sizeof(int));
    return (jlong) (intptr_t) flag;
}

JNIEXPORT void JNICALL
Java_org_futo_voiceinput_shared_tinyasr_TinyAsrEngine_nativeSetCancelFlag(JNIEnv *env, jclass c, jlong ptr) {
    (void) env; (void) c;
    if (ptr != 0) *(volatile int *) (intptr_t) ptr = 1;
}

JNIEXPORT void JNICALL
Java_org_futo_voiceinput_shared_tinyasr_TinyAsrEngine_nativeFreeCancelFlag(JNIEnv *env, jclass c, jlong ptr) {
    (void) env; (void) c;
    if (ptr != 0) free((void *) (intptr_t) ptr);
}

JNIEXPORT jstring JNICALL
Java_org_futo_voiceinput_shared_tinyasr_TinyAsrEngine_nativeInfer(
        JNIEnv *env, jclass c, jlong m, jfloatArray samples, jstring lang, jint beam, jlong cancelPtr) {
    (void) c;
    if (m == 0 || samples == NULL) return (*env)->NewStringUTF(env, "");
    const jsize n = (*env)->GetArrayLength(env, samples);
    if (n <= 0) return (*env)->NewStringUTF(env, "");

    ensure_cores();
    if (g_pin_cores > 0 && g_pin_cores < g_all_cores) sched_setaffinity(0, sizeof g_pin, &g_pin);

    float *buf = (float *) malloc((size_t) n * sizeof(float));
    if (buf == NULL) return (*env)->NewStringUTF(env, "");
    (*env)->GetFloatArrayRegion(env, samples, 0, n, buf);

    // Software AGC in 100 ms blocks so quiet device mics still reach TinyASR cleanly.
    float gain = 1.0f;
    for (jsize off = 0; off < n; off += 1600) {
        const jsize take = (n - off < 1600) ? (n - off) : 1600;
        float mx = 0.0f;
        for (jsize i = 0; i < take; i++) {
            float a = buf[off + i] < 0.0f ? -buf[off + i] : buf[off + i];
            if (a > mx) mx = a;
        }
        if (mx > 0.002f) {
            float target = 0.45f / mx;
            if (target > 16.0f) target = 16.0f;
            gain = gain * 0.6f + target * 0.4f;
            if (gain < 1.0f) gain = 1.0f;
            if (gain > 16.0f) gain = 16.0f;
            for (jsize i = 0; i < take; i++) buf[off + i] *= gain;
        }
    }

    const char *l = utf(env, lang);
    char err[512] = {0};
    tinyasr_file *fx = tinyasr_file_new((const tinyasr_models *) (intptr_t) m, l ? l : "en",
                                        (uint32_t) beam, err, sizeof err);
    unutf(env, lang, l);
    if (fx == NULL) {
        LOGE("tinyasr_file_new: %s", err);
        free(buf);
        return (*env)->NewStringUTF(env, "");
    }

    volatile int *cancel_flag = (volatile int *) (intptr_t) cancelPtr;
    char text[16384];
    text[0] = 0;
    const size_t step = 16000;
    int cancelled = 0;
    for (size_t i = 0; i < (size_t) n; i += step) {
        if (cancel_flag != NULL && *cancel_flag) { cancelled = 1; break; }
        const size_t take = ((size_t) n - i < step) ? ((size_t) n - i) : step;
        tinyasr_file_push(fx, buf + i, take);
        const char *piece;
        while ((piece = tinyasr_file_next(fx)) != NULL) collect_text(piece, text, sizeof text);
    }
    if (!cancelled) {
        tinyasr_file_finish(fx);
        const char *piece;
        while ((piece = tinyasr_file_next(fx)) != NULL) collect_text(piece, text, sizeof text);
    }
    tinyasr_file_free(fx);
    free(buf);

    if (cancelled) {
        LOGI("tinyasr cancelled");
        return (*env)->NewStringUTF(env, "<>CANCELLED<>");
    }
    LOGI("tinyasr text(%zu): %s", strlen(text), text);
    return to_jstring(env, text);
}

JNIEXPORT jlong JNICALL
Java_org_futo_voiceinput_shared_tinyasr_TinyAsrEngine_nativeSessionNew(
        JNIEnv *env, jclass c, jlong m, jstring lang, jint beam) {
    (void) c;
    if (m == 0) return 0;
    const char *l = utf(env, lang);
    char err[512] = {0};
    tinyasr_session *s = tinyasr_session_new((const tinyasr_models *) (intptr_t) m, l ? l : "en",
                                             mono_clock, (uint32_t) beam, 1, err, sizeof err);
    unutf(env, lang, l);
    if (s == NULL) {
        LOGE("tinyasr_session_new: %s", err);
        return 0;
    }
    futo_stream_session *st = (futo_stream_session *) calloc(1, sizeof(futo_stream_session));
    if (st == NULL) {
        tinyasr_session_free(s);
        return 0;
    }
    st->s = s;
    st->gain = 1.0f;
    return (jlong) (intptr_t) st;
}

JNIEXPORT jstring JNICALL
Java_org_futo_voiceinput_shared_tinyasr_TinyAsrEngine_nativeSessionPush(
        JNIEnv *env, jclass c, jlong handle, jfloatArray samples) {
    (void) c;
    futo_stream_session *st = (futo_stream_session *) (intptr_t) handle;
    if (st == NULL || st->s == NULL || samples == NULL) return (*env)->NewStringUTF(env, "[]");
    const jsize n = (*env)->GetArrayLength(env, samples);
    if (n <= 0) return (*env)->NewStringUTF(env, "[]");

    ensure_cores();
    if (g_pin_cores > 0 && g_pin_cores < g_all_cores) sched_setaffinity(0, sizeof g_pin, &g_pin);

    float stack_buf[1600];
    float *buf = (n <= 1600) ? stack_buf : (float *) malloc((size_t) n * sizeof(float));
    if (buf == NULL) return (*env)->NewStringUTF(env, "[]");
    (*env)->GetFloatArrayRegion(env, samples, 0, n, buf);

    float mx = 0.0f;
    for (jsize i = 0; i < n; i++) {
        float a = buf[i] < 0.0f ? -buf[i] : buf[i];
        if (a > mx) mx = a;
    }
    if (mx > 0.002f) {
        float target = 0.45f / mx;
        if (target > 16.0f) target = 16.0f;
        st->gain = st->gain * 0.6f + target * 0.4f;
        if (st->gain < 1.0f) st->gain = 1.0f;
        if (st->gain > 16.0f) st->gain = 16.0f;
        for (jsize i = 0; i < n; i++) buf[i] *= st->gain;
    }

    const char *ev = tinyasr_session_push(st->s, buf, (size_t) n);
    if (buf != stack_buf) free(buf);
    return to_jstring(env, ev ? ev : "[]");
}

JNIEXPORT jstring JNICALL
Java_org_futo_voiceinput_shared_tinyasr_TinyAsrEngine_nativeSessionFinish(
        JNIEnv *env, jclass c, jlong handle) {
    (void) c;
    futo_stream_session *st = (futo_stream_session *) (intptr_t) handle;
    if (st == NULL || st->s == NULL) return (*env)->NewStringUTF(env, "[]");
    ensure_cores();
    if (g_pin_cores > 0 && g_pin_cores < g_all_cores) sched_setaffinity(0, sizeof g_pin, &g_pin);
    const char *ev = tinyasr_session_finish(st->s);
    return to_jstring(env, ev ? ev : "[]");
}

JNIEXPORT void JNICALL
Java_org_futo_voiceinput_shared_tinyasr_TinyAsrEngine_nativeSessionFree(
        JNIEnv *env, jclass c, jlong handle) {
    (void) env; (void) c;
    futo_stream_session *st = (futo_stream_session *) (intptr_t) handle;
    if (st != NULL) {
        if (st->s != NULL) tinyasr_session_free(st->s);
        free(st);
    }
}
