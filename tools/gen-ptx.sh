#!/usr/bin/env bash
# Regenerates the embedded PTX images for crates/octallm-engine/src/cuda/kernels/.
#
# Usage: tools/gen-ptx.sh /path/to/libnvrtc.so.12 [extra nvrtc lib paths...]
#
# A libnvrtc is available e.g. from `pip install nvidia-cuda-nvrtc-cu12`
# (nvidia/cuda_nvrtc/lib/libnvrtc.so.12). No full CUDA toolkit is required.
set -euo pipefail

LIB="${1:?usage: gen-ptx.sh <libnvrtc.so> [more libs...]}"
shift || true
LIBS=("$LIB" "$@")

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/crates/octallm-engine/src/cuda/kernels/all.cu"
OUT="$ROOT/crates/octallm-engine/src/cuda/kernels"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

cat > "$TMP/gen_ptx.c" <<'CCODE'
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
typedef void* Prog;
typedef int (*fn_create)(Prog*, const char*, const char*, int, const char**, const char**);
typedef int (*fn_compile)(Prog, int, const char**);
typedef int (*fn_gsize)(Prog, size_t*);
typedef int (*fn_get)(Prog, char*);
typedef int (*fn_destroy)(Prog*);
static char *read_file(const char *p) {
    FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *buf = malloc(n + 1); if (fread(buf, 1, n, f) != (size_t)n) exit(1);
    buf[n] = 0; fclose(f); return buf;
}
int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage: gen_ptx <lib> <src> <out> <major> <minor>\n"); return 1; }
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    fn_create create = (fn_create)dlsym(lib, "nvrtcCreateProgram");
    fn_compile compile = (fn_compile)dlsym(lib, "nvrtcCompileProgram");
    fn_gsize gsize = (fn_gsize)dlsym(lib, "nvrtcGetPTXSize");
    fn_gsize lsize = (fn_gsize)dlsym(lib, "nvrtcGetProgramLogSize");
    fn_get get = (fn_get)dlsym(lib, "nvrtcGetPTX");
    fn_get getlog = (fn_get)dlsym(lib, "nvrtcGetProgramLog");
    fn_destroy destroy = (fn_destroy)dlsym(lib, "nvrtcDestroyProgram");
    Prog prog = NULL;
    if (create(&prog, read_file(argv[2]), "all.cu", 0, NULL, NULL) != 0) return 1;
    char arch[64]; snprintf(arch, sizeof arch, "--gpu-architecture=compute_%s%s", argv[4], argv[5]);
    const char *opts[] = { arch, "--std=c++17", "-default-device", "--use_fast_math" };
    int rc = compile(prog, 4, opts);
    size_t lsz = 0;
    if (lsize && lsize(prog, &lsz) == 0 && lsz > 1) {
        char *log = malloc(lsz + 1); getlog(prog, log); fprintf(stderr, "%s\n", log); free(log);
    }
    if (rc != 0) { fprintf(stderr, "COMPILE FAILED (%s)\n", arch); return 2; }
    size_t psz = 0;
    if (gsize(prog, &psz) != 0 || psz == 0) return 3;
    char *ptx = malloc(psz);
    if (get(prog, ptx) != 0) return 4;
    FILE *out = fopen(argv[3], "wb"); fwrite(ptx, 1, psz, out); fclose(out);
    destroy(&prog);
    printf("OK %s -> %s (%zu bytes)\n", arch, argv[3], psz);
    return 0;
}
CCODE
gcc -O2 -o "$TMP/gen_ptx" "$TMP/gen_ptx.c" -ldl
for arch in "8 6:all_sm86.ptx" "9 0:all_sm90.ptx" "12 0:all_sm120.ptx"; do
    major="${arch%% *}"; rest="${arch#* }"; minor="${rest%%:*}"; name="${rest#*:}"
    ok=0
    for lib in "${LIBS[@]}"; do
        if "$TMP/gen_ptx" "$lib" "$SRC" "$OUT/$name" "$major" "$minor"; then ok=1; break; fi
    done
    if [ "$ok" -ne 1 ]; then echo "failed to build $name with any libnvrtc" >&2; exit 1; fi
done
echo "PTX updated in $OUT"
