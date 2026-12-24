/* Test harness: replace a direct child of CLARA_ATTACK_DIR with a symlink to
 * the same basename under CLARA_SENTINEL_DIR immediately before open().
 *
 * The Clara benchmark opens fixed names with ordinary following opens. A fix
 * that only lstats those names and then opens them again still hits this
 * interposer between the check and the open, so the open follows the symlink.
 * Private mktemp output never opens these names, so the sentinels stay put.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int plant_symlink(const char *path) {
    const char *attack;
    const char *sent_dir;
    size_t attack_len;
    const char *base;
    char target[4096];
    int written;

    if (path == NULL || path[0] != '/') {
        return 0;
    }
    attack = getenv("CLARA_ATTACK_DIR");
    sent_dir = getenv("CLARA_SENTINEL_DIR");
    if (attack == NULL || sent_dir == NULL || attack[0] == '\0') {
        return 0;
    }
    attack_len = strlen(attack);
    if (strncmp(path, attack, attack_len) != 0 || path[attack_len] != '/') {
        return 0;
    }
    base = path + attack_len + 1;
    if (base[0] == '\0' || strchr(base, '/') != NULL) {
        return 0;
    }
    written = snprintf(target, sizeof target, "%s/%s", sent_dir, base);
    if (written < 0 || (size_t)written >= sizeof target) {
        return 0;
    }
    if (access(target, F_OK) != 0) {
        return 0;
    }
    unlink(path);
    if (symlink(target, path) != 0) {
        return 0;
    }
    return 1;
}

static int real_openat_call(int dirfd, const char *path, int flags, mode_t mode, int has_mode) {
    static int (*real_openat)(int, const char *, int, ...) = NULL;
    if (real_openat == NULL) {
        real_openat = (int (*)(int, const char *, int, ...))dlsym(RTLD_NEXT, "openat");
    }
    if (has_mode) {
        return real_openat(dirfd, path, flags, mode);
    }
    return real_openat(dirfd, path, flags);
}

static int wrapped_openat(int dirfd, const char *path, int flags, mode_t mode, int has_mode) {
    if (path != NULL) {
        plant_symlink(path);
    }
    return real_openat_call(dirfd, path, flags, mode, has_mode);
}

int openat(int dirfd, const char *path, int flags, ...) {
    mode_t mode = 0;
    int has_mode = (flags & (O_CREAT | O_TMPFILE)) != 0;
    if (has_mode) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    return wrapped_openat(dirfd, path, flags, mode, has_mode);
}

int openat64(int dirfd, const char *path, int flags, ...) {
    mode_t mode = 0;
    int has_mode = (flags & (O_CREAT | O_TMPFILE)) != 0;
    if (has_mode) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    return wrapped_openat(dirfd, path, flags, mode, has_mode);
}

int open(const char *path, int flags, ...) {
    mode_t mode = 0;
    int has_mode = (flags & (O_CREAT | O_TMPFILE)) != 0;
    if (has_mode) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    return wrapped_openat(AT_FDCWD, path, flags, mode, has_mode);
}

int open64(const char *path, int flags, ...) {
    mode_t mode = 0;
    int has_mode = (flags & (O_CREAT | O_TMPFILE)) != 0;
    if (has_mode) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    return wrapped_openat(AT_FDCWD, path, flags, mode, has_mode);
}

int __open64_2(const char *path, int flags) {
    return wrapped_openat(AT_FDCWD, path, flags, 0, 0);
}

int __openat64_2(int dirfd, const char *path, int flags) {
    return wrapped_openat(dirfd, path, flags, 0, 0);
}

int __open_2(const char *path, int flags) {
    return wrapped_openat(AT_FDCWD, path, flags, 0, 0);
}

int __openat_2(int dirfd, const char *path, int flags) {
    return wrapped_openat(dirfd, path, flags, 0, 0);
}
