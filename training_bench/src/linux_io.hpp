#pragma once

// Capio's POSIX interceptor hooks libc system calls. On some glibc versions,
// libc open/read/write wrappers are not hot-patched reliably, while calls made
// through syscall(2) are intercepted. Using direct syscalls keeps binaries
// compatible with both native POSIX execution and LD_PRELOAD Capio streaming.

#include <cstddef>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>

namespace linux_io {

inline int open(const char* path, int flags, mode_t mode) {
    return static_cast<int>(::syscall(SYS_openat, AT_FDCWD, path, flags, mode));
}

inline ssize_t read(int fd, void* buffer, std::size_t count) {
    return static_cast<ssize_t>(::syscall(SYS_read, fd, buffer, count));
}

inline ssize_t write(int fd, const void* buffer, std::size_t count) {
    return static_cast<ssize_t>(::syscall(SYS_write, fd, buffer, count));
}

inline int close(int fd) {
    return static_cast<int>(::syscall(SYS_close, fd));
}

inline int fsync(int fd) {
    return static_cast<int>(::syscall(SYS_fsync, fd));
}

} // namespace linux_io
