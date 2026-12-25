/* PC test harness: runs the SAME hil_core.c as the Nucleo, speaking the wire protocol on stdin/stdout.
 * The "cycles" field is nanoseconds here. Usage: hil_pc [--watchdog-ms N]                          */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <poll.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "hil_core.h"

uint32_t hil_port_cycles(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint32_t)((uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec);
}
uint32_t hil_port_lock(void) { return 0; }
void hil_port_unlock(uint32_t s) { (void)s; }

static void write_all(const uint8_t *p, size_t n)
{
    while (n) {
        ssize_t w = write(1, p, n);
        if (w < 0) { if (errno == EINTR) continue; exit(1); }
        p += w; n -= (size_t)w;
    }
}

int main(int argc, char **argv)
{
    int wd_ms = -1;
    for (int i = 1; i + 1 < argc; i++)
        if (!strcmp(argv[i], "--watchdog-ms")) wd_ms = atoi(argv[i + 1]);

    Hil_Init();
    struct pollfd pf = { .fd = 0, .events = POLLIN };
    uint8_t buf[512], resp[HIL_RESP_LEN];
    int expired = 0;
    for (;;) {
        int r = poll(&pf, 1, wd_ms);
        if (r == 0) { if (!expired) { Hil_WatchdogExpire(); expired = 1; } continue; }
        if (r < 0) { if (errno == EINTR) continue; break; }
        ssize_t n = read(0, buf, sizeof buf);
        if (n <= 0) break;
        expired = 0;
        for (ssize_t i = 0; i < n; i++) {
            Hil_Feed(buf[i]);
            size_t m;
            while ((m = Hil_Poll(resp)) > 0) write_all(resp, m);
        }
    }
    return 0;
}
