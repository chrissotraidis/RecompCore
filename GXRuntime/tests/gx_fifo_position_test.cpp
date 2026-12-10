// SPDX-License-Identifier: GPL-3.0-or-later
#ifdef NDEBUG
#undef NDEBUG
#endif

#include "gxruntime/platform.h"

#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#ifndef DOL_PLATFORM_GX_STREAM_POSITION
#error "DOL_PLATFORM_GX_STREAM_POSITION must be defined by gxruntime/platform.h"
#endif
static_assert(DOL_PLATFORM_GX_STREAM_POSITION == 1,
              "DOL_PLATFORM_GX_STREAM_POSITION must be 1");

namespace {

// Mirrors the Aurora FIFO worker publish/parse/position/service contract in
// GXRuntime/backends/aurora/aurora_graphics.cpp so it can be verified directly
// under TSan, ASan, and UBSan without requiring a GPU device.
struct FifoStreamHarness {
    static constexpr std::size_t kLocalBatch = 64u;

    std::mutex worker_mutex;
    std::condition_variable worker_cv;
    std::condition_variable present_cv;
    std::vector<std::uint8_t> handoff;
    std::uint8_t local[kLocalBatch + 8u]{};
    std::size_t local_size = 0;

    bool initialized = true;
    bool shadow_frontend_enabled = true;
    bool gx_core_enabled = true;
    bool trace_armed = false;
    bool worker_started = false;
    bool worker_stop = false;
    bool work_pending = false;
    bool worker_idle = true;
    bool worker_sleeping = false;
    std::atomic<bool> shadow_frontend_failed{false};

    std::atomic<std::uint64_t> appended{0};
    std::atomic<std::uint64_t> parsed{0};
    std::atomic<bool> display_copy_pending{false};

    std::uint64_t presents_done = 0;
    std::atomic<std::uint64_t> present_calls{0};

    // Non-atomic payload written by the worker during translate() before
    // g_fifo_parsed.store(..., memory_order_release) and read by the main
    // thread after gx_parsed() observes >= target via memory_order_acquire.
    // Under TSan, any missing release/acquire edge flags a data race here.
    std::vector<std::uint64_t> translated_checksums;

    // Optional gate to hold the worker inside translate() while testing that
    // gx_position() reports the appended count rather than the parsed count.
    std::mutex gate_mutex;
    std::condition_variable gate_cv;
    bool hold_worker = false;
    bool worker_in_translate = false;

    std::thread worker;

    void start_worker() {
        worker_started = true;
        worker = std::thread([this] { worker_main(); });
    }

    void stop_worker() {
        publish_local();
        {
            std::lock_guard<std::mutex> lock(worker_mutex);
            worker_stop = true;
            work_pending = true;
        }
        worker_cv.notify_all();
        present_cv.notify_all();
        if (worker.joinable())
            worker.join();
        worker_started = false;
    }

    std::uint64_t publish_local() {
        if (local_size == 0)
            return appended.load(std::memory_order_acquire);
        bool wake = false;
        std::uint64_t next = 0;
        {
            std::lock_guard<std::mutex> lock(worker_mutex);
            handoff.insert(handoff.end(), local, local + local_size);
            next = appended.load(std::memory_order_relaxed) + 1u;
            appended.store(next, std::memory_order_release);
            work_pending = true;
            worker_idle = false;
            wake = worker_sleeping;
        }
        local_size = 0;
        if (wake)
            worker_cv.notify_one();
        return next;
    }

    void enqueue_byte(std::uint8_t byte) {
        local[local_size++] = byte;
        if (local_size >= kLocalBatch)
            publish_local();
    }

    void present() {
        present_calls.fetch_add(1u, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(worker_mutex);
            ++presents_done;
        }
        present_cv.notify_all();
    }

    u32 gx_position() {
        if (!initialized || !shadow_frontend_enabled || !worker_started ||
            trace_armed || shadow_frontend_failed.load(std::memory_order_relaxed))
            return 0u;
        return static_cast<u32>(publish_local());
    }

    u32 gx_parsed() {
        if (!initialized || !shadow_frontend_enabled || !worker_started ||
            trace_armed || shadow_frontend_failed.load(std::memory_order_relaxed))
            return 0u;
        return static_cast<u32>(parsed.load(std::memory_order_acquire));
    }

    bool gx_service() {
        if (!initialized || !gx_core_enabled)
            return false;
        if (!display_copy_pending.load(std::memory_order_relaxed) ||
            !display_copy_pending.exchange(false, std::memory_order_acq_rel))
            return false;
        present();
        return true;
    }

    void worker_main() {
        std::vector<std::uint8_t> batch;
        for (;;) {
            batch.clear();
            std::uint64_t batch_pos = 0;
            {
                std::unique_lock<std::mutex> lock(worker_mutex);
                while (!work_pending && !worker_stop) {
                    worker_sleeping = true;
                    worker_cv.wait(lock);
                    worker_sleeping = false;
                }
                if (!work_pending)
                    return;
                work_pending = false;
                batch.swap(handoff);
                batch_pos = appended.load(std::memory_order_acquire);
            }

            {
                std::unique_lock<std::mutex> gate(gate_mutex);
                worker_in_translate = true;
                gate_cv.notify_all();
                gate_cv.wait(gate, [this] { return !hold_worker; });
            }

            bool saw_display_copy = false;
            std::uint64_t sum = 0;
            for (std::uint8_t b : batch) {
                sum += b;
                if (b == 0xFFu)
                    saw_display_copy = true;
            }
            if (batch_pos > 0 && batch_pos < translated_checksums.size())
                translated_checksums[batch_pos] = sum;

            if (saw_display_copy) {
                std::unique_lock<std::mutex> lock(worker_mutex);
                if (!worker_stop) {
                    const std::uint64_t seen = presents_done;
                    display_copy_pending = true;
                    present_cv.wait(lock, [this, seen] {
                        return presents_done != seen || worker_stop;
                    });
                }
            }

            {
                std::lock_guard<std::mutex> lock(worker_mutex);
                parsed.store(batch_pos, std::memory_order_release);
                if (!work_pending)
                    worker_idle = true;
            }
        }
    }
};

FifoStreamHarness* g_harness = nullptr;

u32 ops_gx_position(void) { return g_harness->gx_position(); }
u32 ops_gx_parsed(void) { return g_harness->gx_parsed(); }
bool ops_gx_service(void) { return g_harness->gx_service(); }

void test_headless_defaults() {
    dol_platform_reset();
    assert(dol_platform_gx_position() == 0u);
    assert(dol_platform_gx_parsed() == 0u);
    assert(!dol_platform_gx_service());
}

void test_position_returns_appended_not_parsed_and_trace_armed_zero() {
    FifoStreamHarness h;
    h.translated_checksums.assign(32u, 0u);
    g_harness = &h;

    DolPlatformOps ops{};
    ops.gx_position = ops_gx_position;
    ops.gx_parsed = ops_gx_parsed;
    ops.gx_service = ops_gx_service;
    dol_platform_install(&ops);

    // Before worker starts, position/parsed report 0 so host keeps its drain.
    assert(dol_platform_gx_position() == 0u);
    assert(dol_platform_gx_parsed() == 0u);

    {
        std::lock_guard<std::mutex> gate(h.gate_mutex);
        h.hold_worker = true;
    }
    h.start_worker();

    // First batch: worker is held inside translate(), so parsed stays 0 while
    // gx_position() MUST return appended == 1 (never 0 / parsed).
    h.enqueue_byte(42u);
    const u32 pos1 = dol_platform_gx_position();
    assert(pos1 == 1u);
    assert(dol_platform_gx_parsed() == 0u);

    // Wait until worker entered translate() for batch 1, then enqueue batch 2.
    {
        std::unique_lock<std::mutex> gate(h.gate_mutex);
        h.gate_cv.wait(gate, [&] { return h.worker_in_translate; });
    }
    h.enqueue_byte(99u);
    const u32 pos2 = dol_platform_gx_position();
    assert(pos2 == 2u);
    assert(dol_platform_gx_parsed() == 0u);

    // Traced frames MUST return 0 from gx_position and gx_parsed and NOT publish.
    h.trace_armed = true;
    h.enqueue_byte(7u);
    assert(dol_platform_gx_position() == 0u);
    assert(dol_platform_gx_parsed() == 0u);
    assert(h.local_size == 1u);
    h.local_size = 0u;
    h.trace_armed = false;

    // Release the worker and spin on gx_parsed() until it catches up to pos2.
    {
        std::lock_guard<std::mutex> gate(h.gate_mutex);
        h.hold_worker = false;
    }
    h.gate_cv.notify_all();

    while (dol_platform_gx_parsed() < pos2)
        std::this_thread::yield();

    // Release/acquire guarantees visibility of worker-written non-atomic state.
    assert(h.translated_checksums[pos1] == 42u);
    assert(h.translated_checksums[pos2] == 99u);

    h.stop_worker();
    dol_platform_reset();
    g_harness = nullptr;
}

void test_concurrent_frames_and_service_present_once() {
    constexpr std::uint64_t kFrames = 400u;
    FifoStreamHarness h;
    h.translated_checksums.assign(kFrames + 16u, 0u);
    g_harness = &h;

    DolPlatformOps ops{};
    ops.gx_position = ops_gx_position;
    ops.gx_parsed = ops_gx_parsed;
    ops.gx_service = ops_gx_service;
    dol_platform_install(&ops);

    h.start_worker();

    std::uint64_t expected_presents = 0;
    for (std::uint64_t frame = 1u; frame <= kFrames; ++frame) {
        const std::uint8_t payload = static_cast<std::uint8_t>((frame % 250u) + 1u);
        h.enqueue_byte(payload);
        const bool with_present = (frame % 3u) == 0u;
        if (with_present) {
            h.enqueue_byte(0xFFu);
            ++expected_presents;
        }
        const u32 target = dol_platform_gx_position();
        assert(target == static_cast<u32>(frame));

        // Poll gx_parsed() and gx_service() on each turn, just like a host with
        // draw-done overlap enabled.
        unsigned served_this_frame = 0;
        while (dol_platform_gx_parsed() < target) {
            if (dol_platform_gx_service())
                ++served_this_frame;
            std::this_thread::yield();
        }
        // Drain any remaining present if worker set it right before finishing.
        if (dol_platform_gx_service())
            ++served_this_frame;
        assert(served_this_frame == (with_present ? 1u : 0u));
        assert(!dol_platform_gx_service());

        const std::uint64_t expected_sum =
            static_cast<std::uint64_t>(payload) + (with_present ? 0xFFu : 0u);
        assert(h.translated_checksums[target] == expected_sum);
    }

    assert(h.present_calls.load(std::memory_order_relaxed) == expected_presents);

    // Concurrent contention on gx_service() when one display copy is pending:
    // exactly one caller must claim it.
    h.display_copy_pending.store(true, std::memory_order_release);
    std::atomic<unsigned> winners{0};
    std::vector<std::thread> racers;
    for (int i = 0; i < 4; ++i) {
        racers.emplace_back([&] {
            if (dol_platform_gx_service())
                winners.fetch_add(1u, std::memory_order_relaxed);
        });
    }
    for (auto& t : racers)
        t.join();
    assert(winners.load(std::memory_order_relaxed) == 1u);
    assert(!dol_platform_gx_service());

    h.stop_worker();
    dol_platform_reset();
    g_harness = nullptr;
}

}  // namespace

int main() {
    test_headless_defaults();
    test_position_returns_appended_not_parsed_and_trace_armed_zero();
    test_concurrent_frames_and_service_present_once();
    std::puts("GXRuntime gx_fifo_position concurrency and contract tests passed");
    return 0;
}
