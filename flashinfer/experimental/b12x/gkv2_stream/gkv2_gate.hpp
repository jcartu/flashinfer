// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace gkv2 {

// Host-side emulation of helios/src/offload/copy_gate.rs for Baseline A:
// coordinates background D2H Copy Engine batches against in-graph Node::Copy P2P rings.
// Uses monotonic wave_id so each worker runs at most one bounded quantum per wave,
// and evaluates wave-opening uniformly on peer exit, worker arrival, and peer entry
// so late background arrivals can never deadlock.
class SimpleCopyEngineGate {
public:
    explicit SimpleCopyEngineGate(int peer_streak) : max_peer_streak_(peer_streak) {}

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stopped_ = true;
        }
        cv_.notify_all();
    }

    // Returns true if peer step was admitted; false if gate stopped.
    // Caller must call exit_peer_step() if and only if enter_peer_step() returned true.
    bool enter_peer_step() {
        std::unique_lock<std::mutex> lk(mu_);
        maybe_open_wave_locked();
        cv_.wait(lk, [&] {
            if (stopped_) return true;
            if (bg_wave_open_ || bg_active_ > 0) return false;
            if (bg_waiting_ > 0 && peer_streak_ >= max_peer_streak_) {
                maybe_open_wave_locked();
                return false;
            }
            return true;
        });
        if (stopped_) return false;
        ++peer_active_;
        ++peer_streak_;
        return true;
    }

    void exit_peer_step() {
        std::lock_guard<std::mutex> lk(mu_);
        --peer_active_;
        maybe_open_wave_locked();
    }

    // Called by background D2H Copy Engine worker; returns false when stopped.
    // Caller must call exit_background_batch() if and only if this returned true.
    bool enter_background_batch(uint64_t& last_wave_seen) {
        std::unique_lock<std::mutex> lk(mu_);
        ++bg_waiting_;
        maybe_open_wave_locked();
        cv_.wait(lk, [&] {
            if (stopped_) return true;
            return peer_active_ == 0 && bg_wave_open_ && wave_id_ > last_wave_seen;
        });
        --bg_waiting_;
        if (stopped_) return false;
        last_wave_seen = wave_id_;
        ++bg_active_;
        if (wave_remaining_ > 0) {
            --wave_remaining_;
        }
        return true;
    }

    void exit_background_batch() {
        std::lock_guard<std::mutex> lk(mu_);
        --bg_active_;
        if (bg_active_ == 0 && wave_remaining_ == 0) {
            bg_wave_open_ = false;
            peer_streak_ = 0;
            cv_.notify_all();
        }
    }

private:
    void maybe_open_wave_locked() {
        if (!stopped_ && peer_active_ == 0 && !bg_wave_open_ && bg_active_ == 0 &&
            bg_waiting_ > 0 && peer_streak_ >= max_peer_streak_) {
            bg_wave_open_ = true;
            ++wave_id_;
            wave_remaining_ = bg_waiting_;
            cv_.notify_all();
        }
    }

    int max_peer_streak_ = 64;
    std::mutex mu_;
    std::condition_variable cv_;
    int peer_active_ = 0;
    int peer_streak_ = 0;
    int bg_waiting_ = 0;
    int bg_active_ = 0;
    int wave_remaining_ = 0;
    uint64_t wave_id_ = 0;
    bool bg_wave_open_ = false;
    bool stopped_ = false;
};

} // namespace gkv2
