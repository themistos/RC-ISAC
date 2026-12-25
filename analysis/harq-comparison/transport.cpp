#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace {
constexpr int N = 6;
constexpr int E = 9;
constexpr int MAX_RETRIES = 5;
constexpr int DATA_TICKS = 100;
constexpr std::array<int, E> sender{0,1,2,3,4,5,0,2,4};
constexpr std::array<int, E> receiver{1,2,3,4,5,0,2,4,0};
constexpr std::array<double, N> share{1.0/3,0.5,1.0/3,0.5,1.0/3,0.5};
constexpr std::array<double, E> erasure{.15,.70,.25,.60,.35,.55,.65,.20,.75};
using Mass = std::array<double, N>;
using Matrix = std::array<Mass, N>;

void add(Mass &target, const Mass &value) {
    for (int j=0; j<N; ++j) target[j] += value[j];
}

bool nonempty(const Mass &value) {
    return std::any_of(value.begin(), value.end(), [](double x) { return x != 0.0; });
}

// SplitMix64 supplies a reproducible uniform draw keyed by link and start time.
std::uint64_t mix(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x = (x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}

double uniform(std::uint64_t trace, int edge, int clock) {
    return double(mix(trace ^ (std::uint64_t(edge)<<48) ^ std::uint64_t(clock))>>11)
        * 0x1.0p-53;
}

struct Packet {
    Mass mass{};
    int retry = 0;
};

struct Edge {
    Mass undelivered{};  // RS cumulative difference or expired mass waiting for recovery.
    Packet fallback{};
    std::array<Packet, MAX_RETRIES> pending{};
    int size = 0;
    int misses = 0;
};

struct Counters {
    int clock = 0;
    int fresh = 0;
    int retries = 0;
    int fallback = 0;
    int acks = 0;
    int rounds = 0;
};

struct Transport {
    bool running_sum;
    int cap;
    int feedback_ticks;
    double lambda;
    double loss_scale;
    int force_after;
    int deadline;
    std::uint64_t trace;
    Counters cost;
    Matrix current{};
    std::array<Edge, E> edges{};

    Transport(bool rs, int limit, int ack, double decay, double scale, int force, int stop,
              std::uint64_t trace_id)
        : running_sum(rs), cap(limit), feedback_ticks(ack), lambda(decay),
          loss_scale(scale), force_after(force), deadline(stop), trace(mix(trace_id)) {
        for (int i=0; i<N; ++i) current[i][i] = 1.0;
    }

    bool fits() const {
        return cost.clock + DATA_TICKS + (running_sum ? 0 : feedback_ticks) <= deadline;
    }

    bool send(int link, int retry, bool fallback = false) {
        const double probability = erasure[link]*loss_scale*std::pow(lambda, retry);
        Edge &state = edges[link];
        const bool forced = force_after > 0 && state.misses == force_after - 1;
        const bool ok = forced || uniform(trace, link, cost.clock) >= probability;
        state.misses = ok ? 0 : state.misses + 1;
        cost.fresh += retry == 0;
        cost.retries += retry > 0;
        cost.fallback += fallback;
        cost.acks += !running_sum;
        cost.clock += DATA_TICKS + (running_sum ? 0 : feedback_ticks);
        return ok;
    }

    bool round() {
        Matrix kept = current;
        for (int i=0; i<N; ++i) {
            for (double &x : kept[i]) x *= share[i];
        }
        Matrix next = kept;
        // A common single-channel schedule visits edges in manuscript order.
        // On each edge, every surviving packet gets one attempt per round.
        for (int e=0; e<E; ++e) {
            Edge &state = edges[e];
            const Mass &fresh = kept[sender[e]];
            Mass &delivered = next[receiver[e]];
            if (running_sum) {
                if (!fits()) return false;
                add(state.undelivered, fresh);
                if (send(e, 0)) {
                    add(delivered, state.undelivered);
                    state.undelivered = {};
                }
                continue;
            }

            // Retry older data, oldest first. Expiration transfers ownership to
            // the running-sum fallback, which gets a separately charged frame.
            int remaining = 0;
            for (int k=0; k<state.size; ++k) {
                if (!fits()) return false;
                Packet p = state.pending[k];
                if (send(e, p.retry)) {
                    add(delivered, p.mass);
                } else if (p.retry == cap) {
                    add(state.undelivered, p.mass);
                } else {
                    ++p.retry;
                    state.pending[remaining++] = p;
                }
            }
            state.size = remaining;

            // With ideal feedback and one outstanding fallback per edge, these
            // undelivered increments are equivalent to differencing snapshots.
            if (!nonempty(state.fallback.mass)) {
                state.fallback = {state.undelivered, 0};
                state.undelivered = {};
            }
            if (nonempty(state.fallback.mass)) {
                if (!fits()) return false;
                Packet &p = state.fallback;
                if (send(e, p.retry, true)) {
                    add(delivered, p.mass);
                    p = {};
                } else if (p.retry == cap) {
                    add(state.undelivered, p.mass);
                    p = {};
                } else {
                    ++p.retry;
                }
            }

            if (!fits()) return false;
            if (send(e, 0)) {
                add(delivered, fresh);
            } else {
                state.pending[state.size++] = {fresh, 1};
            }
        }
        current = next;
        ++cost.rounds;
        return true;
    }

    bool mass_conserved() const {
        Mass total{};
        for (const auto &row : current) add(total, row);
        for (const auto &e : edges) {
            add(total, e.undelivered);
            add(total, e.fallback.mass);
            for (int j=0; j<e.size; ++j) add(total, e.pending[j].mass);
        }
        return std::all_of(total.begin(), total.end(),
                           [](double x) { return std::abs(x-1.0) < 1e-10; });
    }
};
}

extern "C" int simulate(int method, int cap, int feedback_ticks, double lambda,
                        double loss_scale, int force_after, int budget, std::uint64_t trace_id,
                        double *out, int *counts) {
    Transport t(method == 0, cap, feedback_ticks, lambda, loss_scale, force_after, budget, trace_id);
    while (t.round()) {
        if (!t.mass_conserved()) return 1;
    }
    for (int i=0; i<N; ++i) {
        double denominator = 0.0;
        for (double x : t.current[i]) denominator += x;
        if (!(denominator > 0.0)) return 2;
        for (int j=0; j<N; ++j) out[i*N+j] = N*t.current[i][j]/denominator;
    }
    const auto &c = t.cost;
    counts[0] = c.clock;
    counts[1] = c.fresh;
    counts[2] = c.retries;
    counts[3] = c.fallback;
    counts[4] = c.acks;
    counts[5] = c.rounds;
    return 0;
}
